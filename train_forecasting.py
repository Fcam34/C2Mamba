"""Train C2Mamba to forecast multiple series from a chronological CSV."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from C2Mamba import C2Mamba
from train_utils import (
    add_training_arguments,
    encoder_options,
    fit,
    positive_int,
    read_checkpoint,
    report_metrics,
    setup_run,
)


class C2MambaForecaster(nn.Module):
    """Project encoded histories along time and then back to observed channels."""

    def __init__(self, input_dim, input_length, horizon, d_model, **block_options):
        super().__init__()
        self.input_length = input_length
        self.backbone = C2Mamba(input_dim=input_dim, d_model=d_model, **block_options)
        self.temporal_projection = nn.Linear(input_length, horizon)
        self.channel_projection = nn.Linear(d_model, input_dim)

    def forward(self, x, *, return_aux=False):
        if x.ndim != 3 or x.size(1) != self.input_length:
            raise ValueError(f"expected [batch, {self.input_length}, channels]")
        hidden, aux = self.backbone(x, return_aux=return_aux)
        forecast = self.temporal_projection(hidden.transpose(1, 2)).transpose(1, 2)
        return self.channel_projection(forecast), aux


def read_series(path, time_column, columns):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        names = next(csv.reader(handle), [])
        if not names or len(set(names)) != len(names) or any(not name for name in names):
            raise ValueError(f"{path}: expected unique, nonempty CSV header names")
        if columns is None:
            columns = [name for name in names if name != time_column]
        if not columns or len(set(columns)) != len(columns) or set(columns) - set(names):
            raise ValueError(f"{path}: select at least one existing, unique numeric column")
        if time_column in columns:
            raise ValueError("The time column is an index. Exclude it from --columns.")
        try:
            data = np.loadtxt(
                handle, delimiter=",", comments=None, quotechar='"',
                usecols=[names.index(name) for name in columns], dtype=np.float32, ndmin=2,
            )
        except ValueError as error:
            raise ValueError(f"{path}: selected columns must contain numeric values: {error}") from error
    if not data.size or not np.isfinite(data).all():
        raise ValueError(f"{path}: expected nonempty, finite observations")
    return data, columns


class ForecastWindows(Dataset):
    """Windows whose full target horizon lies within one chronological split."""

    def __init__(self, data, split_start, split_end, input_length, horizon, split):
        self.data = data
        self.input_length = input_length
        self.horizon = horizon
        self.first = max(split_start, input_length)
        self.last = split_end - horizon
        if self.last < self.first:
            raise ValueError(f"The {split} split has no window for this look-back and horizon")

    def __len__(self):
        return self.last - self.first + 1

    def __getitem__(self, index):
        start = self.first + index
        return self.data[start - self.input_length:start], self.data[start:start + self.horizon]


def load_data(args, checkpoint):
    if checkpoint is None:
        raw, columns = read_series(args.csv, args.time_column, args.columns)
        if not (args.train_ratio > 0 and args.val_ratio > 0 and args.train_ratio + args.val_ratio < 1):
            raise ValueError("Require positive train, validation, and test fractions")
        train_end = int(len(raw) * args.train_ratio)
        val_end = train_end + int(len(raw) * args.val_ratio)
        if train_end < args.seq_len + args.pred_len:
            raise ValueError("The training split is too short for the look-back and horizon")
        train = raw[:train_end].astype(np.float64)
        mean = train.mean(axis=0)
        scale = train.std(axis=0)
        scale[scale == 0] = 1
        data_options = {
            "time_column": args.time_column,
            "columns": columns,
            "rows": len(raw),
            "train_end": train_end,
            "val_end": val_end,
            "mean": mean.tolist(),
            "scale": scale.tolist(),
        }
        model_options = {
            **encoder_options(args),
            "input_dim": len(columns),
            "input_length": args.seq_len,
            "horizon": args.pred_len,
        }
    else:
        data_options = checkpoint["data_options"]
        model_options = checkpoint["model_options"]
        raw, _ = read_series(args.csv, data_options["time_column"], data_options["columns"])
        if len(raw) != data_options["rows"]:
            raise ValueError("The CSV row count differs from the checkpoint dataset")
        mean = np.asarray(data_options["mean"])
        scale = np.asarray(data_options["scale"])
    normalized = torch.from_numpy(((raw - mean) / scale).astype(np.float32))
    return normalized, model_options, data_options


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    squared_error = 0.0
    absolute_error = 0.0
    count = 0
    for inputs, targets in loader:
        predictions, _ = model(inputs.to(device))
        error = predictions - targets.to(device)
        squared_error += error.square().sum().item()
        absolute_error += error.abs().sum().item()
        count += error.numel()
    return {
        "windows": len(loader.dataset),
        "mse": squared_error / count,
        "mae": absolute_error / count,
        "scale": "training-standardized",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--time-column", default="date", help="Timestamp column excluded from the model")
    parser.add_argument("--columns", nargs="+", help="Numeric columns in model order, defaults to all except the timestamp")
    parser.add_argument("--seq-len", type=positive_int, default=96)
    parser.add_argument("--pred-len", type=positive_int, default=96)
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--batch-size", type=positive_int, default=16)
    add_training_arguments(parser, epochs=20, lr=1e-3, weight_decay=0.0, output_dir="runs/forecasting")
    args = parser.parse_args()

    device = setup_run(args)
    checkpoint = read_checkpoint(args.checkpoint, "forecasting")
    data, model_options, data_options = load_data(args, checkpoint)
    train_end, val_end = data_options["train_end"], data_options["val_end"]
    intervals = {"train": (0, train_end), "val": (train_end, val_end), "test": (val_end, len(data))}
    loaders = {
        split: DataLoader(
            ForecastWindows(data, start, end, model_options["input_length"], model_options["horizon"], split),
            batch_size=args.batch_size,
            shuffle=split == "train",
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
        )
        for split, (start, end) in intervals.items()
    }
    model = C2MambaForecaster(**model_options).to(device)
    if checkpoint is None:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        checkpoint = fit(
            model, loaders, F.mse_loss, optimizer, args, device,
            {"task": "forecasting", "model_options": model_options, "data_options": data_options},
        )
    else:
        model.load_state_dict(checkpoint["model_state"])
    metrics = evaluate(model, loaders["test"], device)
    report_metrics(
        args.output_dir,
        {"columns": data_options["columns"], "best_epoch": checkpoint["epoch"], "test": metrics},
    )


if __name__ == "__main__":
    main()

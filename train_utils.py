"""Shared training options, validation, and checkpoint I/O for the examples."""

import argparse
import json
import math
import os
import random
import tempfile
from pathlib import Path

import torch

from C2Mamba import compute_total_loss


def positive_int(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return result


def nonnegative_float(value):
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise argparse.ArgumentTypeError("expected a finite nonnegative number")
    return result


def add_training_arguments(parser, *, epochs, lr, weight_decay, output_dir):
    model = parser.add_argument_group("C2Mamba")
    model.add_argument("--d-model", type=positive_int, default=128)
    model.add_argument("--d-inner", type=positive_int)
    model.add_argument("--layers", type=positive_int, default=2)
    model.add_argument("--timescales", type=positive_int, default=16)
    model.add_argument("--rho", type=float, default=2.0)
    model.add_argument("--learnable-rho", action="store_true")
    model.add_argument("--fusion-decay", type=float, default=0.7)
    model.add_argument("--conv-kernel-size", type=positive_int, default=3)
    model.add_argument("--dropout", type=nonnegative_float, default=0.0)
    model.add_argument("--lambda-cts", type=nonnegative_float, default=0.1)
    model.add_argument("--lambda-ortho", type=nonnegative_float, default=1e-3)

    run = parser.add_argument_group("Training and evaluation")
    run.add_argument("--epochs", type=positive_int, default=epochs)
    run.add_argument("--lr", type=nonnegative_float, default=lr)
    run.add_argument("--weight-decay", type=nonnegative_float, default=weight_decay)
    run.add_argument("--seed", type=int, default=42)
    run.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0, or mps")
    run.add_argument("--num-workers", type=int, default=0)
    run.add_argument("--output-dir", type=Path, default=Path(output_dir))
    run.add_argument("--checkpoint", type=Path, help="Evaluate an existing checkpoint")


def setup_run(args):
    if args.num_workers < 0:
        raise ValueError("--num-workers must be nonnegative")
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Select --device cpu or an available device.")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS is unavailable. Select --device cpu or an available device.")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    return device


def encoder_options(args):
    if args.lr <= 0:
        raise ValueError("--lr must be positive")
    if not math.isfinite(args.rho) or args.rho <= 1:
        raise ValueError("--rho must be finite and greater than 1")
    if not 0 < args.fusion_decay < 1:
        raise ValueError("--fusion-decay must be between 0 and 1")
    if not 0 <= args.dropout < 1:
        raise ValueError("--dropout must be in [0, 1)")
    return {
        "d_model": args.d_model,
        "d_inner": args.d_inner,
        "n_layers": args.layers,
        "n_timescales": args.timescales,
        "init_rho": args.rho,
        "learnable_rho": args.learnable_rho,
        "init_fusion_decay": args.fusion_decay,
        "conv_kernel_size": args.conv_kernel_size,
        "dropout": args.dropout,
        "enable_consistency": bool(args.lambda_cts or args.lambda_ortho),
    }


def read_checkpoint(path, task):
    if path is None:
        return None
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or checkpoint.get("task") != task:
        raise ValueError(f"{path} is not a {task} checkpoint")
    return checkpoint


def _save_checkpoint(path, values):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        torch.save(values, temporary_path)
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _epoch(model, loader, loss_fn, device, *, optimizer=None, regularization=None):
    training = optimizer is not None
    model.train(training)
    loss_sum = 0.0
    count = 0
    with torch.set_grad_enabled(training):
        for inputs, targets in loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            predictions, aux = model(inputs, return_aux=bool(regularization))
            loss = loss_fn(predictions, targets)
            if regularization:
                loss = compute_total_loss(loss, aux, **regularization)
            batch_loss = loss.item()
            if not math.isfinite(batch_loss):
                raise RuntimeError("Encountered a non-finite loss")
            if training:
                loss.backward()
                optimizer.step()
            loss_sum += batch_loss * targets.size(0)
            count += targets.size(0)
    return loss_sum / count


def fit(model, loaders, loss_fn, optimizer, args, device, metadata):
    """Train and restore the checkpoint with the lowest validation task loss."""
    regularization = {}
    if args.lambda_cts or args.lambda_ortho:
        regularization = {"lambda_cts": args.lambda_cts, "lambda_ortho": args.lambda_ortho}
    best = None
    for epoch in range(1, args.epochs + 1):
        train_loss = _epoch(
            model, loaders["train"], loss_fn, device,
            optimizer=optimizer, regularization=regularization,
        )
        val_loss = _epoch(model, loaders["val"], loss_fn, device)
        print(f"epoch {epoch:03d} train_loss={train_loss:.6f} val_loss={val_loss:.6f}", flush=True)
        if best is None or val_loss < best["val_loss"]:
            best = {
                **metadata,
                "epoch": epoch,
                "val_loss": val_loss,
                "arguments": {
                    key: str(value) if isinstance(value, Path) else value
                    for key, value in vars(args).items()
                },
                "model_state": {
                    key: value.detach().to(device="cpu", copy=True)
                    for key, value in model.state_dict().items()
                },
            }
            _save_checkpoint(args.output_dir / "best.pt", best)
    model.load_state_dict(best["model_state"])
    return best


def report_metrics(output_dir, metrics):
    summary = json.dumps(metrics, indent=2, allow_nan=False) + "\n"
    (output_dir / "metrics.json").write_text(summary, encoding="utf-8")
    print(summary, end="")

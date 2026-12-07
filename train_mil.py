"""Train C2Mamba with attention MIL on precomputed slide patch embeddings."""

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from C2Mamba import C2MambaMILClassifier
from train_utils import (
    add_training_arguments,
    encoder_options,
    fit,
    nonnegative_float,
    positive_int,
    read_checkpoint,
    report_metrics,
    setup_run,
)


@dataclass(frozen=True)
class Slide:
    slide_id: str
    feature_path: Path
    label: str


def read_manifest(manifest):
    """Read the splits for one fold and reject overlapping patient IDs."""
    splits = {"train": [], "val": [], "test": []}
    seen_slides = set()
    patient_splits = {}
    required = {"slide_id", "feature_path", "label", "split"}
    with manifest.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = set(reader.fieldnames or ())
        if len(columns) != len(reader.fieldnames or ()):
            raise ValueError(f"{manifest} has duplicate column names")
        if not required.issubset(columns):
            raise ValueError(f"{manifest} is missing columns: {', '.join(sorted(required - columns))}")
        for line, row in enumerate(reader, start=2):
            if any(not (row.get(key) or "").strip() for key in required):
                raise ValueError(f"{manifest}:{line} has an empty required field")
            slide_id = row["slide_id"].strip()
            split = row["split"].strip().lower()
            if split not in splits:
                raise ValueError(f"{manifest}:{line} has an unknown split {split!r}")
            if slide_id in seen_slides:
                raise ValueError(f"{manifest}:{line} repeats slide_id {slide_id!r}")
            seen_slides.add(slide_id)
            if "patient_id" in columns:
                patient_id = (row["patient_id"] or "").strip()
                if not patient_id:
                    raise ValueError(f"{manifest}:{line} has an empty patient_id")
                if patient_splits.setdefault(patient_id, split) != split:
                    raise ValueError(f"{manifest}:{line} places one patient in multiple splits")
            path = manifest.parent / row["feature_path"].strip()
            splits[split].append(Slide(slide_id, path, row["label"].strip()))
    for split, slides in splits.items():
        if not slides:
            raise ValueError(f"{manifest} has no slides in split {split!r}")
    return splits


def load_features(path):
    """Read one [patches, channels] matrix in its original row order."""
    if path.suffix.lower() == ".npy":
        features = torch.from_numpy(np.load(path, allow_pickle=False))
    elif path.suffix.lower() == ".pt":
        features = torch.load(path, map_location="cpu", weights_only=True)
        if isinstance(features, dict):
            features = features.get("features")
    else:
        raise ValueError(f"{path}: expected a .npy or .pt feature file")
    if not isinstance(features, torch.Tensor) or features.ndim != 2 or min(features.shape) == 0:
        raise ValueError(f"{path}: expected a nonempty [patches, channels] tensor")
    if features.is_complex():
        raise ValueError(f"{path}: expected real-valued features")
    features = features.float()
    if not torch.isfinite(features).all():
        raise ValueError(f"{path}: features contain NaN or infinity")
    return features


class SlideBags(Dataset):
    def __init__(self, slides, labels, input_dim):
        self.slides = slides
        self.label_indices = {name: index for index, name in enumerate(labels)}
        self.input_dim = input_dim
        unknown = {slide.label for slide in slides} - self.label_indices.keys()
        if unknown:
            raise ValueError(f"Split contains labels absent from the training classes: {sorted(unknown)}")

    def __len__(self):
        return len(self.slides)

    def __getitem__(self, index):
        slide = self.slides[index]
        features = load_features(slide.feature_path)
        if features.size(1) != self.input_dim:
            raise ValueError(f"{slide.feature_path}: expected {self.input_dim} feature channels")
        return features, self.label_indices[slide.label]


@torch.inference_mode()
def evaluate(model, loader, device, classes, output_dir):
    model.eval()
    probabilities = []
    targets = []
    loss_sum = 0.0
    for features, labels in loader:
        logits, _ = model(features.to(device))
        loss_sum += F.cross_entropy(logits, labels.to(device), reduction="sum").item()
        probabilities.append(logits.softmax(dim=1).cpu())
        targets.append(labels)
    scores = torch.cat(probabilities).numpy()
    truth = torch.cat(targets).numpy()
    predictions = scores.argmax(axis=1)
    class_indices = np.arange(len(classes))
    auc = None
    if np.unique(truth).size == len(classes):
        if len(classes) == 2:
            auc = roc_auc_score(truth, scores[:, 1])
        else:
            auc = roc_auc_score(truth, scores, multi_class="ovr", average="macro")
    with (output_dir / "test_predictions.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["slide_id", "label", "prediction", *(f"p_{label}" for label in classes)])
        for slide, prediction, probs in zip(loader.dataset.slides, predictions, scores):
            writer.writerow([slide.slide_id, slide.label, classes[prediction], *probs])
    return {
        "slides": len(truth),
        "cross_entropy": loss_sum / len(truth),
        "accuracy": float(accuracy_score(truth, predictions)),
        "roc_auc": None if auc is None else float(auc),
        "precision_macro": float(
            precision_score(truth, predictions, labels=class_indices, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(truth, predictions, labels=class_indices, average="macro", zero_division=0)
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="CSV with one row per slide")
    parser.add_argument("--attention-dim", type=positive_int)
    parser.add_argument("--head-dropout", type=nonnegative_float, default=0.0)
    add_training_arguments(parser, epochs=100, lr=1e-4, weight_decay=1e-5, output_dir="runs/mil")
    args = parser.parse_args()

    device = setup_run(args)
    slides = read_manifest(args.manifest)
    checkpoint = read_checkpoint(args.checkpoint, "mil")
    classes = sorted({slide.label for slide in slides["train"]})
    if len(classes) < 2:
        raise ValueError("The training split must contain at least two classes")
    if checkpoint is None:
        if args.head_dropout >= 1:
            raise ValueError("--head-dropout must be in [0, 1)")
        options = {
            **encoder_options(args),
            "input_dim": load_features(slides["train"][0].feature_path).size(1),
            "n_classes": len(classes),
            "attention_dim": args.attention_dim,
            "head_dropout": args.head_dropout,
        }
    else:
        if checkpoint["classes"] != classes:
            raise ValueError("The manifest training labels differ from the checkpoint classes")
        options = checkpoint["model_options"]

    loaders = {
        split: DataLoader(
            SlideBags(records, classes, options["input_dim"]),
            batch_size=1,
            shuffle=split == "train",
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
        )
        for split, records in slides.items()
    }
    model = C2MambaMILClassifier(**options).to(device)
    if checkpoint is None:
        optimizer = torch.optim.Adamax(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        checkpoint = fit(
            model, loaders, F.cross_entropy, optimizer, args, device,
            {"task": "mil", "model_options": options, "classes": classes},
        )
    else:
        model.load_state_dict(checkpoint["model_state"])
    metrics = evaluate(model, loaders["test"], device, classes, args.output_dir)
    report_metrics(
        args.output_dir, {"classes": classes, "best_epoch": checkpoint["epoch"], "test": metrics}
    )


if __name__ == "__main__":
    main()

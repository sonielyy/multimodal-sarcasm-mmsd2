import csv
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

RESULTS_CSV = Path("results/metrics.csv")
CSV_FIELDS = (
    "timestamp",
    "experiment",
    "model",
    "split",
    "seed",
    "accuracy",
    "macro_f1",
    "binary_f1",
    "precision",
    "recall",
    "tn",
    "fp",
    "fn",
    "tp",
    "notes",
)


def compute_metrics(
    labels: Sequence[int],
    predictions: Sequence[int],
) -> dict[str, float | int]:
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    return {
        "accuracy": round(accuracy_score(labels, predictions) * 100, 2),
        "macro_f1": round(f1_score(labels, predictions, average="macro", zero_division=0) * 100, 2),
        "binary_f1": round(f1_score(labels, predictions, average="binary", zero_division=0) * 100, 2),
        "precision": round(precision_score(labels, predictions, average="binary", zero_division=0) * 100, 2),
        "recall": round(recall_score(labels, predictions, average="binary", zero_division=0) * 100, 2),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def log_metrics(
    experiment: str,
    model: str,
    split: str,
    seed: int,
    metrics: dict[str, float | int],
    notes: str = "",
    output_path: Path = RESULTS_CSV,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = output_path.is_file()

    row = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "experiment": experiment,
        "model": model,
        "split": split,
        "seed": seed,
        **metrics,
        "notes": notes,
    }

    with open(output_path, "a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def print_metrics(experiment: str, split: str, metrics: dict[str, float | int]) -> None:
    print(f"=== {experiment} ({split}) ===")
    print(
        f"Acc: {metrics['accuracy']:.2f}% | "
        f"Macro-F1: {metrics['macro_f1']:.2f}% | "
        f"Binary-F1: {metrics['binary_f1']:.2f}% | "
        f"P: {metrics['precision']:.2f}% | "
        f"R: {metrics['recall']:.2f}%"
    )
    print(
        f"Confusion Matrix | TN={metrics['tn']} FP={metrics['fp']} "
        f"FN={metrics['fn']} TP={metrics['tp']}"
    )


def evaluate_and_log(
    experiment: str,
    model: str,
    split: str,
    seed: int,
    labels: Sequence[int],
    predictions: Sequence[int],
    notes: str = "",
    output_path: Path = RESULTS_CSV,
) -> dict[str, float | int]:
    metrics = compute_metrics(labels, predictions)
    print_metrics(experiment, split, metrics)
    log_metrics(experiment, model, split, seed, metrics, notes=notes, output_path=output_path)
    return metrics
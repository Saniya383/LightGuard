from __future__ import annotations

from pathlib import Path
from typing import Dict, Any

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
)
from torch.utils.data import DataLoader

from lightguard.data import TrafficImageDataset
from lightguard.model import build_lightguard
from lightguard.splits import create_splits


IMAGES_FOLDER = Path("data/training")
MODEL_PATH = Path("models/lightguard_binary.pth")
RESULTS_PATH = Path("results/lightguard_metrics.npy")
BATCH_SIZE = 256


def evaluate() -> Dict[str, Any]:
    
    device = "cuda" if torch.cuda.is_available() else "cpu"

    dataset = TrafficImageDataset(IMAGES_FOLDER)
    splits = create_splits(dataset)
    test_loader = DataLoader(splits.test, batch_size=BATCH_SIZE, shuffle=False)

    num_classes = len(dataset.classes)
    model = build_lightguard(num_classes=num_classes)
    checkpoint = torch.load(MODEL_PATH, map_location=device)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()

    all_targets = []
    all_preds = []

    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            preds = outputs.argmax(dim=1).cpu().numpy()

            all_targets.extend(targets.numpy().tolist())
            all_preds.extend(preds.tolist())

    y_true = np.array(all_targets)
    y_pred = np.array(all_preds)

    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(num_classes)), zero_division=0
    )
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))

    print("\n")
    print("LightGuard Classification Report (Test Split)")
    print("\n")
    print(
        classification_report(
            y_true,
            y_pred,
            target_names=dataset.classes,
            zero_division=0,
            digits=4,
        )
    )
    print(f"Accuracy: {acc:.4f}")
    print(
        f"Macro Precision: {precision_macro:.4f}, "
        f"Macro Recall: {recall_macro:.4f}, "
        f"Macro F1: {f1_macro:.4f}"
    )
    
    print("\n" + "="*80)
    print("Confusion Matrix")
    print("\n")
    # Header
    print(f"{'':>15}Predicted")
    print(f"{'':>15}", end="")
    for cls in dataset.classes:
        print(f"{cls:>15}", end="")
    print()
    print(f"{'Actual':>10}")
    # Matrix rows
    for i, cls in enumerate(dataset.classes):
        print(f"{cls:>15}", end="")
        for j in range(num_classes):
            print(f"{cm[i, j]:>15}", end="")
        print()
    print("\n")

    metrics = {
        "classes": dataset.classes,
        "accuracy": float(acc),
        "precision_per_class": precision.tolist(),
        "recall_per_class": recall.tolist(),
        "f1_per_class": f1.tolist(),
        "support_per_class": support.tolist(),
        "precision_macro": float(precision_macro),
        "recall_macro": float(recall_macro),
        "f1_macro": float(f1_macro),
        "confusion_matrix": cm.tolist(),
    }

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.save(RESULTS_PATH, metrics, allow_pickle=True)
    print(f"Saved metrics to: {RESULTS_PATH}")
    return metrics


def main() -> None:
    evaluate()


if __name__ == "__main__":
    main()


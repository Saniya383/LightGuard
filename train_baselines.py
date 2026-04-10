from __future__ import annotations

from pathlib import Path
from typing import Dict, Any, List

import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from torch import nn, optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from lightguard.baselines import build_baseline
from lightguard.data import TrafficImageDataset
from lightguard.model import build_lightguard, GhostModule
from lightguard.splits import create_splits


IMAGES_FOLDER = Path("data/training")
RESULTS_DIR = Path("results")
RUNS_PER_MODEL = 1
EPOCHS = 10
BATCH_SIZE = 128
LEARNING_RATE = 1e-3


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
) -> None:
    model.train()
    for inputs, targets in tqdm(loader, leave=False, desc="Training"):
        inputs, targets = inputs.to(device, non_blocking=True), targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()


def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    num_classes: int,
) -> Dict[str, Any]:
    model.eval()
    all_targets: List[int] = []
    all_preds: List[int] = []

    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            preds = outputs.argmax(dim=1).cpu().numpy()
            all_targets.extend(targets.numpy().tolist())
            all_preds.extend(preds.tolist())

    y_true = np.array(all_targets)
    y_pred = np.array(all_preds)

    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=list(range(num_classes)),
        average="macro",
        zero_division=0,
    )
    return {
        "accuracy": float(acc),
        "precision_macro": float(precision),
        "recall_macro": float(recall),
        "f1_macro": float(f1),
    }


def run_experiments() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = TrafficImageDataset(IMAGES_FOLDER)
    num_classes = len(dataset.classes)
    splits = create_splits(dataset)

    train_loader = DataLoader(
        splits.train, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True
    )
    val_loader = DataLoader(
        splits.val, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True
    )
    test_loader = DataLoader(
        splits.test, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True
    )

    model_names = [
        "LightGuard",
        "1D-CNN",
        "TCN",
        "CNN-BiLSTM",
        "ViT",
        "MAGRU",
        "ShuffleNetV2",
        "GhostNet",
    ]

    all_results: Dict[str, List[Dict[str, Any]]] = {name: [] for name in model_names}

    for name in model_names:
        print(f"=== Training model: {name} ===")
        for run in range(RUNS_PER_MODEL):
            print(f"Run {run + 1}/{RUNS_PER_MODEL}")

            if name.lower() == "lightguard":
                model = build_lightguard(num_classes=num_classes)
            elif name.lower() == "ghostnet":
                model = build_baseline("ghostnet", num_classes, ghost_module_cls=GhostModule)
            else:
                model = build_baseline(name.lower(), num_classes)

            model.to(device)
            criterion = nn.CrossEntropyLoss()
            optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

            for epoch in range(1, EPOCHS + 1):
                print(f"Epoch {epoch}/{EPOCHS}", end=" ")
                train_one_epoch(model, train_loader, criterion, optimizer, device)
                val_metrics = evaluate_model(model, val_loader, device, num_classes)
                print(f"- Val Acc: {val_metrics['accuracy']:.4f}")

            metrics = evaluate_model(model, test_loader, device, num_classes)
            all_results[name].append(metrics)

    # Aggregate and save results
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary: Dict[str, Dict[str, float]] = {}
    for name, runs in all_results.items():
        accs = [r["accuracy"] for r in runs]
        precs = [r["precision_macro"] for r in runs]
        recs = [r["recall_macro"] for r in runs]
        f1s = [r["f1_macro"] for r in runs]
        summary[name] = {
            "accuracy_mean": float(np.mean(accs)),
            "accuracy_std": float(np.std(accs)),
            "precision_macro_mean": float(np.mean(precs)),
            "recall_macro_mean": float(np.mean(recs)),
            "f1_macro_mean": float(np.mean(f1s)),
        }

    np.save(RESULTS_DIR / "baseline_results.npy", {"runs": all_results, "summary": summary}, allow_pickle=True)
    print("Saved baseline and LightGuard comparison results to results/baseline_results.npy")


def main() -> None:
    run_experiments()


if __name__ == "__main__":
    main()


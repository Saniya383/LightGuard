"""
Comprehensive Model Testing Script for LightGuard
Tests trained models on test split with detailed metrics and visualizations
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, Any, Tuple

import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    auc,
)
from torch.utils.data import DataLoader

from lightguard.data import TrafficImageDataset
from lightguard.model import build_lightguard
from lightguard.splits import create_splits


# Configuration
IMAGES_FOLDER = Path("data/training")
MODELS_FOLDER = Path("models")
RESULTS_FOLDER = Path("results/test_results")
BATCH_SIZE = 256
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class ModelTester:
    """Comprehensive model testing utility"""

    def __init__(self, batch_size: int = BATCH_SIZE, device: str = DEVICE):
        self.batch_size = batch_size
        self.device = device
        self.dataset = None
        self.splits = None
        self.test_loader = None

    def load_data(self, images_folder: Path = IMAGES_FOLDER):
        """Load dataset and create test loader"""
        print(f"Loading dataset from {images_folder}...")
        self.dataset = TrafficImageDataset(images_folder)
        self.splits = create_splits(self.dataset)
        self.test_loader = DataLoader(
            self.splits.test,
            batch_size=self.batch_size,
            shuffle=False
        )
        print(f"Dataset loaded: {len(self.dataset)} samples")
        print(f"Classes: {self.dataset.classes}")
        print(f"Test set size: {len(self.splits.test)} samples\n")

    def load_model(self, model_path: Path) -> torch.nn.Module:
        """Load trained model"""
        num_classes = len(self.dataset.classes)
        model = build_lightguard(num_classes=num_classes)
        checkpoint = torch.load(model_path, map_location=self.device)
        model.load_state_dict(checkpoint["state_dict"])
        model.to(self.device)
        model.eval()
        return model

    def test_model(self, model: torch.nn.Module, model_name: str = "LightGuard") -> Dict[str, Any]:
        """Test model on test split and collect metrics"""
        print(f"Testing {model_name}...")

        all_targets = []
        all_preds = []
        all_probs = []
        inference_times = []

        with torch.no_grad():
            for inputs, targets in self.test_loader:
                inputs = inputs.to(self.device)

                # Measure inference time
                start_time = time.time()
                outputs = model(inputs)
                inference_times.append(time.time() - start_time)

                preds = outputs.argmax(dim=1).cpu().numpy()
                probs = torch.softmax(outputs, dim=1).cpu().numpy()

                all_targets.extend(targets.numpy().tolist())
                all_preds.extend(preds.tolist())
                all_probs.extend(probs)

        y_true = np.array(all_targets)
        y_pred = np.array(all_preds)
        y_probs = np.array(all_probs)

        # Calculate metrics
        acc = accuracy_score(y_true, y_pred)
        precision, recall, f1, support = precision_recall_fscore_support(
            y_true, y_pred, labels=list(range(len(self.dataset.classes))), zero_division=0
        )
        precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
            y_true, y_pred, average="macro", zero_division=0
        )
        cm = confusion_matrix(y_true, y_pred, labels=list(range(len(self.dataset.classes))))

        # Inference time stats
        total_inference_time = sum(inference_times)
        avg_time_per_sample = total_inference_time / len(y_true)
        samples_per_second = len(y_true) / total_inference_time

        # Calculate ROC-AUC for binary classification
        roc_auc = None
        if len(self.dataset.classes) == 2:
            roc_auc = roc_auc_score(y_true, y_probs[:, 1])

        metrics = {
            "model_name": model_name,
            "classes": self.dataset.classes,
            "accuracy": float(acc),
            "precision_per_class": precision.tolist(),
            "recall_per_class": recall.tolist(),
            "f1_per_class": f1.tolist(),
            "support_per_class": support.tolist(),
            "precision_macro": float(precision_macro),
            "recall_macro": float(recall_macro),
            "f1_macro": float(f1_macro),
            "confusion_matrix": cm.tolist(),
            "roc_auc": float(roc_auc) if roc_auc else None,
            "inference_time_total_seconds": total_inference_time,
            "inference_time_per_sample_ms": avg_time_per_sample * 1000,
            "samples_per_second": samples_per_second,
            "total_test_samples": len(y_true),
        }

        return {
            "metrics": metrics,
            "y_true": y_true,
            "y_pred": y_pred,
            "y_probs": y_probs,
        }

    def print_results(self, results: Dict[str, Any]):
        """Print detailed test results"""
        metrics = results["metrics"]
        y_true = results["y_true"]
        y_pred = results["y_pred"]

        print("\n" + "="*80)
        print(f"{metrics['model_name']} - Detailed Test Results")
        print("="*80 + "\n")

        # Classification Report
        print("Classification Report:")
        print("-" * 80)
        print(
            classification_report(
                y_true,
                y_pred,
                target_names=self.dataset.classes,
                zero_division=0,
                digits=4,
            )
        )

        # Summary Metrics
        print("\nSummary Metrics:")
        print("-" * 80)
        print(f"Overall Accuracy:        {metrics['accuracy']:.4f}")
        print(f"Macro Precision:         {metrics['precision_macro']:.4f}")
        print(f"Macro Recall:            {metrics['recall_macro']:.4f}")
        print(f"Macro F1-Score:          {metrics['f1_macro']:.4f}")

        if metrics["roc_auc"] is not None:
            print(f"ROC-AUC Score:           {metrics['roc_auc']:.4f}")

        # Inference Performance
        print("\nInference Performance:")
        print("-" * 80)
        print(f"Total Test Samples:      {metrics['total_test_samples']}")
        print(f"Total Inference Time:    {metrics['inference_time_total_seconds']:.4f}s")
        print(f"Time per Sample:         {metrics['inference_time_per_sample_ms']:.4f}ms")
        print(f"Throughput:              {metrics['samples_per_second']:.0f} samples/sec")

        # Confusion Matrix
        print("\nConfusion Matrix:")
        print("-" * 80)
        cm = np.array(metrics["confusion_matrix"])
        print(f"{'':>15}Predicted")
        print(f"{'':>15}", end="")
        for cls in self.dataset.classes:
            print(f"{cls:>15}", end="")
        print()
        print(f"{'Actual':>10}")
        for i, cls in enumerate(self.dataset.classes):
            print(f"{cls:>15}", end="")
            for j in range(len(self.dataset.classes)):
                print(f"{cm[i, j]:>15}", end="")
            print()

        # Per-class metrics
        print("\nPer-Class Metrics:")
        print("-" * 80)
        print(f"{'Class':<15} {'Precision':<15} {'Recall':<15} {'F1-Score':<15} {'Support':<15}")
        for i, cls in enumerate(self.dataset.classes):
            print(
                f"{cls:<15} "
                f"{metrics['precision_per_class'][i]:<15.4f} "
                f"{metrics['recall_per_class'][i]:<15.4f} "
                f"{metrics['f1_per_class'][i]:<15.4f} "
                f"{metrics['support_per_class'][i]:<15.0f}"
            )

        print("\n" + "="*80 + "\n")

    def save_results(self, results: Dict[str, Any], model_name: str = "lightguard"):
        """Save test results to disk"""
        RESULTS_FOLDER.mkdir(parents=True, exist_ok=True)

        # Save metrics as JSON
        metrics_file = RESULTS_FOLDER / f"{model_name}_test_metrics.json"
        with open(metrics_file, "w") as f:
            json.dump(results["metrics"], f, indent=2)
        print(f"Saved metrics to: {metrics_file}")

        # Save predictions
        predictions_file = RESULTS_FOLDER / f"{model_name}_predictions.npz"
        np.savez(
            predictions_file,
            y_true=results["y_true"],
            y_pred=results["y_pred"],
            y_probs=results["y_probs"],
        )
        print(f"Saved predictions to: {predictions_file}")

    def plot_confusion_matrix(self, results: Dict[str, Any], model_name: str = "lightguard"):
        """Plot and save confusion matrix"""
        cm = np.array(results["metrics"]["confusion_matrix"])

        fig, ax = plt.subplots(figsize=(8, 6))
        im = ax.imshow(cm, interpolation='nearest', cmap='Blues')

        # Add colorbar
        cbar = plt.colorbar(im, ax=ax, label='Count')

        # Set ticks and labels
        ax.set_xticks(np.arange(len(self.dataset.classes)))
        ax.set_yticks(np.arange(len(self.dataset.classes)))
        ax.set_xticklabels(self.dataset.classes)
        ax.set_yticklabels(self.dataset.classes)

        # Rotate labels
        plt.xticks(rotation=45, ha='right')

        # Add text annotations
        for i in range(len(self.dataset.classes)):
            for j in range(len(self.dataset.classes)):
                text = ax.text(j, i, str(cm[i, j]),
                             ha="center", va="center", color="black", fontsize=12, fontweight='bold')

        ax.set_title(f"{model_name} - Confusion Matrix")
        ax.set_ylabel("True Label")
        ax.set_xlabel("Predicted Label")
        plt.tight_layout()

        RESULTS_FOLDER.mkdir(parents=True, exist_ok=True)
        plot_file = RESULTS_FOLDER / f"{model_name}_confusion_matrix.png"
        plt.savefig(plot_file, dpi=150)
        print(f"Saved confusion matrix plot to: {plot_file}")
        plt.close()

    def plot_roc_curve(self, results: Dict[str, Any], model_name: str = "lightguard"):
        """Plot and save ROC curve for binary classification"""
        if len(self.dataset.classes) != 2:
            print("ROC curve only applicable for binary classification")
            return

        y_true = results["y_true"]
        y_probs = results["y_probs"]

        fpr, tpr, _ = roc_curve(y_true, y_probs[:, 1])
        roc_auc = auc(fpr, tpr)

        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC curve (AUC = {roc_auc:.4f})")
        plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--", label="Random Classifier")
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title(f"{model_name} - ROC Curve")
        plt.legend(loc="lower right")
        plt.tight_layout()

        RESULTS_FOLDER.mkdir(parents=True, exist_ok=True)
        plot_file = RESULTS_FOLDER / f"{model_name}_roc_curve.png"
        plt.savefig(plot_file, dpi=150)
        print(f"Saved ROC curve plot to: {plot_file}")
        plt.close()

    def plot_metrics_comparison(self, all_results: Dict[str, Dict[str, Any]]):
        """Plot metrics comparison across models"""
        model_names = list(all_results.keys())
        accuracies = [all_results[m]["metrics"]["accuracy"] for m in model_names]
        precisions = [all_results[m]["metrics"]["precision_macro"] for m in model_names]
        recalls = [all_results[m]["metrics"]["recall_macro"] for m in model_names]
        f1_scores = [all_results[m]["metrics"]["f1_macro"] for m in model_names]

        x = np.arange(len(model_names))
        width = 0.2

        fig, ax = plt.subplots(figsize=(12, 6))
        ax.bar(x - 1.5*width, accuracies, width, label="Accuracy", alpha=0.8)
        ax.bar(x - 0.5*width, precisions, width, label="Precision", alpha=0.8)
        ax.bar(x + 0.5*width, recalls, width, label="Recall", alpha=0.8)
        ax.bar(x + 1.5*width, f1_scores, width, label="F1-Score", alpha=0.8)

        ax.set_xlabel("Models")
        ax.set_ylabel("Score")
        ax.set_title("Model Performance Comparison")
        ax.set_xticks(x)
        ax.set_xticklabels(model_names, rotation=45, ha="right")
        ax.legend()
        ax.set_ylim([0.7, 1.0])
        ax.grid(axis="y", alpha=0.3)

        plt.tight_layout()
        RESULTS_FOLDER.mkdir(parents=True, exist_ok=True)
        plot_file = RESULTS_FOLDER / "metrics_comparison.png"
        plt.savefig(plot_file, dpi=150)
        print(f"Saved metrics comparison plot to: {plot_file}")
        plt.close()


def main():
    parser = argparse.ArgumentParser(description="Test LightGuard and baseline models")
    parser.add_argument("--model", type=str, default="lightguard_binary.pth",
                        help="Model checkpoint to test (default: lightguard_binary.pth)")
    parser.add_argument("--model-name", type=str, default="LightGuard",
                        help="Display name for the model (default: LightGuard)")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE,
                        help=f"Batch size for testing (default: {BATCH_SIZE})")
    parser.add_argument("--device", type=str, default=DEVICE,
                        help=f"Device to use for testing (default: {DEVICE})")
    parser.add_argument("--visualize", action="store_true",
                        help="Generate plots (confusion matrix, ROC curve)")
    parser.add_argument("--compare", action="store_true",
                        help="Compare with baseline results if available")

    args = parser.parse_args()

    print("="*80)
    print("LightGuard Model Testing Suite")
    print("="*80 + "\n")

    # Initialize tester
    tester = ModelTester(batch_size=args.batch_size, device=args.device)
    tester.load_data()

    # Test the model
    model_path = MODELS_FOLDER / args.model
    if not model_path.exists():
        print(f"Error: Model not found at {model_path}")
        return

    model = tester.load_model(model_path)
    results = tester.test_model(model, model_name=args.model_name)

    # Print results
    tester.print_results(results)

    # Save results
    tester.save_results(results, model_name=args.model)

    # Generate visualizations
    if args.visualize:
        print("Generating visualizations...")
        tester.plot_confusion_matrix(results, model_name=args.model)
        tester.plot_roc_curve(results, model_name=args.model)

    # Compare with baseline results if available
    if args.compare:
        baseline_metrics_file = Path("results/lightguard_metrics.npy")
        if baseline_metrics_file.exists():
            print("\nBaseline metrics found, loading for comparison...")
            baseline_metrics = np.load(baseline_metrics_file, allow_pickle=True).item()
            print(f"Baseline Accuracy: {baseline_metrics.get('accuracy', 'N/A'):.4f}")
            print(f"Current Model Accuracy: {results['metrics']['accuracy']:.4f}")

    print("\nTesting complete!")


if __name__ == "__main__":
    main()

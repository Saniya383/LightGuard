from __future__ import annotations

from pathlib import Path

import torch
from torch import nn, optim
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

from lightguard.data import TrafficImageDataset
from lightguard.model import build_lightguard
IMAGES_FOLDER = Path("data/training")
MODEL_OUTPUT_PATH = Path("models/lightguard_binary.pth")
EPOCHS = 20  
BATCH_SIZE = 64 
LEARNING_RATE = 1e-3


def train() -> None:

    device: str | torch.device = "cuda" if torch.cuda.is_available() else "cpu"

    dataset = TrafficImageDataset(IMAGES_FOLDER)
    num_classes = len(dataset.classes)

    # 80/20 train/val split
    val_size = max(1, int(0.2 * len(dataset)))
    train_size = len(dataset) - val_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2
    )

    model = build_lightguard(num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for inputs, targets in tqdm(
            train_loader, desc=f"Epoch {epoch}/{EPOCHS} [train]"
        ):
            inputs, targets = inputs.to(device), targets.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

        avg_loss = total_loss / total
        train_acc = 100.0 * correct / total

        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for inputs, targets in tqdm(
                val_loader, desc=f"Epoch {epoch}/{EPOCHS} [val]"
            ):
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, targets)

                val_loss += loss.item() * inputs.size(0)
                _, predicted = outputs.max(1)
                val_total += targets.size(0)
                val_correct += predicted.eq(targets).sum().item()

        avg_val_loss = val_loss / val_total
        val_acc = 100.0 * val_correct / val_total
        print(
            f"Epoch {epoch}: "
            f"train_loss={avg_loss:.4f}, train_acc={train_acc:.2f}%, "
            f"val_loss={avg_val_loss:.4f}, val_acc={val_acc:.2f}%"
        )

    MODEL_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "classes": dataset.classes,
        },
        MODEL_OUTPUT_PATH,
    )
    print(f"Saved trained model to: {MODEL_OUTPUT_PATH}")


def main() -> None:
    train()


if __name__ == "__main__":
    main()


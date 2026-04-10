from __future__ import annotations

from pathlib import Path

import torch
from torch.nn import functional as F

from lightguard.data import (
    preprocess_pcap_file_to_images,
    TrafficImageDataset,
)
from lightguard.model import build_lightguard


# Simple configuration: model path and working directory are defined here.
# The model is trained with classes such as "Normal", "DDoS", "OS_Fingerprinting", etc.
MODEL_PATH = Path("models/lightguard_multiclass.pth")
WORK_DIR = Path("runtime")


def load_model(model_path: Path, device: str) -> tuple[torch.nn.Module, list[str]]:
    checkpoint = torch.load(model_path, map_location=device)
    classes = checkpoint.get("classes")
    if classes is None:
        raise ValueError("Checkpoint must contain 'classes' list.")

    model = build_lightguard(num_classes=len(classes))
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()
    return model, classes


def infer_on_pcap(model_path: Path, pcap_path: Path, work_dir: Path, device: str) -> None:
    # Preprocess a single PCAP into temporary images
    temp_out = work_dir / "temp_infer_images"
    session_label_dir = temp_out / "Session"
    preprocess_pcap_file_to_images(
        pcap_path=pcap_path,
        output_label_dir=session_label_dir,
        base_prefix=pcap_path.stem,
    )

    dataset = TrafficImageDataset(temp_out)
    loader = torch.utils.data.DataLoader(dataset, batch_size=64, shuffle=False)

    model, classes = load_model(model_path, device)

    all_probs = []
    with torch.no_grad():
        for inputs, _ in loader:
            inputs = inputs.to(device)
            logits = model(inputs)
            probs = F.softmax(logits, dim=1)
            all_probs.append(probs.cpu())

    if not all_probs:
        print("No sessions extracted from PCAP.")
        return

    probs = torch.cat(all_probs, dim=0)
    avg_probs = probs.mean(dim=0)
    conf, idx = torch.max(avg_probs, dim=0)

    label = classes[int(idx)]
    if label.lower() == "normal":
        print(f"Result: NORMAL traffic (confidence {float(conf) * 100:.2f}%)")
    else:
        print(
            f"Result: ATTACK detected – type = {label} "
            f"(confidence {float(conf) * 100:.2f}%)"
        )


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Set the PCAP file you want to test here:
    # Example: pcap_to_test = Path("Data/Edge-IIoTset/Attack traffic/DDoS TCP SYN Flood Attacks.pcap")
    pcap_to_test = Path(
        "CHANGE_THIS_TO_YOUR_PCAP_PATH.pcap"
    )  # TODO: update this path before running

    if not pcap_to_test.exists():
        print(f"PCAP file not found: {pcap_to_test}")
        return

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    infer_on_pcap(
        model_path=MODEL_PATH,
        pcap_path=pcap_to_test,
        work_dir=WORK_DIR,
        device=device,
    )


if __name__ == "__main__":
    main()


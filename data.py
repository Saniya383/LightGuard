from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
from PIL import Image
from scapy.all import PcapReader  # type: ignore[import]
from torch.utils.data import Dataset
import torch


SESSION_KEY_FIELDS = ("src", "dst", "sport", "dport", "proto")


def session_key(pkt) -> Tuple[str, str, int, int, int]:
    """Build a 5-tuple session key from a Scapy packet."""
    ip = pkt.getlayer("IP") or pkt.getlayer("IPv6")
    if ip is None or not hasattr(ip, "src"):
        # Non-IP traffic: hash the raw bytes and put in a dummy session
        raw_bytes = bytes(pkt)
        digest = hashlib.sha1(raw_bytes).hexdigest()
        return (digest, digest, 0, 0, 0)

    src = ip.src
    dst = ip.dst
    proto = int(ip.proto) if hasattr(ip, "proto") else 0

    sport = 0
    dport = 0
    l4 = pkt.getlayer("TCP") or pkt.getlayer("UDP")
    if l4 is not None:
        sport = int(getattr(l4, "sport", 0))
        dport = int(getattr(l4, "dport", 0))

    return (src, dst, sport, dport, proto)


def bytes_from_session(pkts: Iterable) -> bytes:
    """Concatenate packet bytes from packets in a session."""
    chunks = []
    for pkt in pkts:
        chunks.append(packet_bytes(pkt, strip_link_layer=True))
    return b"".join(chunks)


def packet_bytes(pkt, strip_link_layer: bool = True) -> bytes:
    """
    Convert a Scapy packet to bytes.

    If `strip_link_layer=True`, we try to remove link-layer (Ethernet) headers
    by taking the IP/IPv6 layer bytes when present. This roughly aligns with the
    paper's "remove MAC address to avoid bias" guidance, while keeping code simple.
    """
    if not strip_link_layer:
        return bytes(pkt)

    ip = pkt.getlayer("IP") or pkt.getlayer("IPv6")
    if ip is not None:
        return bytes(ip)
    return bytes(pkt)


def session_bytes_to_image_bytes(
    data: bytes, fixed_len: int = 28 * 28
) -> np.ndarray:
    """
    Convert variable-length session bytes to a fixed-size 28x28 grayscale image array.

    * Truncate or zero-pad to `fixed_len` bytes.
    * Map raw bytes [0,255] directly to pixel intensities.
    """
    arr = np.frombuffer(data, dtype=np.uint8)
    if arr.size >= fixed_len:
        arr = arr[:fixed_len]
    else:
        padded = np.zeros(fixed_len, dtype=np.uint8)
        padded[: arr.size] = arr
        arr = padded
    img = arr.reshape(28, 28)
    return img


@dataclass
class PreprocessConfig:
    dataset_root: Path
    output_root: Path
    label: str


def preprocess_pcap_to_images(cfg: PreprocessConfig) -> None:
    """
    Convert .pcap files under `dataset_root` to 28x28 grayscale PNG images.

    Images are written to: output_root / label / <pcap_name>_<session_idx>.png
    """
    cfg.output_root.mkdir(parents=True, exist_ok=True)
    label_dir = cfg.output_root / cfg.label
    label_dir.mkdir(parents=True, exist_ok=True)

    pcap_paths = list(cfg.dataset_root.glob("*.pcap"))
    for pcap_path in pcap_paths:
        preprocess_pcap_file_to_images(
            pcap_path=pcap_path,
            output_label_dir=label_dir,
            base_prefix=pcap_path.stem,
        )


def preprocess_pcap_file_to_images(
    pcap_path: Path,
    output_label_dir: Path,
    base_prefix: str | None = None,
    fixed_len: int = 28 * 28,
) -> int:
    """
    Convert ONE PCAP into session images.

    - Sessions are grouped by 5-tuple (src, dst, sport, dport, proto).
    - Session bytes are truncated/padded to 784 bytes.
    - Each byte becomes a pixel intensity (0-255) in a 28x28 grayscale image.

    Returns the number of session images written.
    """
    output_label_dir.mkdir(parents=True, exist_ok=True)
    if base_prefix is None:
        base_prefix = pcap_path.stem

    sessions: Dict[Tuple[str, str, int, int, int], List] = {}
    with PcapReader(str(pcap_path)) as reader:
        for pkt in reader:
            key = session_key(pkt)
            sessions.setdefault(key, []).append(pkt)

    written = 0
    for idx, (_k, pkts) in enumerate(sessions.items()):
        raw = bytes_from_session(pkts)
        img_arr = session_bytes_to_image_bytes(raw, fixed_len=fixed_len)
        img = Image.fromarray(img_arr, mode="L")
        out_name = f"{base_prefix}_sess{idx:05d}.png"
        img.save(output_label_dir / out_name)
        written += 1
    return written


class TrafficImageDataset(Dataset):
    """
    Simple dataset for 28x28 grayscale images saved by the preprocessing step.

    Directory layout:
        root/
            Normal/
                *.png
            AttackType1/
                *.png
            AttackType2/
                *.png
            ...
    """

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.samples: List[Tuple[Path, int]] = []
        self.classes: List[str] = []
        self.class_to_idx: Dict[str, int] = {}

        for cls_name in sorted(os.listdir(self.root)):
            cls_dir = self.root / cls_name
            if not cls_dir.is_dir():
                continue
            idx = len(self.classes)
            self.classes.append(cls_name)
            self.class_to_idx[cls_name] = idx

            for img_name in os.listdir(cls_dir):
                if not img_name.lower().endswith(".png"):
                    continue
                self.samples.append((cls_dir / img_name, idx))

    def __len__(self) -> int:  # type: ignore[override]
        return len(self.samples)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:  # type: ignore[override]
        path, label = self.samples[index]
        img = Image.open(path).convert("L")
        arr = np.asarray(img, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(arr).unsqueeze(0)  # (1, 28, 28)
        return tensor, label

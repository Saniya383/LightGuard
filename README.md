# LightGuard: Lightweight Malicious Traffic Detection for IoT

LightGuard is a lightweight CNN-based malicious traffic detection system designed
for **device–edge–cloud** IoT deployments. It converts raw network traffic into
28×28 grayscale images and performs efficient inference on resource-constrained
IoT gateways.

This repository contains:

- `lightguard/` – model and data utilities (Ghost module, LRB blocks, LightGuard CNN)
- `preprocess_data.py` – simple script that reads from `Data/` and creates images
- `train_lightguard.py` – simple training script (no command-line arguments)
- `run_gateway_detector.py` – simple inference script; you just set one PCAP path in the code

## 1. Virtual Environment and Dependencies

From the project root (`c:\\LIGHTGUARD`), a virtual environment has already been created:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If you ever need to recreate it, delete `.venv` and run the commands above.

Key dependencies (see `requirements.txt` for full list):

- **PyTorch / torchvision** – LightGuard CNN, training and inference
- **scapy** – PCAP parsing and session reconstruction
- **Pillow, numpy, pandas, tqdm** – image handling, data utilities, progress bars

## 2. System Architecture (Summary)

- **Device layer** – IoT sensors/cameras; only generate traffic.
- **Edge layer (gateway)** – runs traffic preprocessing and the LightGuard model for
  low-latency classification under CPU/memory constraints.
- **Cloud layer** – stores large datasets (Edge-IIoTset, ToN-IoT, CIC IoT 2023, USTC-TFC2016),
  performs offline training, and periodically pushes updated models to gateways.

Traffic is segmented into sessions using the 5‑tuple
`(source IP, destination IP, source port, destination port, protocol)`, cleaned,
truncated/padded to **784 bytes**, and reshaped into **28×28 grayscale images**. These
are the inputs to the LightGuard CNN.

## 3. Execution Scripts

### 3.0 Preprocess datasets from `Data/` (binary Normal vs Attack)

This workspace already includes datasets under `Data/`:

- `Data/Edge-IIoTset`
- `Data/USTC-TFC2016`

Run this once to create the training images:

```powershell
.\.venv\Scripts\Activate.ps1
python preprocess_data.py
```

Output layout (binary labels only):

```text
preprocessed/normal_attack_images/
  Normal/   # sessions from Edge-IIoTset Normal traffic + USTC Benign
  Attack/   # sessions from Edge-IIoTset Attack traffic + USTC Malware
```

Each image is 28×28 and each **byte from the session becomes one pixel value 0–255**.

### 3.1 Preprocess Edge-IIoTset (Cloud / Preprocessing Phase)

You can still use `preprocess_edge_iot.py` if you want Edge‑IIoTset-only images,
but for the main binary detection task you only need `preprocess_data.py`.

### 3.2 Train LightGuard Model (Cloud Layer)

Train the CNN on the binary (Normal vs Attack) images:

```powershell
.\.venv\Scripts\Activate.ps1
python train_lightguard.py
```

This script:

- Reads images from `preprocessed/normal_attack_images/Normal` and `/Attack`.
- Builds the **LightGuard** model (initial 3×3/stride‑2 conv + 8 LRB modules).
- Uses **cross‑entropy loss** and **Adam** optimizer.
- Splits the dataset into **train/val** and reports accuracy.
- Saves `models/lightguard_binary.pth` containing weights and class names.

### 3.3 Edge Gateway Inference (Device / Edge Phase)

Run the trained model on new PCAP traffic at the gateway:

1. Open `run_gateway_detector.py`.
2. Set the `pcap_to_test` path near the bottom of the file.
3. Then run:

```powershell
.\.venv\Scripts\Activate.ps1
python run_gateway_detector.py
```

The script:

- Preprocesses the PCAP into temporary 28×28 images (sessions).
- Loads `models/lightguard_binary.pth`.
- Computes average softmax probabilities across sessions.
- Outputs **Normal / Attack** prediction with confidence.

## 4. Notes and Extensions

- You can adapt `preprocess_edge_iot.py` to other datasets (ToN-IoT, CIC IoT 2023, USTC-TFC2016)
  by pointing `--edge-root` to corresponding PCAP directories.
- For deployment, copy `models/lightguard_model.pth` and `run_gateway_detector.py` to
  the IoT gateway, install dependencies using `requirements.txt`, and schedule the
  script to run on captured traffic streams.


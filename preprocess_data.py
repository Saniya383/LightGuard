import os
import random
import csv
import shutil
import numpy as np
from PIL import Image
from scapy.all import IP, Raw, PcapReader
from collections import defaultdict

# Expanded list of PCAPs for comprehensive training dataset
FALLBACK_PCAP_FILES = [
    # Edge-IIoTset Normal traffic (10 sensor types)
    r"Data\Edge-IIoTset\Normal traffic\Distance\Distance.pcap",
    r"Data\Edge-IIoTset\Normal traffic\Flame_Sensor\Flame_Sensor.pcap",
    r"Data\Edge-IIoTset\Normal traffic\Heart_Rate\Heart_Rate.pcap",
    r"Data\Edge-IIoTset\Normal traffic\IR_Receiver\IR_Receiver.pcap",c
    r"Data\Edge-IIoTset\Normal traffic\Modbus\Modbus.pcap",
    r"Data\Edge-IIoTset\Normal traffic\phValue\phValue.pcap",
    r"Data\Edge-IIoTset\Normal traffic\Soil_Moisture\Soil_Moisture.pcap",
    r"Data\Edge-IIoTset\Normal traffic\Sound_Sensor\Sound_Sensor.pcap",
    r"Data\Edge-IIoTset\Normal traffic\Temperature_and_Humidity\Temperature_and_Humidity.pcap",
    r"Data\Edge-IIoTset\Normal traffic\Water_Level\Water_Level.pcap",
    # USTC-TFC2016 Benign traffic (8 applications)
    r"Data\USTC-TFC2016\Benign\BitTorrent.pcap",
    r"Data\USTC-TFC2016\Benign\Facetime.pcap",
    r"Data\USTC-TFC2016\Benign\FTP.pcap",
    r"Data\USTC-TFC2016\Benign\Gmail.pcap",
    r"Data\USTC-TFC2016\Benign\MySQL.pcap",
    r"Data\USTC-TFC2016\Benign\Outlook.pcap",
    r"Data\USTC-TFC2016\Benign\Skype.pcap",
    r"Data\USTC-TFC2016\Benign\WorldOfWarcraft.pcap",
    r"Data\USTC-TFC2016\Benign\SMB\SMB\SMB-1.pcap",
    r"Data\USTC-TFC2016\Benign\SMB\SMB\SMB-2.pcap",
    r"Data\USTC-TFC2016\Benign\Weibo\Weibo\Weibo-1.pcap",
    r"Data\USTC-TFC2016\Benign\Weibo\Weibo\Weibo-2.pcap",
    r"Data\USTC-TFC2016\Benign\Weibo\Weibo\Weibo-3.pcap",
    r"Data\USTC-TFC2016\Benign\Weibo\Weibo\Weibo-4.pcap",
    # Edge-IIoTset Attack traffic (14 attack types)
    r"Data\Edge-IIoTset\Attack traffic\Backdoor_attack.pcap",
    r"Data\Edge-IIoTset\Attack traffic\DDoS HTTP Flood Attacks.pcap",
    r"Data\Edge-IIoTset\Attack traffic\DDoS ICMP Flood Attacks.pcap",
    r"Data\Edge-IIoTset\Attack traffic\DDoS TCP SYN Flood Attacks.pcap",
    r"Data\Edge-IIoTset\Attack traffic\DDoS UDP Flood Attacks.pcap",
    r"Data\Edge-IIoTset\Attack traffic\MITM (ARP spoofing + DNS) Attack.pcap",
    r"Data\Edge-IIoTset\Attack traffic\OS Fingerprinting attack.pcap",
    r"Data\Edge-IIoTset\Attack traffic\Password attacks.pcap",
    r"Data\Edge-IIoTset\Attack traffic\Port Scanning attack.pcap",
    r"Data\Edge-IIoTset\Attack traffic\Ransomware attack.pcap",
    r"Data\Edge-IIoTset\Attack traffic\SQL injection attack.pcap",
    r"Data\Edge-IIoTset\Attack traffic\Uploading attack.pcap",
    r"Data\Edge-IIoTset\Attack traffic\Vulnerability scanner attack.pcap",
    r"Data\Edge-IIoTset\Attack traffic\XSS attacks.pcap",
    # USTC-TFC2016 Malware (10 malware families)
    r"Data\USTC-TFC2016\Malware\Cridex\Cridex.pcap",
    r"Data\USTC-TFC2016\Malware\Geodo\Geodo.pcap",
    r"Data\USTC-TFC2016\Malware\Htbot\Htbot.pcap",
    r"Data\USTC-TFC2016\Malware\Miuref\Miuref.pcap",
    r"Data\USTC-TFC2016\Malware\Neris\Neris.pcap",
    r"Data\USTC-TFC2016\Malware\Nsis-ay\Nsis-ay.pcap",
    r"Data\USTC-TFC2016\Malware\Shifu\Shifu.pcap",
    r"Data\USTC-TFC2016\Malware\Tinba\Tinba.pcap",
    r"Data\USTC-TFC2016\Malware\Virut\Virut.pcap",
    r"Data\USTC-TFC2016\Malware\Zeus\Zeus.pcap",
]

# image parameters
M, H, W = 784, 28, 28

# processing limits for training dataset
MAX_SAMPLES_PER_PCAP = 400       # images per pcap (sessions) to save - increased for 4K dataset
MAX_PACKETS_PER_PCAP = 50000     # packets to read per pcap (much higher for more sessions)
RANDOM_SEED = 0

def infer_label_and_type(path):
    """Infer coarse file-based label and attack type from filename."""
    name = path.lower()
    # Normal traffic patterns
    if any(x in name for x in ["flame_sensor", "distance", "heart_rate", "ir_receiver", "modbus", 
                                "phvalue", "soil_moisture", "sound_sensor", "temperature", "water_level",
                                "bittorrent", "facetime", "ftp", "gmail", "mysql", "outlook", 
                                "skype", "worldofwarcraft", "smb", "weibo", "benign", "normal"]):
        return 0, "Normal"
    # Attack patterns
    if "backdoor" in name:
        return 1, "Backdoor"
    if "http" in name and "ddos" in name:
        return 1, "DDoS_HTTP"
    if "icmp" in name and "ddos" in name:
        return 1, "DDoS_ICMP"
    if "tcp" in name and "syn" in name and "ddos" in name:
        return 1, "DDoS_TCP_SYN"
    if "udp" in name and "ddos" in name:
        return 1, "DDoS_UDP"
    if "ddos" in name:
        return 1, "DDoS"
    if "mitm" in name or "arp" in name:
        return 1, "MITM"
    if "fingerprint" in name:
        return 1, "OS_Fingerprinting"
    if "password" in name:
        return 1, "Password_Attack"
    if "port" in name and "scan" in name:
        return 1, "Port_Scan"
    if "ransomware" in name:
        return 1, "Ransomware"
    if "sql" in name and "injection" in name:
        return 1, "SQL_Injection"
    if "upload" in name:
        return 1, "Uploading"
    if "vulnerability" in name:
        return 1, "Vuln_Scanner"
    if "xss" in name:
        return 1, "XSS"
    # Malware families
    if "cridex" in name:
        return 1, "Cridex"
    if "geodo" in name:
        return 1, "Geodo"
    if "htbot" in name:
        return 1, "Htbot"
    if "miuref" in name:
        return 1, "Miuref"
    if "neris" in name:
        return 1, "Neris"
    if "nsis-ay" in name:
        return 1, "Nsis-ay"
    if "shifu" in name:
        return 1, "Shifu"
    if "tinba" in name:
        return 1, "Tinba"
    if "virut" in name:
        return 1, "Virut"
    if "zeus" in name:
        return 1, "Zeus"
    if any(x in name for x in ["malware", "attack", "attack traffic"]):
        return 1, "Attack_Unknown"
    return 0, "Normal_Unknown"

def segment_traffic_limited(pcap_path, max_packets=MAX_PACKETS_PER_PCAP):
    sessions = defaultdict(bytearray)
    try:
        reader = PcapReader(pcap_path)
    except Exception as e:
        print(f"[!] Cannot open {pcap_path}: {e}")
        return sessions

    count = 0
    try:
        for pkt in reader:
            count += 1
            if count > max_packets:
                break
            try:
                if IP in pkt and Raw in pkt:
                    ip = pkt[IP]
                    key = (ip.src, ip.dst, ip.proto)
                    payload = bytes(pkt[Raw].load)
                    if payload:
                        sessions[key] += payload
            except Exception:
                continue
    finally:
        try:
            reader.close()
        except Exception:
            pass
    print(f"   → Read {count} packets from {os.path.basename(pcap_path)} -> {len(sessions)} sessions")
    return sessions

def bytes_to_image(b: bytes):
   
    b = b[:M] if len(b) >= M else b + bytes(M - len(b))
    arr = np.frombuffer(b, dtype=np.uint8)
    return arr.reshape(H, W)

def classify_image_by_pixels(img_arr, method="mean", mean_threshold=60, bright_pixel_threshold=200, bright_ratio=0.02):
    
    if method == "mean":
        return 1 if float(img_arr.mean()) >= mean_threshold else 0
    if method == "bright_ratio":
        ratio = (img_arr >= bright_pixel_threshold).sum() / float(img_arr.size)
        return 1 if ratio >= bright_ratio else 0
    return 1 if float(img_arr.mean()) >= mean_threshold else 0

def select_minimal_fallback(fallback_list=FALLBACK_PCAP_FILES, n_normal=2, n_attack=2, seed=RANDOM_SEED):
   
    existing = [p for p in fallback_list if os.path.exists(p)]
    normals, attacks = [], []
    for p in existing:
        lbl, _ = infer_label_and_type(p)
        if lbl == 0:
            normals.append(p)
        else:
            attacks.append(p)
    random.seed(seed)
    sel = []
    if normals:
        sel += random.sample(normals, min(n_normal, len(normals)))
    if attacks:
        sel += random.sample(attacks, min(n_attack, len(attacks)))
    print(f"[+] Selected {len(sel)} files (normals={len(sel) - min(len(attacks), n_attack)}, attacks={len(sel) - (len(sel) - min(len(attacks), n_attack))})")
    for p in sel:
        lbl, atype = infer_label_and_type(p)
        print(f"   - {os.path.basename(p)} -> label={lbl} type={atype}")
    return sel

def preprocess_minimal(fallback_only=True,
                       fallback_list=FALLBACK_PCAP_FILES,
                       n_normal=2, n_attack=2,
                       max_sessions_per_file=MAX_SAMPLES_PER_PCAP,
                       max_packets_per_file=MAX_PACKETS_PER_PCAP,
                       pixel_method="mean",
                       seed=RANDOM_SEED,
                       out_dir=os.path.join("data", "processed")):
    """
    Create images (small set) from minimal set of pcaps.
    - fallback_only True: use fallback_list (explicit small set)
    - n_normal / n_attack control how many files of each class to process
    - max_sessions_per_file controls saved images per pcap (small)
    - max_packets_per_file limits packets read per pcap (small)
    """
    if fallback_only:
        pcap_files = select_minimal_fallback(fallback_list, n_normal=n_normal, n_attack=n_attack, seed=seed)
    else:
        # if not using fallback_only, fallback to the provided fallback list filtered by existence
        pcap_files = [p for p in fallback_list if os.path.exists(p)]

    if not pcap_files:
        print("[!] No fallback pcaps found. Exiting.")
        return

    os.makedirs(out_dir, exist_ok=True)
    images_dir = os.path.join(out_dir, "images")
    os.makedirs(images_dir, exist_ok=True)
    metadata_path = os.path.join(out_dir, "metadata.csv")

    sample_idx = 0
    random.seed(seed)
    with open(metadata_path, "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["id", "filename", "file_label", "attack_type", "pixel_label", "pixel_method", "source_pcap", "packets_read"])

        for pcap in pcap_files:
            if not os.path.exists(pcap):
                print(f"[!] Missing file {pcap}, skipping.")
                continue
            file_label, attack_type = infer_label_and_type(pcap)
            print(f"\nProcessing {os.path.basename(pcap)}  (label={file_label}, type={attack_type})")
            
            # Use higher limits for attack files to generate more attack samples
            current_max_sessions = max_sessions_per_file
            current_max_packets = max_packets_per_file
            if file_label == 1:  # Attack file
                current_max_sessions = int(max_sessions_per_file * 1.5)  # 50% more sessions for attacks
                current_max_packets = int(max_packets_per_file * 2)      # 2x more packets for attacks
            
            sessions = segment_traffic_limited(pcap, max_packets=current_max_packets)
            items = list(sessions.items())
            if not items:
                print("   No sessions found, skipping file.")
                continue
            # sample only a few sessions per file to keep output minimal
            if len(items) > current_max_sessions:
                items = random.sample(items, current_max_sessions)
            for key, payload in items:
                img_arr = bytes_to_image(payload)
                pixel_label = classify_image_by_pixels(img_arr, method=pixel_method)
                img = Image.fromarray(img_arr.astype(np.uint8), mode="L")
                filename = f"{sample_idx:06d}_fl{file_label}_{attack_type}_pix{pixel_label}.png"
                img_path = os.path.join(images_dir, filename)
                try:
                    img.save(img_path)
                except Exception as e:
                    print(f"   [!] Could not save image {img_path}: {e}")
                    continue
                # write metadata: packets_read approximate (we limited reading)
                writer.writerow([sample_idx, filename, file_label, attack_type, pixel_label, pixel_method, pcap, current_max_packets])
                sample_idx += 1
            print(f"   Saved {min(len(items), current_max_sessions)} images from {os.path.basename(pcap)}")

    print(f"\nDone. Saved {sample_idx} images to {images_dir}")
    print(f"Metadata: {metadata_path}")

def balance_dataset(source_dir=os.path.join("data", "processed"),
                   balanced_dir=os.path.join("data", "balanced"),
                   strategy="undersample",
                   target_total=None,
                   seed=RANDOM_SEED):
    """
    Balance the dataset to prevent overfitting.
    
    Args:
        source_dir: Directory containing original processed images and metadata
        balanced_dir: Directory to store balanced dataset
        strategy: 'undersample' (reduce majority class) or 'hybrid' (balance to middle point)
        target_total: Target total number of images (will balance as close as possible)
        seed: Random seed for reproducibility
    """
    metadata_path = os.path.join(source_dir, "metadata.csv")
    if not os.path.exists(metadata_path):
        print(f"[!] Metadata file not found at {metadata_path}")
        return
    
    # Read metadata
    with open(metadata_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    
    # Separate by class
    normal_samples = [r for r in rows if r["file_label"] == "0"]
    attack_samples = [r for r in rows if r["file_label"] == "1"]
    
    print(f"\n[*] Original dataset:")
    print(f"    Normal: {len(normal_samples)} images")
    print(f"    Attack: {len(attack_samples)} images")
    print(f"    Total: {len(rows)} images")
    print(f"    Imbalance ratio: {len(normal_samples)/len(attack_samples):.2f}:1")
    
    # Apply balancing strategy
    random.seed(seed)
    
    if target_total:
        # Aim for target_total with best possible balance
        minority_count = min(len(normal_samples), len(attack_samples))
        majority_count = max(len(normal_samples), len(attack_samples))
        
        # Use all available minority class samples
        minority_use = minority_count
        # Calculate majority use to hit target_total
        majority_use = min(majority_count, target_total - minority_use)
        
        # Ensure we don't exceed max imbalance ratio of 1.3:1
        max_imbalance_ratio = 1.3
        if majority_use > minority_use * max_imbalance_ratio:
            majority_use = int(minority_use * max_imbalance_ratio)
        
        if len(normal_samples) < len(attack_samples):
            normal_selected = normal_samples  # Use all normal (minority)
            attack_selected = random.sample(attack_samples, majority_use)
        else:
            attack_selected = attack_samples  # Use all attack (minority)
            normal_selected = random.sample(normal_samples, majority_use)
    
    elif strategy == "undersample":
        # Reduce majority class to match minority class
        target_count = min(len(normal_samples), len(attack_samples))
        normal_selected = random.sample(normal_samples, target_count) if len(normal_samples) > target_count else normal_samples
        attack_selected = random.sample(attack_samples, target_count) if len(attack_samples) > target_count else attack_samples
    elif strategy == "hybrid":
        # Balance to middle point (average of both classes)
        target_count = int((len(normal_samples) + len(attack_samples)) / 2)
        target_count = min(target_count, max(len(normal_samples), len(attack_samples)))
        normal_selected = random.sample(normal_samples, min(target_count, len(normal_samples)))
        attack_selected = random.sample(attack_samples, min(target_count, len(attack_samples)))
    else:
        print(f"[!] Unknown strategy: {strategy}. Use 'undersample' or 'hybrid'")
        return
    
    balanced_samples = normal_selected + attack_selected
    random.shuffle(balanced_samples)
    
    print(f"\n[*] Balanced dataset ({strategy}):")
    print(f"    Normal: {len(normal_selected)} images")
    print(f"    Attack: {len(attack_selected)} images")
    print(f"    Total: {len(balanced_samples)} images")
    print(f"    Balance ratio: {len(normal_selected)/len(attack_selected):.2f}:1")
    
    # Create balanced directory structure
    os.makedirs(balanced_dir, exist_ok=True)
    balanced_images_dir = os.path.join(balanced_dir, "images")
    os.makedirs(balanced_images_dir, exist_ok=True)
    
    # Copy selected images and create new metadata
    balanced_metadata_path = os.path.join(balanced_dir, "metadata.csv")
    source_images_dir = os.path.join(source_dir, "images")
    
    with open(balanced_metadata_path, "w", newline="", encoding="utf-8") as csvfile:
        fieldnames = ["id", "filename", "file_label", "attack_type", "pixel_label", "pixel_method", "source_pcap", "packets_read"]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        
        for idx, sample in enumerate(balanced_samples):
            # Copy image file
            old_filename = sample["filename"]
            new_filename = f"{idx:06d}_{old_filename.split('_', 1)[1]}"  # Reindex but keep rest of name
            
            source_path = os.path.join(source_images_dir, old_filename)
            dest_path = os.path.join(balanced_images_dir, new_filename)
            
            try:
                shutil.copy2(source_path, dest_path)
            except Exception as e:
                print(f"[!] Could not copy {old_filename}: {e}")
                continue
            
            # Write metadata with new ID and filename
            new_row = sample.copy()
            new_row["id"] = str(idx)
            new_row["filename"] = new_filename
            writer.writerow(new_row)
    
    print(f"\n[+] Balanced dataset created!")
    print(f"    Images: {balanced_images_dir}")
    print(f"    Metadata: {balanced_metadata_path}")
    
    # Print attack type distribution in balanced set
    attack_types = {}
    for sample in balanced_samples:
        if sample["file_label"] == "1":
            atype = sample["attack_type"]
            attack_types[atype] = attack_types.get(atype, 0) + 1
    
    if attack_types:
        print(f"\n[*] Attack type distribution in balanced dataset:")
        for atype, count in sorted(attack_types.items(), key=lambda x: x[1], reverse=True):
            print(f"    - {atype}: {count} images")

if __name__ == "__main__":
    # Full training dataset generation:
    # - Process all 48 PCAP files (18 normal + 6 additional benign + 24 attack)
    # - Read up to 50000 packets per file
    # - Save up to 400 sessions (images) per file
    # - Expected output: ~6000+ images before balancing, 4000 after balancing
    preprocess_minimal(
        fallback_only=False,  # Process all files in the list
        fallback_list=FALLBACK_PCAP_FILES,
        n_normal=25,  # Process all normal files (10 sensors + 14 benign)
        n_attack=25,  # Process all attack files (14 attacks + 10 malware)
        max_sessions_per_file=400,  # Much more sessions per file for 4K target
        max_packets_per_file=50000,  # Much more packets per file
        pixel_method="mean",
        seed=0
    )
    
    # Balance the dataset to prevent overfitting
    print("\n" + "="*60)
    print("BALANCING DATASET TO ~4000 IMAGES")
    print("="*60)
    balance_dataset(
        source_dir=os.path.join("data", "processed"),
        balanced_dir=os.path.join("data", "balanced"),
        strategy="undersample",
        target_total=4000,  # Target ~4000 images
        seed=0
    )
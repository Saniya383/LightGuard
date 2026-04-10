import os
import shutil
import csv
from pathlib import Path

def organize_balanced_dataset():
    
    
    source_dir = Path("data/balanced")
    output_dir = Path("data/training")
    
    images_dir = source_dir / "images"
    metadata_path = source_dir / "metadata.csv"
    
    if not metadata_path.exists():
        print(f"Metadata not found at {metadata_path}")
        return
    
   
    normal_dir = output_dir / "Normal"
    attack_dir = output_dir / "Attack"
    normal_dir.mkdir(parents=True, exist_ok=True)
    attack_dir.mkdir(parents=True, exist_ok=True)
    
    
    with open(metadata_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        
        normal_count = 0
        attack_count = 0
        
        for row in reader:
            filename = row['filename']
            label = row['file_label']
            
            source_path = images_dir / filename
            
            if not source_path.exists():
                print(f" Image not found: {source_path}")
                continue
            
            
            if label == "0":
                dest_path = normal_dir / filename
                shutil.copy2(source_path, dest_path)
                normal_count += 1
            elif label == "1":
                dest_path = attack_dir / filename
                shutil.copy2(source_path, dest_path)
                attack_count += 1
        
        print(f"\n Dataset organized successfully!")
        print(f"    Output directory: {output_dir}")
        print(f"    Normal images: {normal_count}")
        print(f"    Attack images: {attack_count}")
        print(f"    Total: {normal_count + attack_count}")
        print(f"\nDirectory structure:")
        print(f"  {output_dir}/")
        print(f"    ├── Normal/  ({normal_count} images)")
        print(f"    └── Attack/  ({attack_count} images)")

if __name__ == "__main__":
    organize_balanced_dataset()

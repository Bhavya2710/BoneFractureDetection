# setup_dataset.py — Download and organize the dataset
"""
Run this FIRST before training.
Downloads the Bone Fracture dataset from Kaggle and sets up folders.

Prerequisites:
1. Install kaggle CLI: pip install kaggle
2. Set up Kaggle API key:
   - Go to kaggle.com → Account → Create API Token
   - Download kaggle.json
   - Place in ~/.kaggle/kaggle.json (Linux/Mac) or C:\\Users\\<user>\\.kaggle\\kaggle.json (Windows)
"""

import os
import shutil
import random

def create_folder_structure():
    """Create the required folder structure."""
    folders = [
        'dataset/train/fractured',
        'dataset/train/normal',
        'dataset/val/fractured',
        'dataset/val/normal',
        'models',
        'static/uploads',
        'static/results'
    ]
    for folder in folders:
        os.makedirs(folder, exist_ok=True)
        print(f"✅ Created: {folder}")

def split_dataset(source_fractured, source_normal, val_split=0.2):
    """
    Split images into train/val sets.
    val_split=0.2 means 20% goes to validation.
    """
    def copy_files(files, src_dir, dst_dir):
        for f in files:
            shutil.copy2(os.path.join(src_dir, f), os.path.join(dst_dir, f))

    for class_name, src_dir in [('fractured', source_fractured), ('normal', source_normal)]:
        all_files = [f for f in os.listdir(src_dir)
                     if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        random.shuffle(all_files)

        split_idx = int(len(all_files) * (1 - val_split))
        train_files = all_files[:split_idx]
        val_files = all_files[split_idx:]

        copy_files(train_files, src_dir, f'dataset/train/{class_name}')
        copy_files(val_files, src_dir, f'dataset/val/{class_name}')

        print(f"📊 {class_name}: {len(train_files)} train, {len(val_files)} val")

if __name__ == "__main__":
    create_folder_structure()
    print("\n📥 Downloading dataset from Kaggle...")
    os.system("kaggle datasets download -d bmadushanirodrigo/fracture-multi-region-x-ray-data --unzip -p ./raw_data")
    print("\n📂 Organizing dataset...")
    # Adjust these paths based on the downloaded dataset structure
    split_dataset(
        source_fractured='./raw_data/Fracture',
        source_normal='./raw_data/No Fracture'
    )
    print("\n✅ Dataset ready! Run: python train.py")
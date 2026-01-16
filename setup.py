"""
Setup script to create directories and verify dataset
"""

import os
from pathlib import Path
from config import DATA_DIR, RESULTS_DIR

def create_directories():
    """Create necessary directories for results"""
    
    dirs = [
        RESULTS_DIR,
        f'{RESULTS_DIR}/metrics',
        f'{RESULTS_DIR}/explanations',
        f'{RESULTS_DIR}/figures',
        f'{RESULTS_DIR}/models'
    ]
    
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)
        print(f"✓ Created directory: {d}")

def verify_dataset():
    """Verify that dataset exists and has correct structure"""
    
    required_paths = [
        f'{DATA_DIR}/train/NORMAL',
        f'{DATA_DIR}/train/PNEUMONIA',
        f'{DATA_DIR}/test/NORMAL',
        f'{DATA_DIR}/test/PNEUMONIA',
        f'{DATA_DIR}/val/NORMAL',
        f'{DATA_DIR}/val/PNEUMONIA'
    ]
    
    all_exist = True
    for path in required_paths:
        if not Path(path).exists():
            print(f"✗ Missing: {path}")
            all_exist = False
        else:
            n_files = len(list(Path(path).glob('*.jpeg'))) + len(list(Path(path).glob('*.jpg')))
            print(f"✓ Found: {path} ({n_files} images)")
    
    if not all_exist:
        print("\n" + "!"*60)
        print("ERROR: Dataset not found or incomplete!")
        print("Please download the dataset:")
        print("1. Visit: https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia")
        print("2. Download and extract to './chest_xray/' folder")
        print("!"*60)
        return False
    
    print("\n✓ Dataset verification successful!")
    return True

if __name__ == "__main__":
    print("="*60)
    print("XAI Evaluation Setup")
    print("="*60)
    
    print("\nCreating directories...")
    create_directories()
    
    print("\nVerifying dataset...")
    dataset_ok = verify_dataset()
    
    if dataset_ok:
        print("\n✓ Setup complete! You can now run the experiments.")
        print("\nNext step: python run_all.py")
    else:
        print("\n✗ Setup incomplete. Please download the dataset first.")
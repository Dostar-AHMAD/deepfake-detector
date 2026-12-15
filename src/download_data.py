"""
Download the Kaggle "140k Real and Fake Faces" dataset and arrange it as
data/processed/{train,val,test}/{real,fake}.

Public dataset: no Kaggle login needed.

Usage:
    python src/download_data.py
    python src/download_data.py --zip path/to/archive.zip   # zip downloaded in the browser
"""

import argparse
import os
import shutil
import zipfile
from pathlib import Path

import sys
sys.path.append(str(Path(__file__).parent.parent))
from src.config import RAW_DATA_DIR, PROCESSED_DATA_DIR

DATASET_HANDLE = "xhlulu/140k-real-and-fake-faces"
# Kaggle names the validation split "valid"; the project uses "val".
SPLIT_NAMES = {"train": "train", "valid": "val", "test": "test"}
CLASS_NAMES = ("real", "fake")
EXPECTED_PER_CLASS = {"train": 50_000, "val": 10_000, "test": 10_000}


def splits_in_place():
    return all((PROCESSED_DATA_DIR / split / cls).is_dir()
               for split in SPLIT_NAMES.values() for cls in CLASS_NAMES)


def download_and_arrange(zip_path=None):
    if zip_path:
        dataset_dir = RAW_DATA_DIR / "140k-real-and-fake-faces"
        print(f"Unzipping {zip_path} (a few minutes)...")
        with zipfile.ZipFile(zip_path) as archive:
            archive.extractall(dataset_dir)
    else:
        # Keep the download inside data/raw instead of the default cache in the user folder.
        os.environ["KAGGLEHUB_CACHE"] = str(RAW_DATA_DIR)
        import kagglehub
        print(f"Downloading {DATASET_HANDLE} (about 4 GB)...")
        dataset_dir = Path(kagglehub.dataset_download(DATASET_HANDLE))

    source_root = dataset_dir / "real_vs_fake" / "real-vs-fake"

    for kaggle_split, project_split in SPLIT_NAMES.items():
        for cls in CLASS_NAMES:
            target = PROCESSED_DATA_DIR / project_split / cls
            if target.is_dir():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(source_root / kaggle_split / cls), str(target))
        print(f"  {kaggle_split} -> data/processed/{project_split}")


def check_counts():
    all_complete = True
    for split, expected in EXPECTED_PER_CLASS.items():
        for cls in CLASS_NAMES:
            count = sum(1 for _ in (PROCESSED_DATA_DIR / split / cls).glob("*.jpg"))
            status = "OK" if count == expected else f"expected {expected:,}"
            all_complete = all_complete and count == expected
            print(f"  {split:<5} {cls:<4} {count:>7,}  {status}")
    return all_complete


def main():
    parser = argparse.ArgumentParser(description='Download and arrange the 140k faces dataset')
    parser.add_argument('--zip', type=Path, default=None,
                        help='Kaggle zip downloaded in the browser (skips the download)')
    args = parser.parse_args()

    if not splits_in_place():
        download_and_arrange(args.zip)
    print("Image counts:")
    if not check_counts():
        sys.exit("Dataset incomplete: delete data/processed and data/raw, then run again.")
    print("Dataset ready.")


if __name__ == "__main__":
    main()

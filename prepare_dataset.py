"""
prepare_dataset.py
Dataset curation utility for the Forest Fire Detection project.

Takes a folder of raw labeled images (two subfolders: fire/ and no_fire/)
and splits them into train/val/test with an 70/15/15 split, copying files
into the expected directory structure:

    data/
      train/fire/  train/no_fire/
      val/fire/    val/no_fire/
      test/fire/   test/no_fire/

Usage:
    python prepare_dataset.py --input raw_dataset/ --output data/ --train 0.7 --val 0.15
"""

import os
import argparse
import random
import shutil

VALID_EXT = (".jpg", ".jpeg", ".png")


def split_and_copy(input_dir, output_dir, class_name, train_ratio, val_ratio, seed=42):
    src_dir = os.path.join(input_dir, class_name)
    if not os.path.isdir(src_dir):
        print(f"Warning: {src_dir} not found, skipping.")
        return

    files = [f for f in os.listdir(src_dir) if f.lower().endswith(VALID_EXT)]
    random.Random(seed).shuffle(files)

    n = len(files)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    splits = {
        "train": files[:n_train],
        "val": files[n_train:n_train + n_val],
        "test": files[n_train + n_val:],
    }

    for split_name, split_files in splits.items():
        dest_dir = os.path.join(output_dir, split_name, class_name)
        os.makedirs(dest_dir, exist_ok=True)
        for fname in split_files:
            shutil.copy2(os.path.join(src_dir, fname), os.path.join(dest_dir, fname))

    print(f"[{class_name}] total={n} -> train={len(splits['train'])}, "
          f"val={len(splits['val'])}, test={len(splits['test'])}")


def main():
    parser = argparse.ArgumentParser(description="Split raw fire/no_fire images into train/val/test")
    parser.add_argument("--input", required=True, help="Raw dataset folder with 'fire' and 'no_fire' subfolders")
    parser.add_argument("--output", default="data", help="Output data directory")
    parser.add_argument("--train", type=float, default=0.7, help="Train split ratio")
    parser.add_argument("--val", type=float, default=0.15, help="Validation split ratio (test gets the remainder)")
    args = parser.parse_args()

    for class_name in ["fire", "no_fire"]:
        split_and_copy(args.input, args.output, class_name, args.train, args.val)

    print("\nDataset preparation complete.")


if __name__ == "__main__":
    main()

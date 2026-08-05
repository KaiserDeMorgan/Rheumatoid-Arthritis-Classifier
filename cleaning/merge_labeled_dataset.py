#!/usr/bin/env python3
"""
merge_labeled_dataset.py

Folds a flat folder-per-class labeled dataset (0-4 subfolders, no existing
train/val/test split) into an existing pre-split dataset produced by
preprocess_knee_xrays.py (e.g. cleaned_knee_xrays_split from the archive(1)
Kaggle dataset).

If your source has more than one independent grading of the SAME underlying
images (e.g. the Mendeley Gornale & Patravali dataset's MedicalExpert-I vs
MedicalExpert-II), only pass ONE of them - passing both would duplicate
images under near-identical labels and risk the same physical image landing
in both train and test.

Each source image runs through the same cleaning pipeline as
preprocess_knee_xrays.py (reused directly, not reimplemented), then gets
randomly assigned to train/val/test/auto_test. The split proportions are
computed PER CLASS from what's already in --split-dir, so the new images
join in the same ratios the existing dataset already uses instead of
piling into one bucket or using a hardcoded/stale ratio.

USAGE:
    python merge_labeled_dataset.py \
        --input "C:/Users/kaise/Downloads/knee_xrays/Knee X-ray Images/MedicalExpert-I" \
        --split-dir "C:/Users/kaise/Downloads/cleaned_knee_xrays_split" \
        --source-tag mendeley
"""

import argparse
import csv
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

from preprocess_knee_xrays import VALID_EXTENSIONS, TARGET_SIZE, load_grayscale, process_one_image

try:
    import cv2
except ImportError:
    print("Missing dependency. Install it with:")
    print("    pip install opencv-python")
    sys.exit(1)

LABEL_PATTERN = re.compile(r"^([0-4])")
SPLITS = ["train", "val", "test", "auto_test"]


def collect_labeled_images(input_dir: Path):
    """Groups image paths by class label (0-4), from a folder-per-class layout."""
    by_label = defaultdict(list)
    for path in input_dir.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in VALID_EXTENSIONS:
            continue
        match = LABEL_PATTERN.match(path.parent.name)
        if not match:
            continue
        by_label[int(match.group(1))].append(path)
    return by_label


def existing_split_ratios(split_dir: Path, label: int):
    """
    Counts how many images of this class already exist in each split and
    returns the proportion each split should get, so new images join
    the dataset in the same ratios the existing split already uses.
    """
    counts = {split: len(list((split_dir / split / str(label)).glob("*"))) for split in SPLITS}
    total = sum(counts.values())
    if total == 0:
        # no existing images of this class to infer a ratio from - split evenly
        return {split: 1.0 / len(SPLITS) for split in SPLITS}
    return {split: count / total for split, count in counts.items()}


def assign_splits(paths, ratios, seed):
    """Shuffles paths and slices them into splits according to ratios (which sum to ~1)."""
    shuffled = paths[:]
    random.Random(seed).shuffle(shuffled)

    n = len(shuffled)
    split_names = list(ratios.keys())
    assignment = {}
    start = 0
    for i, split in enumerate(split_names):
        if i == len(split_names) - 1:
            end = n  # last split takes the remainder, avoids rounding drift
        else:
            end = min(start + round(ratios[split] * n), n)
        assignment[split] = shuffled[start:end]
        start = end
    return assignment


def main():
    parser = argparse.ArgumentParser(description="Fold a flat folder-per-class labeled dataset into an existing pre-split dataset.")
    parser.add_argument("--input", required=True, help="Path to a folder containing 0-4 (or 0Normal..4Severe-style) label subfolders")
    parser.add_argument("--split-dir", required=True, help="Existing pre-split dataset root (contains train/val/test/auto_test)")
    parser.add_argument("--source-tag", required=True, help="Short tag prefixed onto output filenames to identify where they came from, e.g. 'mendeley' or 'osail'")
    parser.add_argument("--size", type=int, default=TARGET_SIZE)
    parser.add_argument("--no-crop", action="store_true", help="Skip the ROI-cropping heuristic and just resize the full image")
    parser.add_argument("--seed", type=int, default=50)
    parser.add_argument("--dry-run", action="store_true", help="Process and log without writing output images or the manifest")
    args = parser.parse_args()

    input_dir = Path(args.input)
    split_dir = Path(args.split_dir)

    if not input_dir.exists():
        print(f"Input folder does not exist: {input_dir}")
        sys.exit(1)
    if not split_dir.exists():
        print(f"Split dataset folder does not exist: {split_dir}")
        sys.exit(1)

    by_label = collect_labeled_images(input_dir)
    if not by_label:
        print("No labeled images found under --input. Check the path points at "
              "a folder containing 0-4 label subfolders.")
        sys.exit(1)

    manifest_path = split_dir / "manifest.csv"
    manifest_file = None if args.dry_run else open(manifest_path, "a", newline="")
    manifest_writer = csv.writer(manifest_file) if manifest_file else None

    total_written = 0
    failed = 0

    for label, paths in sorted(by_label.items()):
        ratios = existing_split_ratios(split_dir, label)
        assignment = assign_splits(paths, ratios, seed=args.seed)

        print(f"Grade {label}: {len(paths)} {args.source_tag} images -> " +
              ", ".join(f"{split}={len(assignment[split])}" for split in SPLITS))

        for split, split_paths in assignment.items():
            class_dir = split_dir / split / str(label)
            if not args.dry_run:
                class_dir.mkdir(parents=True, exist_ok=True)

            for path in split_paths:
                orig_img = load_grayscale(path)
                if orig_img is None:
                    failed += 1
                    continue
                orig_h, orig_w = orig_img.shape

                results, was_split = process_one_image(path, args.size, do_crop=not args.no_crop, split_mode="off")
                if results is None:
                    failed += 1
                    continue

                for tag, processed in results:
                    suffix = f"_{tag}" if tag else ""
                    out_name = f"{args.source_tag}_{path.stem}{suffix}.png"
                    out_path = class_dir / out_name

                    if not args.dry_run:
                        cv2.imwrite(str(out_path), processed)
                        manifest_writer.writerow([str(out_path), label, split, orig_h, orig_w, was_split])

                    total_written += 1

    if manifest_file:
        manifest_file.close()

    print(f"\nWrote {total_written} {args.source_tag} images into {split_dir} (failed: {failed})")
    if args.dry_run:
        print("This was a DRY RUN - no output images or manifest rows were written.")
    else:
        print(f"Manifest appended: {manifest_path}")


if __name__ == "__main__":
    main()

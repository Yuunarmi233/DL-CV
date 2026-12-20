#!/usr/bin/env python3
"""Lightweight, non-destructive inventory of the TCIA Bone Marrow Cytomorphology JPG tree.

The script never moves, renames, deletes, or modifies image files.
It is safe to count files while a download is in progress; counts are provisional.
Only run --check-samples after the download finishes, since partially written files
can temporarily fail to decode.
"""

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
import random
import shutil
import sys

EXPECTED_CLASSES = (
    "ABE", "ART", "BAS", "BLA", "EBO", "EOS", "FGC", "HAC", "KSC", "LYI",
    "LYT", "MMZ", "MON", "MYB", "NGB", "NGS", "NIF", "OTH", "PEB", "PLM", "PMO",
)
FOCUS_CLASSES = ("BLA", "PMO", "MYB", "MMZ")
IMAGE_SUFFIXES = {".jpg", ".jpeg"}


def main():
    parser = argparse.ArgumentParser(description="Read-only inventory of bone marrow cell JPEG files")
    parser.add_argument("--root", type=Path, required=True, help="Path to BM_cytomorphology_data")
    parser.add_argument("--output", type=Path, default=Path("outputs/reports"), help="Directory for small summary files")
    parser.add_argument("--check-samples", type=int, default=0, metavar="N", help="Open N random images per class with Pillow (run after download completes)")
    args = parser.parse_args()

    root = args.root.expanduser().resolve()
    if not root.is_dir():
        parser.error(f"Dataset folder not found: {root}")
    if args.check_samples < 0:
        parser.error("--check-samples must be zero or positive")
    if args.check_samples:
        try:
            from PIL import Image
        except ImportError:
            parser.error("Pillow is required for --check-samples")

    dirs = sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith("."))
    actual = {d.name for d in dirs}
    print(f"Root: {root}")
    print("NOTE: Counts are PROVISIONAL until dataset download/extraction is complete.\n")
    print(f"Found class directories: {len(dirs)}")
    print(f"Missing expected classes: {', '.join(sorted(set(EXPECTED_CLASSES) - actual)) or '(none)'}")
    print(f"Unexpected class directories: {', '.join(sorted(actual - set(EXPECTED_CLASSES))) or '(none)'}\n")

    rng = random.Random(42)
    rows = []
    errors = []
    total = 0
    for d in dirs:
        # Directory names like '0001-1000' are storage buckets, not labels.
        files = sorted(p for p in d.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
        n = len(files)
        total += n
        rows.append({"class": d.name, "jpeg_count": n, "focus_class": d.name in FOCUS_CLASSES})
        tag = "  [FOCUS]" if d.name in FOCUS_CLASSES else ""
        print(f"{d.name:<6} {n:>8,}{tag}")
        if args.check_samples and files:
            for path in rng.sample(files, min(args.check_samples, n)):
                try:
                    with Image.open(path) as im:
                        im.verify()
                except Exception as exc:
                    errors.append({"path": str(path), "error": f"{type(exc).__name__}: {exc}"})
    print(f"\nJPEG total (current): {total:,}")
    focus_count = sum(row["jpeg_count"] for row in rows if row["focus_class"])
    print(f"Focus 4 classes (current): {focus_count:,}")
    print(f"Sample image verification failures: {len(errors)}")

    args.output.mkdir(parents=True, exist_ok=True)
    csv_path = args.output / "dataset_class_counts.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["class", "jpeg_count", "focus_class"])
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "root": str(root),
        "download_status": "UNCONFIRMED; counts may be incomplete",
        "expected_classes": list(EXPECTED_CLASSES),
        "detected_classes": sorted(actual),
        "total_jpeg_files": total,
        "focus_classes": list(FOCUS_CLASSES),
        "focus_jpeg_files": focus_count,
        "sample_check_count_per_class": args.check_samples,
        "sample_check_errors": errors,
        "free_disk_gib": round(shutil.disk_usage(root).free / (1024**3), 2),
    }
    json_path = args.output / "dataset_inventory.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"Wrote: {csv_path}\nWrote: {json_path}")
    if errors:
        print("Warning: sample decoding failures. Check whether download is fully complete.", file=sys.stderr)


if __name__ == "__main__":
    main()

"""Stage 02-04: Build a four-class image manifest only.

Reads image paths and a manually maintained exclusion CSV. Does not decode,
hash, copy, delete, or split image files.
"""

from pathlib import Path
import csv

# Project root is one directory above scripts/.
project_root = Path(__file__).resolve().parent.parent
image_root = project_root / "data" / "bone_marrow_cell_dataset"
exclusions_path = project_root / "data" / "exclusions.csv"
manifest_path = project_root / "data" / "manifests" / "focus4_manifest.csv"

# The mapping is fixed by our study protocol, not inferred alphabetically.
class_to_label = {
    "BLA": 0,
    "PMO": 1,
    "MYB": 2,
    "MMZ": 3,
}

# Read exclusion decisions already made in the image-integrity stage.
if not exclusions_path.is_file():
    raise FileNotFoundError(
        f"Missing {exclusions_path}. Create it before building the manifest."
    )

exclusions = {}
with exclusions_path.open("r", encoding="utf-8-sig", newline="") as f:
    reader = csv.DictReader(f)
    if not {"relative_path", "reason"}.issubset(reader.fieldnames or []):
        raise ValueError("exclusions.csv must have relative_path and reason columns")

    for entry in reader:
        relative_path = entry["relative_path"].strip()
        reason = entry["reason"].strip()
        if not relative_path or not reason:
            raise ValueError("Exclusion entries require both path and reason")
        if relative_path in exclusions:
            raise ValueError(f"Duplicate exclusion entry: {relative_path}")
        exclusions[relative_path] = reason

# Collect file records. No image is opened or decoded here.
records = []
found_paths = set()
for class_name, label in class_to_label.items():
    class_dir = image_root / class_name
    if not class_dir.is_dir():
        raise FileNotFoundError(f"Missing class directory: {class_dir}")

    image_paths = sorted(
        p for p in class_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg"}
    )

    print(f"{class_name}: {len(image_paths)} JPG files")
    for image_path in image_paths:
        relative_path = image_path.relative_to(image_root).as_posix()
        found_paths.add(relative_path)
        reason = exclusions.get(relative_path, "")
        records.append({
            "relative_path": relative_path,
            "class_name": class_name,
            "label": label,
            "status": "exclude" if reason else "include",
            "exclude_reason": reason,
        })

# Prevent exclusion-list typos from silently being ignored.
missing_excluded_paths = set(exclusions) - found_paths
if missing_excluded_paths:
    raise ValueError(
        "Excluded file paths not found in the four-class dataset:\n"
        + "\n".join(sorted(missing_excluded_paths))
    )

# The only output of this script: one manifest CSV.
manifest_path.parent.mkdir(parents=True, exist_ok=True)
fieldnames = ["relative_path", "class_name", "label", "status", "exclude_reason"]
with manifest_path.open("w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(records)

included = sum(r["status"] == "include" for r in records)
excluded = len(records) - included
print("\n========== MANIFEST RESULT ==========")
print(f"Total records: {len(records)}")
print(f"Included: {included}")
print(f"Excluded: {excluded}")
print(f"Saved: {manifest_path}")

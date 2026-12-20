from collections import defaultdict
from pathlib import Path
import csv
import hashlib


# The script lives in bone_marrow_tl/scripts/
project_root = Path(__file__).resolve().parent.parent
data_root = project_root / "data" / "bone_marrow_cell_dataset"
report_path = project_root / "outputs" / "reports" / "focus4_exact_duplicates.csv"

classes = ["BLA", "PMO", "MYB", "MMZ"]


def file_sha256(path):
    """Calculate a file's SHA-256 digest, reading it in small chunks."""
    hasher = hashlib.sha256()
    with path.open("rb") as file:
        while True:
            chunk = file.read(1024 * 1024)  # 1 MiB per read
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


# A digest maps to every file path with that digest.
hash_to_paths = defaultdict(list)
file_count = 0

for class_name in classes:
    class_dir = data_root / class_name
    if not class_dir.is_dir():
        raise FileNotFoundError(f"Class folder not found: {class_dir}")

    image_paths = sorted(
        path for path in class_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg"}
    )
    print(f"{class_name}: {len(image_paths)} JPEG files")

    for image_path in image_paths:
        digest = file_sha256(image_path)
        hash_to_paths[digest].append(image_path)
        file_count += 1

# Only groups with 2 or more file paths are exact duplicates.
duplicate_groups = [
    (digest, paths) for digest, paths in hash_to_paths.items()
    if len(paths) > 1
]

# Keep results in deterministic order.
duplicate_groups.sort(key=lambda item: str(item[1][0]))
report_path.parent.mkdir(parents=True, exist_ok=True)

with report_path.open("w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(["group_id", "sha256", "group_size", "class", "relative_path"])

    for group_id, (digest, paths) in enumerate(duplicate_groups, start=1):
        for path in paths:
            writer.writerow([
                group_id,
                digest,
                len(paths),
                path.relative_to(data_root).parts[0],
                path.relative_to(data_root).as_posix(),
            ])

extra_copies = sum(len(paths) - 1 for _, paths in duplicate_groups)
cross_class_groups = sum(
    len({path.relative_to(data_root).parts[0] for path in paths}) > 1
    for _, paths in duplicate_groups
)

print("\n========== EXACT DUPLICATE CHECK ==========")
print(f"JPEG files checked: {file_count}")
print(f"Duplicate groups: {len(duplicate_groups)}")
print(f"Extra duplicate copies: {extra_copies}")
print(f"Groups spanning multiple classes: {cross_class_groups}")
print(f"Report: {report_path}")
print("This only detects byte-for-byte duplicates, not visually similar images.")

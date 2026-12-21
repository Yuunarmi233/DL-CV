"""02-05: Split included focus-4 samples into train / val / test.

Only reads the existing manifest and writes the split CSV.
It does not open, move, or modify image files.
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


# The script is swtored in: bone_marrow_tl/scripts/
project_root = Path(__file__).resolve().parent.parent

manifest_path = project_root / "data" / "manifests" / "focus4_manifest.csv"
output_path = project_root / "data" / "splits" / "focus4_split_seed42.csv"

random_seed = 42


# 1. Read the existing manifest.
manifest = pd.read_csv(manifest_path)

# 2. Select only samples approved for analysis.
valid_samples = manifest.loc[
    manifest["status"] == "include",
    ["relative_path", "class_name", "label"],
].copy()

if valid_samples.empty:
    raise ValueError("The manifest contains no included samples.")
if valid_samples["relative_path"].duplicated().any():
    raise ValueError("Duplicate relative_path values in included samples.")

# 3. Hold out 20% for the test set (stratified by class).
trainval, test = train_test_split(
    valid_samples,
    test_size=0.20,
    random_state=random_seed,
    stratify=valid_samples["label"],
)

# 4. Split 20% of the remaining 80% into validation.
train, val = train_test_split(
    trainval,
    test_size=0.20,
    random_state=random_seed,
    stratify=trainval["label"],
)

# 5. Record membership without moving or copying images.
train = train.assign(split="train")
val = val.assign(split="val")
test = test.assign(split="test")

result = pd.concat([train, val, test], ignore_index=True)
result = result.sort_values("relative_path").reset_index(drop=True)

# The same image must appear in exactly one split.
assert len(result) == len(valid_samples)
assert not result["relative_path"].duplicated().any()

# 6. Save the fixed split. Do not silently overwrite it.
if output_path.exists():
    raise FileExistsError(
        f"Split file already exists: {output_path}\n"
        "Keep it for reproducibility; rename or remove it deliberately if regenerating."
    )
output_path.parent.mkdir(parents=True, exist_ok=True)
result.to_csv(output_path, index=False)

print("=== STRATIFIED DATA SPLIT ===")
print(f"Included samples: {len(valid_samples)}")
print(f"Train: {len(train)}")
print(f"Val:   {len(val)}")
print(f"Test:  {len(test)}")
print("\nCounts by class and split:")
print(pd.crosstab(result["class_name"], result["split"]))
print(f"\nSaved: {output_path}")

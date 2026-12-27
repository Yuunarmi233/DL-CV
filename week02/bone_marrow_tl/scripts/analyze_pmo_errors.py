from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  
import matplotlib.pyplot as plt
import numpy as np


CLASSES = ("BLA", "PMO", "MYB", "MMZ")
CLASS_ID = {name: idx for idx, name in enumerate(CLASSES)}


def get_arguments() -> argparse.Namespace:

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e0-confusion", type=Path, required=True)
    parser.add_argument("--e1-confusion", type=Path, required=True)
    parser.add_argument("--paired", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def read_confusion(path: Path) -> np.ndarray:

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        expected = ["true_class", *CLASSES]
        if reader.fieldnames != expected:
            raise ValueError(f"{path}: columns should be {expected}; got {reader.fieldnames}")
        rows = list(reader)
    if [row["true_class"] for row in rows] != list(CLASSES):
        raise ValueError(f"{path}: confusion matrix row classes/order mismatch")
    matrix = np.asarray([[int(row[name]) for name in CLASSES] for row in rows], dtype=int)
    if matrix.shape != (4, 4) or np.any(matrix < 0):
        raise ValueError(f"{path}: bad matrix shape or negative count")
    return matrix


def read_paired(path: Path) -> list[dict]:
    
    rows = []
    visited = set()
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        needed = {"relative_path", "true_class", "true_label"}
        for run in ("E0", "E1"):
            needed.update({f"{run}_pred_class", f"{run}_pred_label", f"{run}_correct"})
            needed.update({f"{run}_prob_{c}" for c in CLASSES})
        if not needed.issubset(set(reader.fieldnames or [])):
            raise ValueError(f"{path}: missing columns {needed - set(reader.fieldnames or [])}")
        for idx, row in enumerate(reader, start=2):
            image_id = row["relative_path"]
            if not image_id or image_id in visited:
                raise ValueError(f"{path}:{idx}: empty or duplicated relative_path")
            visited.add(image_id)
            true = row["true_class"]
            if true not in CLASS_ID or int(row["true_label"]) != CLASS_ID[true]:
                raise ValueError(f"{path}:{idx}: invalid true class/label")
            for run in ("E0", "E1"):
                pred = row[f"{run}_pred_class"]
                if pred not in CLASS_ID or int(row[f"{run}_pred_label"]) != CLASS_ID[pred]:
                    raise ValueError(f"{path}:{idx}: invalid {run} prediction")
                correct = int(row[f"{run}_correct"])
                if correct not in (0, 1) or bool(correct) != (pred == true):
                    raise ValueError(f"{path}:{idx}: inconsistent {run}_correct")
                probs = np.array([float(row[f"{run}_prob_{c}"]) for c in CLASSES])
                if not np.all(np.isfinite(probs)) or np.any(probs < 0) or np.any(probs > 1):
                    raise ValueError(f"{path}:{idx}: invalid {run} probabilities")
                if not np.isclose(float(probs.sum()), 1.0, atol=2e-5):
                    raise ValueError(f"{path}:{idx}: {run} probabilities do not sum to 1")
                if int(np.argmax(probs)) != CLASS_ID[pred]:
                    raise ValueError(f"{path}:{idx}: {run} argmax differs from label")
            rows.append(row)
    if not rows:
        raise ValueError(f"{path}: no prediction rows")
    return rows


def reconstruct_confusions(rows: list[dict]) -> dict[str, np.ndarray]:
    result = {run: np.zeros((4, 4), dtype=int) for run in ("E0", "E1")}
    for row in rows:
        true_index = CLASS_ID[row["true_class"]]
        for run in result:
            result[run][true_index, CLASS_ID[row[f"{run}_pred_class"]]] += 1
    return result


def summarize_pairs(rows: list[dict]) -> list[dict]:
    output = []
    for label in (*CLASSES, "ALL"):
        group = rows if label == "ALL" else [r for r in rows if r["true_class"] == label]
        counters = Counter((int(r["E0_correct"]), int(r["E1_correct"])) for r in group)
        entry = {
            "true_class": label,
            "support": len(group),
            "both_correct": counters[(1, 1)],
            "e1_corrected_e0_error": counters[(0, 1)],
            "e1_new_error": counters[(1, 0)],
            "both_wrong": counters[(0, 0)],
            "net_more_correct_e1": counters[(0, 1)] - counters[(1, 0)],
        }
        assert sum(entry[k] for k in ("both_correct", "e1_corrected_e0_error", "e1_new_error", "both_wrong")) == len(group)
        output.append(entry)
    return output


def pm_flow(e0: np.ndarray, e1: np.ndarray) -> list[dict]:
    p = CLASS_ID["PMO"]
    output = []
    for other in CLASSES:
        if other == "PMO":
            continue
        i = CLASS_ID[other]
        output.extend([
            {"direction": "true_PMO_predicted_other", "other_class": other,
             "E0": int(e0[p, i]), "E1": int(e1[p, i]), "E1_minus_E0": int(e1[p, i] - e0[p, i])},
            {"direction": "true_other_predicted_PMO", "other_class": other,
             "E0": int(e0[i, p]), "E1": int(e1[i, p]), "E1_minus_E0": int(e1[i, p] - e0[i, p])},
        ])
    return output


def pm_true_transition(rows: list[dict]) -> np.ndarray:
    matrix = np.zeros((4, 4), dtype=int)
    for row in rows:
        if row["true_class"] == "PMO":
            matrix[CLASS_ID[row["E0_pred_class"]], CLASS_ID[row["E1_pred_class"]]] += 1
    return matrix


def label_for_review(row: dict) -> str | None:
    a, b, truth = row["E0_pred_class"], row["E1_pred_class"], row["true_class"]
    if truth == "PMO":
        if a != "PMO" and b == "PMO":
            return "PMO_FN_corrected"
        if a == "PMO" and b != "PMO":
            return "PMO_new_FN"
        if a != "PMO" and b != "PMO" and a != b:
            return "PMO_wrong_type_changed"
    else:
        if a == "PMO" and b != "PMO":
            return "nonPMO_FP_removed"
        if a != "PMO" and b == "PMO":
            return "nonPMO_new_FP"
    return None


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def plot_confusions(e0: np.ndarray, e1: np.ndarray, dest: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), constrained_layout=True)
    for ax, matrix, name in zip(axes, (e0, e1), ("E0: Scratch", "E1: ImageNet")):
        rates = matrix / matrix.sum(axis=1, keepdims=True)
        im = ax.imshow(rates, vmin=0, vmax=1, cmap="Blues")
        for i in range(4):
            for j in range(4):
                c = "white" if rates[i, j] >= 0.55 else "black"
                ax.text(j, i, f"{matrix[i,j]}\n({rates[i,j]:.1%})", ha="center", va="center", color=c, fontsize=9)
        ax.set_xticks(range(4), CLASSES)
        ax.set_yticks(range(4), CLASSES)
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("True class")
        ax.set_title(name)
    fig.colorbar(im, ax=axes, shrink=0.8, label="Row-normalized proportion")
    fig.savefig(dest, dpi=200)
    plt.close(fig)


def plot_pmo_flows(flows: list[dict], dest: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), constrained_layout=True)
    names = ("BLA", "MYB", "MMZ")
    specs = (
        ("true_PMO_predicted_other", "True PMO misclassified as...", axes[0]),
        ("true_other_predicted_PMO", "Other classes misclassified as PMO", axes[1]),
    )
    x = np.arange(len(names))
    for direction, title, ax in specs:
        lookup = {row["other_class"]: row for row in flows if row["direction"] == direction}
        left = [lookup[c]["E0"] for c in names]
        right = [lookup[c]["E1"] for c in names]
        first = ax.bar(x - 0.18, left, width=0.36, label="E0")
        second = ax.bar(x + 0.18, right, width=0.36, label="E1")
        ax.bar_label(first, padding=2, fontsize=9)
        ax.bar_label(second, padding=2, fontsize=9)
        ax.set_xticks(x, names)
        ax.set_title(title)
        ax.set_ylabel("Number of test images")
        ax.set_ylim(0, max(left + right) * 1.24)
        ax.legend()
    fig.savefig(dest, dpi=200)
    plt.close(fig)


def plot_paired_changes(summary: list[dict], dest: Path) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 4.8), constrained_layout=True)
    names = [row["true_class"] for row in summary]
    x = np.arange(len(names))
    a = [row["e1_corrected_e0_error"] for row in summary]
    b = [row["e1_new_error"] for row in summary]
    bars0 = ax.bar(x - 0.18, a, 0.36, label="E1 corrected E0 error")
    bars1 = ax.bar(x + 0.18, b, 0.36, label="E1 introduced error")
    ax.bar_label(bars0, padding=2, fontsize=9)
    ax.bar_label(bars1, padding=2, fontsize=9)
    ax.set_xticks(x, names)
    ax.set_ylim(0, max(a + b) * 1.22)
    ax.set_ylabel("Number of paired test images")
    ax.set_title("Paired correctness changes (same images)")
    ax.legend()
    fig.savefig(dest, dpi=200)
    plt.close(fig)


def main() -> None:
    args = get_arguments()
    args.output_dir.mkdir(parents=True, exist_ok=True)


    e0 = read_confusion(args.e0_confusion)
    e1 = read_confusion(args.e1_confusion)
    paired = read_paired(args.paired)

    # 2. 从逐样本预测重建两个混淆矩阵，防止 CSV 混用或标签错位。
    reconstructed = reconstruct_confusions(paired)
    if not np.array_equal(e0, reconstructed["E0"]) or not np.array_equal(e1, reconstructed["E1"]):
        raise ValueError("Mismatch: confusion CSVs do not agree with paired_predictions.csv")
    if e0.sum() != len(paired) or e1.sum() != len(paired):
        raise ValueError("Number of predictions does not match confusion matrices")
    if not np.array_equal(e0.sum(axis=1), e1.sum(axis=1)):
        raise ValueError("E0 and E1 true-class supports differ")

    flows = pm_flow(e0, e1)
    pairs = summarize_pairs(paired)
    transition = pm_true_transition(paired)
    pmo_review = []
    for row in paired:
        kind = label_for_review(row)
        if kind is not None:
            pmo_review.append({"review_group": kind, **row})

    matrix_delta = e1 - e0
    write_csv(args.output_dir / "confusion_delta_E1_minus_E0.csv",
              [{"true_class": name, **{c: int(matrix_delta[i, j]) for j, c in enumerate(CLASSES)}}
               for i, name in enumerate(CLASSES)], ["true_class", *CLASSES])
    write_csv(args.output_dir / "pmo_error_flows.csv", flows,
              ["direction", "other_class", "E0", "E1", "E1_minus_E0"])
    write_csv(args.output_dir / "paired_outcomes_by_class.csv", pairs,
              ["true_class", "support", "both_correct", "e1_corrected_e0_error",
               "e1_new_error", "both_wrong", "net_more_correct_e1"])
    write_csv(args.output_dir / "true_pmo_prediction_transition.csv",
              [{"E0_pred_class": CLASSES[i], **{c: int(transition[i, j]) for j, c in enumerate(CLASSES)}}
               for i in range(4)], ["E0_pred_class", *CLASSES])
    write_csv(args.output_dir / "pmo_review_candidates.csv", pmo_review,
              ["review_group", *paired[0].keys()])

    plot_confusions(e0, e1, args.output_dir / "confusion_matrices.png")
    plot_pmo_flows(flows, args.output_dir / "pmo_error_flows.png")
    plot_paired_changes(pairs, args.output_dir / "paired_outcomes.png")
    
    all_row = pairs[-1]
    pmo_row = next(item for item in pairs if item["true_class"] == "PMO")
    summary = {
        "num_test_images": len(paired),
        "class_support": dict(zip(CLASSES, map(int, e0.sum(axis=1)))),
        "e0_correct": int(np.trace(e0)),
        "e1_correct": int(np.trace(e1)),
        "paired_all": all_row,
        "paired_true_pmo": pmo_row,
        "pmo_true_correct_e0": int(e0[1, 1]),
        "pmo_true_correct_e1": int(e1[1, 1]),
        "pmo_false_positives_e0": int(e0[:, 1].sum() - e0[1, 1]),
        "pmo_false_positives_e1": int(e1[:, 1].sum() - e1[1, 1]),
        "review_groups": dict(Counter(row["review_group"] for row in pmo_review)),
        "integrity": "PASS: each CSV agrees with sample-level predictions",
    }
    with (args.output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(f"Integrity checks: PASS | test images: {len(paired)}")
    print(f"E0 correct: {summary['e0_correct']}; E1 correct: {summary['e1_correct']}")
    print(f"All: corrected={all_row['e1_corrected_e0_error']}, new_errors={all_row['e1_new_error']}")
    print(f"True PMO: corrected={pmo_row['e1_corrected_e0_error']}, new_errors={pmo_row['e1_new_error']}")
    print(f"PMO false positives: {summary['pmo_false_positives_e0']} -> {summary['pmo_false_positives_e1']}")
    print(f"Outputs saved to: {args.output_dir}")


if __name__ == "__main__":
    main()


from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

# 图像直接保存为 PNG；适合终端或没有图形窗口的环境。
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter

CLASS_NAMES = ("BLA", "PMO", "MYB", "MMZ")
RUNS = (("E0", "E0 Scratch"), ("E1", "E1 ImageNet"))

# 需要提取的数值字段。这些字段已经由 train.py 在每轮末尾计算好。
NUMERIC_FIELDS = (
    "train_loss", "val_loss", "val_accuracy", "val_macro_f1",
    "pmo_precision", "pmo_recall", "pmo_f1", "epoch_seconds", "learning_rate",
)


def load_and_flatten(path: Path, experiment_id: str) -> list[dict]:
    """步骤 1：逐行解析 JSONL，只提取 epoch_end，并将嵌套类别指标展开。

    JSONL 每行是独立的 JSON 对象：不需要 pandas，也不需要一次性读入整个文件。
    输出 list[dict]；每个 dict 是一个 Epoch 的扁平化绘图记录。
    """
    if not path.is_file():
        raise FileNotFoundError(f"找不到日志文件：{path}")

    extracted = []
    with path.open("r", encoding="utf-8") as source:
        for line_no, line in enumerate(source, start=1):
            if not line.strip():  # 容许空行
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"JSON parsing failed:{path} on line{line_no}") from exc
            if raw.get("event") != "epoch_end":
                continue  # 跳过未来可能出现的 run_start、summary 等事件

            if raw.get("experiment_id") not in (None, experiment_id):
                raise ValueError(f"{path}:{line_no} 的 experiment_id 与 {experiment_id} 不一致")
            try:
                epoch = int(raw["epoch"])
                global_step = int(raw["global_step"])
                per_class = raw["val_per_class"]
                row = {
                    "experiment": experiment_id,
                    "epoch": epoch,
                    "global_step": global_step,
                    # 当前轮是否刷新过历史最佳，注意不等于最终选中模型。
                    "is_best_so_far": bool(raw["is_best"]),
                    "best_epoch_so_far": int(raw["best_epoch_so_far"]),
                    "epochs_without_improvement": int(raw["epochs_without_improvement"]),
                }
                for field in NUMERIC_FIELDS:
                    row[field] = float(raw[field])
                # 原日志中 val_per_class 是嵌套字典。将它转换成
                # BLA_precision、BLA_recall、BLA_f1、BLA_support 等列。
                for name in CLASS_NAMES:
                    for metric in ("precision", "recall", "f1"):
                        row[f"{name}_{metric}"] = float(per_class[name][metric])
                    row[f"{name}_support"] = int(per_class[name]["support"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{line_no} 缺少字段或数值不合法：{exc}") from exc

            if epoch < 1 or global_step < 1:
                raise ValueError(f"{path}:{line_no} 的 epoch/global_step 必须为正数")
            if not all(math.isfinite(row[field]) for field in NUMERIC_FIELDS):
                raise ValueError(f"{path}:{line_no} 存在 NaN 或 Inf")

            if not math.isclose(row["pmo_f1"], row["PMO_f1"], abs_tol=1e-9):
                raise ValueError(f"{path}:{line_no} 的 PMO F1 字段不一致")
            extracted.append(row)

    if not extracted:
        raise ValueError(f"epoch_end not exist in {path}")

    extracted.sort(key=lambda row: row["epoch"])
    epochs = [row["epoch"] for row in extracted]
    if len(epochs) != len(set(epochs)):
        raise ValueError(f"{path} Repetitive Epoch detected")
    return extracted


def select_best(rows: list[dict]) -> dict:
    return max(rows, key=lambda row: row["val_macro_f1"])


def plot_metric(ax, histories: dict[str, list[dict]], field: str,
                title: str, *, percent: bool = False) -> None:
    for experiment_id, label in RUNS:
        rows = histories[experiment_id]
        best = select_best(rows)
        x = [row["epoch"] for row in rows]
        y = [row[field] for row in rows]
        linestyle = "-" if experiment_id == "E0" else "--"
        (line,) = ax.plot(x, y, linestyle=linestyle, linewidth=1.9,
                          label=f"{label} (selected e{best['epoch']})")
        ax.scatter(best["epoch"], best[field], marker="*", s=105,
                   color=line.get_color(), zorder=5)

    ax.set(title=title, xlabel="Epoch", ylabel="Score" if percent else "Cross-entropy")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=9))
    if percent:
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
        # 放大 70%~85% 区间是为了观察细微变化；刻度明确标明不是从 0 开始。
        all_values = [row[field] for rows in histories.values() for row in rows]
        lo, hi = min(all_values), max(all_values)
        pad = max((hi - lo) * 0.12, 0.01)
        ax.set_ylim(max(0.0, lo - pad), min(1.0, hi + pad))
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)


def save_overview(histories: dict[str, list[dict]], outdir: Path) -> Path:
    panels = (
        ("train_loss", "A · Training Loss", False),
        ("val_loss", "B · Validation Loss", False),
        ("val_macro_f1", "C · Validation Macro F1", True),
        ("pmo_f1", "D · Validation PMO F1", True),
    )
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.6), layout="constrained")
    for ax, (field, title, percent) in zip(axes.flat, panels):
        plot_metric(ax, histories, field, title, percent=percent)
    fig.suptitle(" E0 vs E1: Convergence", fontsize=15)
    path = outdir / "convergence_2x2.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)  
    return path


def save_diagnostics(histories: dict[str, list[dict]], outdir: Path) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.6), layout="constrained")
    for ax, field, title in zip(
        (axes[0, 0], axes[0, 1], axes[1, 0]),
        ("val_accuracy", "pmo_precision", "pmo_recall"),
        ("A · Validation Accuracy", "B · PMO Precision", "C · PMO Recall"),
    ):
        plot_metric(ax, histories, field, title, percent=True)
    ax = axes[1, 1]
    centers = list(range(len(CLASS_NAMES)))
    width = 0.36
    for i, (experiment_id, label) in enumerate(RUNS):
        best = select_best(histories[experiment_id])
        positions = [x + (i - 0.5) * width for x in centers]
        values = [best[f"{name}_f1"] for name in CLASS_NAMES]
        ax.bar(positions, values, width=width, label=f"{label} (e{best['epoch']})")
    ax.set(title="D · Per-class F1 (selected checkpoints)", ylabel="F1", ylim=(0, 1))
    ax.set_xticks(centers, CLASS_NAMES)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(" E0 vs E1: Classification Diagnostics", fontsize=15)
    path = outdir / "diagnostics_2x2.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def save_csv(histories: dict[str, list[dict]], outdir: Path) -> tuple[Path, Path]:
    all_rows = [row for experiment_id, _ in RUNS for row in histories[experiment_id]]
    long_path = outdir / "epoch_metrics_long.csv"
    with long_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)
    summary_fields = [
        "experiment", "selected_epoch", "global_step", "val_accuracy",
        "val_macro_f1", "val_loss", "pmo_precision", "pmo_recall", "pmo_f1",
    ] + [f"{name}_f1" for name in CLASS_NAMES]
    summary_path = outdir / "selected_models.csv"
    with summary_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=summary_fields)
        writer.writeheader()
        for experiment_id, _ in RUNS:
            best = select_best(histories[experiment_id])
            summary = {"experiment": experiment_id, "selected_epoch": best["epoch"]}
            summary.update({field: best[field] for field in summary_fields if field in best})
            writer.writerow(summary)
    return long_path, summary_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw metrics plot and export csv table")
    parser.add_argument("--e0", type=Path, required=True, help="E0's history.jsonl")
    parser.add_argument("--e1", type=Path, required=True, help="E1's history.jsonl")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/figures"))
    args = parser.parse_args()


    histories = {
        "E0": load_and_flatten(args.e0, "E0"),
        "E1": load_and_flatten(args.e1, "E1"),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)


    outputs = [
        save_overview(histories, args.output_dir),
        save_diagnostics(histories, args.output_dir),
        *save_csv(histories, args.output_dir),
    ]
    print("\n========== Generating results ==========")
    for path in outputs:
        print(path)
    print("\n========== Models selected based on Val Macro F1 ==========")
    for experiment_id, label in RUNS:
        rows = histories[experiment_id]
        best = select_best(rows)
        pmo_peak = max(rows, key=lambda row: row["pmo_f1"])
        print(f"{label}: total Epoch: {len(rows)} ; best={best['epoch']}; "
              f"Macro F1={best['val_macro_f1']:.6f}; "
              f"PMO F1={best['pmo_f1']:.6f}; "
              f"PMO highest=e{pmo_peak['epoch']} ({pmo_peak['pmo_f1']:.6f}, )")
    print("Only history.jsonl used, without accessing Test set")


if __name__ == "__main__":
    main()


from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg") 
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset

from src.evaluator import CLASS_NAMES, classification_metrics
from src.image_transforms import build_transform
from src.models import build_resnet18


ROOT = Path(__file__).resolve().parent
SPLIT_CSV = ROOT / "data/splits/focus4_split_seed42.csv"
IMAGE_ROOT = ROOT / "data/bone_marrow_cell_dataset"
RUNS_ROOT = ROOT / "outputs/runs"
EXPECTED_TEST_SAMPLES = 6_716
EXPECTED_CLASS_SUPPORT = {"BLA": 2395, "PMO": 2399, "MYB": 1311, "MMZ": 611}
NUM_CLASSES = len(CLASS_NAMES)
LABELS = list(range(NUM_CLASSES))

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="E0/E1 independent TEST evaluation")
    parser.add_argument("--e0-run", default="E0_Scratch_seed42")
    parser.add_argument("--e1-run", default="E1_ImageNet_seed42")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--output-dir", type=Path,
                        default=Path("outputs/evaluations"))
    parser.add_argument("--confirm-final-test", action="store_true",
                        help="model confirmed")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if not args.confirm_final_test:
        parser.error("必须显式提供 --confirm-final-test，避免提前使用 TEST。")
    if args.e0_run == args.e1_run:
        parser.error("E0 和 E1 不能指向同一运行目录")
    for name in (args.e0_run, args.e1_run):
        if not name or Path(name).name != name or name in {".", ".."}:
            parser.error("--e0-run 和 --e1-run 必须是输出运行目录的简单名称")
    return args


def sha256_file(path: Path) -> str:
    """分块计算文件摘要；与正式 train.py 使用相同方法。"""
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def load_and_verify_run(run_name: str, expected_id: str) -> dict:
    """核查 config.json、history.jsonl 与 best.pt 的一致性。"""
    run_dir = RUNS_ROOT / run_name
    config_path = run_dir / "config.json"
    best_path = run_dir / "best.pt"
    history_path = run_dir / "history.jsonl"
    for path in (config_path, best_path, history_path):
        if not path.is_file():
            raise FileNotFoundError(f"缺少正式实验文件：{path}")

    config = read_json(config_path)
    if config.get("experiment_id") != expected_id:
        raise ValueError(f"{run_name}: experiment_id 不等于 {expected_id}")
    if config.get("run_name") != run_name:
        raise ValueError(f"{run_name}: config.json 的 run_name 不一致")
    if config.get("pretrained") is not (expected_id == "E1"):
        raise ValueError(f"{run_name}: pretrained 与实验身份不一致")
    if config.get("class_names") != list(CLASS_NAMES):
        raise ValueError(f"{run_name}: 类别顺序不匹配")
    if config.get("model") != "resnet18" or config.get("num_classes") != NUM_CLASSES:
        raise ValueError(f"{run_name}: 模型结构配置不匹配")
    if config.get("test_set_used") is not False:
        raise ValueError(f"{run_name}: 训练配置中 TEST 使用状态异常")
    if config.get("split_csv_sha256") != sha256_file(SPLIT_CSV):
        raise ValueError(f"{run_name}: 当前划分 CSV 的哈希与训练时不同")


    ckpt = torch.load(best_path, map_location="cpu", weights_only=True)
    if ckpt.get("format_version") != 1:
        raise ValueError(f"{run_name}: Checkpoint 格式版本不支持")
    if ckpt.get("run_config") != config:
        raise ValueError(f"{run_name}: Checkpoint 与 config.json 内容不一致")


    with history_path.open("r", encoding="utf-8") as file:
        history = [json.loads(line) for line in file if line.strip()]
    epochs = [row for row in history if row.get("event") == "epoch_end"]
    if not epochs:
        raise ValueError(f"{run_name}: 训练日志中没有 Epoch 记录")
    selected = max(epochs, key=lambda row: row["val_macro_f1"])
    if int(ckpt.get("epoch_completed", -1)) != int(selected["epoch"]):
        raise ValueError(f"{run_name}: best.pt 的 Epoch 不等于日志中的最佳轮")
    if not math.isclose(float(ckpt["best_val_macro_f1"]),
                        float(selected["val_macro_f1"]), rel_tol=0, abs_tol=1e-10):
        raise ValueError(f"{run_name}: Checkpoint 的最佳验证指标与日志不一致")


    model = build_resnet18(pretrained=False, num_classes=NUM_CLASSES)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)

    print(f"[PASS] {expected_id}: best Epoch={selected['epoch']}, "
          f"Val Macro F1={selected['val_macro_f1']:.6f}, "
          f"Checkpoint={best_path.relative_to(ROOT)}", flush=True)
    return {
        "model": model,
        "config": config,
        "best_epoch": int(selected["epoch"]),
        "best_val_macro_f1": float(selected["val_macro_f1"]),
        "checkpoint_path": best_path,
        "checkpoint_sha256": sha256_file(best_path),
    }


def verify_pair(e0: dict, e1: dict) -> None:
    """核对两组应固定的实验条件；唯一允许的主要差异是 Backbone 初始化。"""
    keys = (
        "protocol", "model", "num_classes", "class_names",
        "optimizer", "learning_rate", "weight_decay", "batch_size",
        "num_workers", "drop_last", "pin_memory", "image_size",
        "normalization_mean", "normalization_std", "train_augmentation",
        "max_epochs", "early_stopping_patience", "best_checkpoint_rule",
        "random_seed", "classifier_head_seed", "classifier_head_init_sha256",
        "train_shuffle_seed", "train_samples", "val_samples",
        "split_csv", "split_csv_sha256",
    )
    a, b = e0["config"], e1["config"]
    differences = [key for key in keys if a.get(key) != b.get(key)]
    if differences:
        raise ValueError("E0/E1 存在不应有的实验配置差异：" + ", ".join(differences))
    if a.get("pretrained_weights") is not None:
        raise ValueError("E0 不应该有 ImageNet 预训练权重")
    if b.get("pretrained_weights") != "IMAGENET1K_V1":
        raise ValueError("E1 的预训练权重版本不是 IMAGENET1K_V1")
    print("[PASS] E0/E1 固定超参数、划分哈希、FC 初始哈希一致", flush=True)


class TestDatasetWithPaths(Dataset):
    """只负责测试集读取，不改变已有 src.datasets.py 或训练逻辑。"""

    def __init__(self, split_csv: Path, image_root: Path):
        self.image_root = image_root
        self.transform = build_transform("test")
        self.records: list[dict] = []

        with split_csv.open("r", encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            required = {"relative_path", "class_name", "label", "split"}
            if reader.fieldnames is None or not required.issubset(reader.fieldnames):
                raise ValueError("split CSV 缺少必要列：" + str(required))
            for row in reader:
                if row["split"] != "test":
                    continue
                relative_path = row["relative_path"]
                relative = Path(relative_path)
                if relative.is_absolute() or ".." in relative.parts:
                    raise ValueError(f"不安全的相对路径：{relative_path}")
                label = int(row["label"])
                if label not in LABELS or row["class_name"] != CLASS_NAMES[label]:
                    raise ValueError(f"类别映射错误：{relative_path}")
                self.records.append({"relative_path": relative_path, "label": label})

        self.records.sort(key=lambda row: row["relative_path"])
        paths = [row["relative_path"] for row in self.records]
        if len(paths) != len(set(paths)):
            raise ValueError("TEST CSV 中存在重复图像路径")
        if len(self.records) != EXPECTED_TEST_SAMPLES:
            raise ValueError(f"TEST 数量应为 {EXPECTED_TEST_SAMPLES}，实际 {len(self.records)}")
        counter = Counter(CLASS_NAMES[row["label"]] for row in self.records)
        if dict(counter) != EXPECTED_CLASS_SUPPORT:
            raise ValueError(f"TEST 各类样本量不符合锁定划分：{dict(counter)}")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index: int):
        item = self.records[index]
        image_path = self.image_root / item["relative_path"]
        with Image.open(image_path) as image:
            image = image.convert("RGB")
            tensor = self.transform(image)
        return tensor, item["label"], item["relative_path"]


# ------------------------------------------------------------
# 4. 模型推理：同一 Test DataLoader，分别前向执行 E0 和 E1
# ------------------------------------------------------------
def predict(model: torch.nn.Module, loader: DataLoader,
            device: torch.device, run_id: str) -> dict:
    model = model.to(device)
    model.eval()  # 禁用 Dropout、使用 BN 的已训练统计量
    paths, labels, probabilities = [], [], []

    with torch.inference_mode():  # 不构建反向传播计算图，也不会更新参数
        for batch_index, (images, y, names) in enumerate(loader, start=1):
            logits = model(images.to(device))
            if logits.ndim != 2 or logits.shape[1] != NUM_CLASSES:
                raise RuntimeError(f"{run_id} logits 形状错误：{tuple(logits.shape)}")
            if not torch.isfinite(logits).all().item():
                raise RuntimeError(f"{run_id} 出现非有限 logits")
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            if not np.isfinite(probs).all():
                raise RuntimeError(f"{run_id} 预测概率存在 NaN/Inf")
            paths.extend(names)
            labels.extend(y.tolist())
            probabilities.append(probs)
            if batch_index % 100 == 0 or batch_index == len(loader):
                print(f"{run_id}: TEST {batch_index}/{len(loader)} batches", flush=True)

    probs = np.concatenate(probabilities, axis=0)
    true = np.asarray(labels, dtype=np.int64)
    pred = probs.argmax(axis=1)
    if len(paths) != EXPECTED_TEST_SAMPLES:
        raise RuntimeError(f"{run_id} 未遍历完整 TEST 数据")
    if not np.allclose(probs.sum(axis=1), 1.0, rtol=0, atol=1e-5):
        raise RuntimeError(f"{run_id} Softmax 概率和不等于 1")
    return {"paths": paths, "true": true, "pred": pred, "prob": probs}


# ------------------------------------------------------------
# 5. 评价指标：仅在推理完成后，统一按照预先规定的口径计算
# ------------------------------------------------------------
def score_predictions(result: dict) -> tuple[dict, np.ndarray]:
    true, pred, prob = result["true"], result["pred"], result["prob"]
    base = classification_metrics(true.tolist(), pred.tolist())
    confusion = confusion_matrix(true, pred, labels=LABELS)

    # AUC 使用连续的预测概率（不是 argmax 的离散类别）。
    pmo_indicator = (true == CLASS_NAMES.index("PMO")).astype(int)
    score = {
        "test_samples": int(len(true)),
        "accuracy": float(base["accuracy"]),
        "macro_f1": float(base["macro_f1"]),
        "balanced_accuracy": float(balanced_accuracy_score(true, pred)),
        "pmo_precision": float(base["per_class"]["PMO"]["precision"]),
        "pmo_recall": float(base["per_class"]["PMO"]["recall"]),
        "pmo_f1": float(base["per_class"]["PMO"]["f1"]),
        "pmo_ovr_auc": float(roc_auc_score(pmo_indicator, prob[:, 1])),
        "macro_ovr_auc": float(roc_auc_score(
            true, prob, labels=LABELS, multi_class="ovr", average="macro")),
        "per_class": base["per_class"],
    }
    if confusion.sum() != len(true):
        raise RuntimeError("混淆矩阵计数与测试集样本量不一致")
    return score, confusion


# ------------------------------------------------------------
# 6. 结果导出：一份 JSON 总结、一份配对预测、两份混淆矩阵等
# ------------------------------------------------------------
def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def export_results(output_dir: Path, runs: dict, predictions: dict,
                   scores: dict, matrices: dict) -> None:
    # (a) 保存逐样本配对预测。两组同一行一定对应同一张原始图片。
    e0, e1 = predictions["E0"], predictions["E1"]
    if e0["paths"] != e1["paths"] or not np.array_equal(e0["true"], e1["true"]):
        raise RuntimeError("E0/E1 的 TEST 样本顺序或真实标签不一致")
    fields = ["relative_path", "true_label", "true_class"]
    for run_id in ("E0", "E1"):
        fields += [f"{run_id}_pred_label", f"{run_id}_pred_class", f"{run_id}_correct"]
        fields += [f"{run_id}_prob_{name}" for name in CLASS_NAMES]

    paired_rows = []
    for index, path in enumerate(e0["paths"]):
        actual = int(e0["true"][index])
        row = {"relative_path": path, "true_label": actual,
               "true_class": CLASS_NAMES[actual]}
        for run_id in ("E0", "E1"):
            pred = predictions[run_id]
            predicted = int(pred["pred"][index])
            row[f"{run_id}_pred_label"] = predicted
            row[f"{run_id}_pred_class"] = CLASS_NAMES[predicted]
            row[f"{run_id}_correct"] = int(actual == predicted)
            for class_index, class_name in enumerate(CLASS_NAMES):
                row[f"{run_id}_prob_{class_name}"] = f"{pred['prob'][index, class_index]:.8f}"
        paired_rows.append(row)
    write_csv(output_dir / "paired_predictions.csv", fields, paired_rows)

    # (b) 混淆矩阵：行是真实标签，列是预测标签，索引顺序固定。
    for run_id in ("E0", "E1"):
        matrix = matrices[run_id]
        rows = [dict(true_class=name, **{
            CLASS_NAMES[j]: int(matrix[i, j]) for j in LABELS
        }) for i, name in enumerate(CLASS_NAMES)]
        write_csv(output_dir / f"{run_id}_confusion.csv",
                  ["true_class", *CLASS_NAMES], rows)

    # (c) 总指标表，delta 的单位是比例值（乘 100 后是百分点）。
    metrics = (
        "accuracy", "macro_f1", "balanced_accuracy", "pmo_precision",
        "pmo_recall", "pmo_f1", "pmo_ovr_auc", "macro_ovr_auc",
    )
    rows = [{"metric": key, "E0": f"{scores['E0'][key]:.8f}",
             "E1": f"{scores['E1'][key]:.8f}",
             "E1_minus_E0": f"{scores['E1'][key] - scores['E0'][key]:+.8f}"}
            for key in metrics]
    write_csv(output_dir / "metrics_comparison.csv",
              ["metric", "E0", "E1", "E1_minus_E0"], rows)

    payload = {
        "description": "final independent image-level TEST comparison",
        "selection_rule": "highest validation macro_f1 (fixed before TEST)",
        "class_order": list(CLASS_NAMES),
        "test_samples": EXPECTED_TEST_SAMPLES,
        "E0": {"selected_epoch": runs["E0"]["best_epoch"],
               "selected_val_macro_f1": runs["E0"]["best_val_macro_f1"],
               **scores["E0"]},
        "E1": {"selected_epoch": runs["E1"]["best_epoch"],
               "selected_val_macro_f1": runs["E1"]["best_val_macro_f1"],
               **scores["E1"]},
        "delta_E1_minus_E0": {
            key: scores["E1"][key] - scores["E0"][key] for key in metrics
        },
        "limitations": [
            "Single training seed 42; do not claim statistical significance.",
            "Image-level split, not independently verified patient-level split.",
            "PMO is a morphological cell class, not a diagnosis of APL.",
        ],
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    manifest = {
        "split_csv": str(SPLIT_CSV.relative_to(ROOT)),
        "split_csv_sha256": sha256_file(SPLIT_CSV),
        "evaluation": "one final fixed evaluation of E0/E1 best checkpoints",
        "test_set_used": True,
        "E0_checkpoint": str(runs["E0"]["checkpoint_path"].relative_to(ROOT)),
        "E0_checkpoint_sha256": runs["E0"]["checkpoint_sha256"],
        "E1_checkpoint": str(runs["E1"]["checkpoint_path"].relative_to(ROOT)),
        "E1_checkpoint_sha256": runs["E1"]["checkpoint_sha256"],
    }
    (output_dir / "evaluation_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def plot_confusion_matrices(output_dir: Path, matrices: dict) -> None:
    """同一张 Figure 上展示两组的原始计数与按真实类别归一化比例。"""
    fig, axes = plt.subplots(2, 2, figsize=(11, 9), layout="constrained")
    for col, run_id in enumerate(("E0", "E1")):
        raw = matrices[run_id]
        normalized = raw / raw.sum(axis=1, keepdims=True)
        for row, (array, title, fmt) in enumerate((
            (raw, "Counts", "d"),
            (normalized, "Row normalized", ".1%"),
        )):
            ax = axes[row, col]
            # 归一化图的 [0,1] 范围固定，两个模型可直接比较。
            im = ax.imshow(array, cmap="Blues", vmin=0,
                           vmax=(1 if row == 1 else max(1, raw.max())))
            ax.set_title(f"{run_id} | {title}")
            ax.set_xticks(LABELS, CLASS_NAMES)
            ax.set_yticks(LABELS, CLASS_NAMES)
            ax.set_xlabel("Predicted class")
            ax.set_ylabel("True class")
            for i in LABELS:
                for j in LABELS:
                    cell = array[i, j]
                    shown = f"{int(cell):d}" if fmt == "d" else f"{cell:.1%}"
                    ax.text(j, i, shown, ha="center", va="center", fontsize=9,
                            color="white" if cell > im.norm.vmax / 2 else "black")
    fig.suptitle("Independent TEST confusion matrices | rows=true, columns=predicted")
    fig.savefig(output_dir / "confusion_matrices.png", dpi=200)
    plt.close(fig)


# ------------------------------------------------------------
# 7. 主流程：预检 → TEST 推理 → 指标计算 → 保存全部输出
# ------------------------------------------------------------
def main() -> None:
    args = parse_args()
    output_dir = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    if output_dir.exists():
        raise FileExistsError(f"结果目录已存在，拒绝覆盖或重复测试：{output_dir}")
    if not SPLIT_CSV.is_file() or not IMAGE_ROOT.is_dir():
        raise FileNotFoundError("缺少固定 split CSV 或骨髓原始图像目录")

    # 严格先完成两个模型的身份、训练协议及 Checkpoint 检查。
    runs = {
        "E0": load_and_verify_run(args.e0_run, "E0"),
        "E1": load_and_verify_run(args.e1_run, "E1"),
    }
    verify_pair(runs["E0"], runs["E1"])

    # 直到这里，才创建并遍历此前封存的 TEST 数据集。
    test_dataset = TestDatasetWithPaths(SPLIT_CSV, IMAGE_ROOT)
    loader = DataLoader(test_dataset, batch_size=args.batch_size,
                        shuffle=False, num_workers=0, drop_last=False,
                        pin_memory=False)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Device={device} | TEST={len(test_dataset)} | Batch={args.batch_size}", flush=True)

    predictions: dict[str, dict] = {}
    scores: dict[str, dict] = {}
    matrices: dict[str, np.ndarray] = {}
    for run_id in ("E0", "E1"):
        print(f"\n========== {run_id}: FINAL TEST ==========" , flush=True)
        model = runs[run_id].pop("model")
        predictions[run_id] = predict(model, loader, device, run_id)
        scores[run_id], matrices[run_id] = score_predictions(predictions[run_id])
        del model  # 测完第一组及时释放设备侧网络参数
        if device.type == "mps":
            torch.mps.empty_cache()

    # 计算结果写入新的输出目录；不会修改输入数据、训练日志或权重。
    output_dir.mkdir(parents=True, exist_ok=False)
    export_results(output_dir, runs, predictions, scores, matrices)
    plot_confusion_matrices(output_dir, matrices)

    print("\n========== FINAL INDEPENDENT TEST SUMMARY ==========")
    for key in ("accuracy", "macro_f1", "balanced_accuracy",
                "pmo_precision", "pmo_recall", "pmo_f1",
                "pmo_ovr_auc", "macro_ovr_auc"):
        a, b = scores["E0"][key], scores["E1"][key]
        print(f"{key:>19}: E0={a:.6f} | E1={b:.6f} | E1-E0={b-a:+.6f}")
    print(f"Saved: {output_dir.relative_to(ROOT) if output_dir.is_relative_to(ROOT) else output_dir}")
    print("TEST evaluation finished; do not tune models against these results.")


if __name__ == "__main__":
    main()

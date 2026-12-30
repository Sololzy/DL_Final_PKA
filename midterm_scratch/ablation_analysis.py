import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


HISTORY_KEYS = {
    "train_loss": ("train_loss", "train_losses", "loss_train"),
    "val_loss": ("val_loss", "val_losses", "loss_val"),
    "train_acc": ("train_acc", "train_accuracy", "acc_train"),
    "val_acc": ("val_acc", "val_accuracy", "acc_val"),
}

METRIC_KEYS = (
    "TN",
    "FP",
    "FN",
    "TP",
    "accuracy",
    "precision",
    "recall",
    "f1",
    "false_positive_rate",
)

METRIC_ALIASES = {
    "false_positive_rate": ("false_positive_rate", "fpr"),
    "f1": ("f1", "f1_score"),
    "accuracy": ("accuracy", "acc"),
}


def _lookup_ci(d: dict[str, Any], candidates: tuple[str, ...]) -> Any:
    lower_map = {k.lower(): v for k, v in d.items()}
    for c in candidates:
        if c.lower() in lower_map:
            return lower_map[c.lower()]
    return None


def extract_history(data: dict[str, Any]) -> dict[str, list[float]]:
    raw = data.get("history", data)
    out: dict[str, list[float]] = {}

    if isinstance(raw, list) and raw and isinstance(raw[0], dict):
        for std_key, aliases in HISTORY_KEYS.items():
            vals = []
            for row in raw:
                v = _lookup_ci(row, aliases)
                if v is not None:
                    vals.append(float(v))
            if vals:
                out[std_key] = vals
        return out

    if isinstance(raw, dict):
        for std_key, aliases in HISTORY_KEYS.items():
            v = _lookup_ci(raw, aliases)
            if isinstance(v, list) and v:
                out[std_key] = [float(x) for x in v]
    return out


def _looks_like_metrics(d: Any) -> bool:
    if not isinstance(d, dict):
        return False
    keys_lower = {k.lower() for k in d.keys()}
    hits = keys_lower.intersection({"accuracy", "acc", "f1", "f1_score", "tp", "tn", "precision", "recall"})
    return len(hits) >= 2


def extract_metrics(data: dict[str, Any]) -> dict[str, float | int]:
    candidate_dicts: list[dict[str, Any]] = []
    for k in (
        "val_metrics",
        "best_val_metrics",
        "final_val_metrics",
        "best_metrics",
        "final_metrics",
        "metrics",
        "evaluation",
        "summary",
        "val",
        "result",
    ):
        v = data.get(k)
        if isinstance(v, dict):
            if _looks_like_metrics(v):
                candidate_dicts.append(v)
            for sub_k in ("metrics", "val_metrics", "val"):
                sub = v.get(sub_k)
                if _looks_like_metrics(sub):
                    candidate_dicts.append(sub)

    if _looks_like_metrics(data):
        candidate_dicts.append(data)

    if not candidate_dicts:
        return {}

    src = candidate_dicts[0]
    metrics: dict[str, float | int] = {}

    for mk in METRIC_KEYS:
        aliases = METRIC_ALIASES.get(mk, (mk,))
        v = _lookup_ci(src, aliases)
        if v is not None:
            metrics[mk] = int(v) if mk in ("TN", "FP", "FN", "TP") else float(v)

    cm = src.get("confusion_matrix") or data.get("confusion_matrix")
    if isinstance(cm, list) and len(cm) == 2 and all(isinstance(r, list) and len(r) == 2 for r in cm):
        metrics.setdefault("TN", int(cm[0][0]))
        metrics.setdefault("FP", int(cm[0][1]))
        metrics.setdefault("FN", int(cm[1][0]))
        metrics.setdefault("TP", int(cm[1][1]))

    return metrics


def load_runs(outputs_dir: Path) -> dict[str, dict[str, Any]]:
    runs: dict[str, dict[str, Any]] = {}
    for res_file in sorted(outputs_dir.glob("*/results.json")):
        name = res_file.parent.name
        with res_file.open("r", encoding="utf-8") as f:
            raw = json.load(f)
        runs[name] = {
            "raw": raw,
            "history": extract_history(raw),
            "metrics": extract_metrics(raw),
        }
    return runs


def plot_group_curves(
    runs: dict[str, dict[str, Any]],
    group_names: list[str],
    title: str,
    out_path: Path,
) -> bool:
    present = [n for n in group_names if n in runs and runs[n]["history"]]
    if not present:
        print(f"[SKIP] Không tìm thấy history cho nhóm: {title}")
        return False

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(title, fontsize=13, fontweight="bold")

    for name in present:
        h = runs[name]["history"]
        if "val_loss" in h:
            epochs = list(range(1, len(h["val_loss"]) + 1))
            axes[0].plot(epochs, h["val_loss"], linewidth=2, label=f"{name} (val)")
        if "train_loss" in h:
            epochs = list(range(1, len(h["train_loss"]) + 1))
            axes[0].plot(epochs, h["train_loss"], linestyle="--", alpha=0.55, label=f"{name} (train)")

        if "val_acc" in h:
            epochs = list(range(1, len(h["val_acc"]) + 1))
            axes[1].plot(epochs, h["val_acc"], linewidth=2, label=f"{name} (val)")
        if "train_acc" in h:
            epochs = list(range(1, len(h["train_acc"]) + 1))
            axes[1].plot(epochs, h["train_acc"], linestyle="--", alpha=0.55, label=f"{name} (train)")

    axes[0].set_title("Loss theo Epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].set_title("Accuracy theo Epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[OK] Đã lưu biểu đồ: {out_path}")
    return True


def plot_confusion_matrix(name: str, m: dict[str, float | int], out_path: Path) -> bool:
    if not all(k in m for k in ("TN", "FP", "FN", "TP")):
        print(f"[SKIP] {name} thiếu TN/FP/FN/TP nên chưa vẽ được Confusion Matrix.")
        return False

    cm = np.array([[int(m["TN"]), int(m["FP"])], [int(m["FN"]), int(m["TP"])]])
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax)

    labels = ["OFF (0)", "ON (1)"]
    ax.set_xticks([0, 1], labels=labels)
    ax.set_yticks([0, 1], labels=labels)
    ax.set_xlabel("Dự đoán")
    ax.set_ylabel("Nhãn thực tế")
    ax.set_title(f"Confusion Matrix — {name}\n(Tổng: {int(cm.sum())} ảnh val)")

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.0
    for i in range(2):
        for j in range(2):
            color = "white" if cm[i, j] > thresh else "black"
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", color=color, fontsize=14, fontweight="bold")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[OK] Đã lưu Confusion Matrix: {out_path}")
    return True


def fmt_val(v: float | int | None, is_int: bool = False) -> str:
    if v is None:
        return "—"
    if is_int:
        return str(int(v))
    return f"{float(v):.4f}"


def write_summary_md(
    runs: dict[str, dict[str, Any]],
    out_path: Path,
    baseline_json: Path | None,
) -> None:
    lines = [
        "| Mô hình | TN | FP | FN | TP | Accuracy | Precision | Recall | F1 | FPR |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    if baseline_json and baseline_json.is_file():
        with baseline_json.open("r", encoding="utf-8") as f:
            b = json.load(f)
        b_name = b.get("name", "OpenCV Baseline (A7_104)")
        bm = extract_metrics(b)
        lines.append(
            f"| **{b_name}** "
            f"| {fmt_val(bm.get('TN'), True)} | {fmt_val(bm.get('FP'), True)} "
            f"| {fmt_val(bm.get('FN'), True)} | {fmt_val(bm.get('TP'), True)} "
            f"| {fmt_val(bm.get('accuracy'))} | {fmt_val(bm.get('precision'))} "
            f"| {fmt_val(bm.get('recall'))} | {fmt_val(bm.get('f1'))} "
            f"| {fmt_val(bm.get('false_positive_rate'))} |"
        )
    else:
        lines.append(
            "| **OpenCV Baseline (A7_104)** | *điền từ OPENCV_BASELINE.md* | — | — | — | — | — | — | — | — |"
        )

    for name, info in runs.items():
        m = info["metrics"]
        lines.append(
            f"| `{name}` "
            f"| {fmt_val(m.get('TN'), True)} | {fmt_val(m.get('FP'), True)} "
            f"| {fmt_val(m.get('FN'), True)} | {fmt_val(m.get('TP'), True)} "
            f"| {fmt_val(m.get('accuracy'))} | {fmt_val(m.get('precision'))} "
            f"| {fmt_val(m.get('recall'))} | {fmt_val(m.get('f1'))} "
            f"| {fmt_val(m.get('false_positive_rate'))} |"
        )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[OK] Đã xuất bảng Markdown: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Phân tích kết quả Ablation Study (Midterm NumPy NN).")
    parser.add_argument("--outputs-dir", type=Path, default=Path("midterm_scratch/outputs"))
    parser.add_argument("--figures-dir", type=Path, default=Path("midterm_scratch/outputs/figures"))
    parser.add_argument("--baseline-json", type=Path, default=None)
    args = parser.parse_args()

    runs = load_runs(args.outputs_dir)
    if not runs:
        raise SystemExit(f"Không tìm thấy */results.json trong {args.outputs_dir}")

    first_name = next(iter(runs))
    if not runs[first_name]["history"] or not runs[first_name]["metrics"]:
        print(
            f"[CẢNH BÁO] Chưa parse đủ history/metrics từ '{first_name}/results.json'. "
            f"Các key gốc hiện có: {list(runs[first_name]['raw'].keys())}"
        )

    args.figures_dir.mkdir(parents=True, exist_ok=True)

    plot_group_curves(
        runs,
        ["shallow_adam", "deep_adam", "shallow_bn_drop_l2_adam", "numpy_deep_adam"],
        "Ablation 1: Shallow NN vs Deep NN",
        args.figures_dir / "learning_curves_shallow_vs_deep.png",
    )
    plot_group_curves(
        runs,
        ["deep_sgd", "deep_momentum", "deep_rmsprop", "deep_adam", "deep_sgd_lr1e-2", "deep_momentum_lr1e-2"],
        "Ablation 2: So sánh 4 Optimizers",
        args.figures_dir / "learning_curves_optimizers.png",
    )
    plot_group_curves(
        runs,
        ["deep_adam", "deep_bn_adam", "deep_drop_adam", "deep_l2_adam", "numpy_deep_adam"],
        "Ablation 3: Bật/tắt BatchNorm, Dropout, L2",
        args.figures_dir / "learning_curves_regularization.png",
    )

    ranked = sorted(
        ((n, r["metrics"]) for n, r in runs.items() if r["metrics"]),
        key=lambda item: (
            float(item[1].get("f1", -1.0)),
            float(item[1].get("accuracy", -1.0)),
            -float(item[1].get("false_positive_rate", 1.0)),
        ),
        reverse=True,
    )
    if ranked:
        best_name, best_metrics = ranked[0]
        print(f"[BEST] {best_name} | metrics = {best_metrics}")
        plot_confusion_matrix(best_name, best_metrics, args.figures_dir / "confusion_matrix_best.png")

    write_summary_md(runs, args.outputs_dir / "ablation_summary.md", args.baseline_json)


if __name__ == "__main__":
    main()

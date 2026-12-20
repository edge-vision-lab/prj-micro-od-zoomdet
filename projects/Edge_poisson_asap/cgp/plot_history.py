#!/usr/bin/env python3
"""
train.py が出力した history.csv から学習曲線と活性構造の推移をプロットし，
PNG画像として保存するスクリプト．
"""

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _to_float(val: str) -> float:
    s = val.strip()
    return float(s) if s != "" else np.nan


def load_history_csv(csv_path: Path) -> Dict[str, np.ndarray]:
    """history.csv を読み込み，列名をキーとする float64 の NumPy 配列辞書を返す．"""
    if not csv_path.exists():
        raise FileNotFoundError(f"history.csv が見つかりません: {csv_path}")

    cols: Dict[str, List[float]] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"ヘッダ行が見つかりません: {csv_path}")
        for name in reader.fieldnames:
            cols[name] = []
        for row in reader:
            for name in reader.fieldnames:
                cols[name].append(_to_float(row.get(name, "")))

    if not cols or len(next(iter(cols.values()))) == 0:
        raise ValueError(f"データ行が空です: {csv_path}")

    return {k: np.asarray(v, dtype=np.float64) for k, v in cols.items()}


def extract_valid(
    x: np.ndarray, y: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """NaN を除いた (x, y) ペアを返す．"""
    mask = ~np.isnan(y)
    return x[mask], y[mask]


def build_title(csv_path: Path) -> str:
    """同階層の config.json があれば実験条件を含むタイトル文字列を生成する．"""
    cfg_path = csv_path.parent / "config.json"
    base = f"CGP-IP Training History ({csv_path.parent.name})"
    if not cfg_path.exists():
        return base

    try:
        with cfg_path.open("r", encoding="utf-8") as f:
            cfg = json.load(f)
    except Exception:
        return base

    parts = []
    ds_list = cfg.get("datasets")
    if isinstance(ds_list, list) and ds_list:
        parts.append("ds=" + "+".join(str(x) for x in ds_list))
    parts.extend(
        [
            f"mode={cfg.get('eval_mode', '?')}",
            f"alpha={cfg.get('alpha', '?')}",
            f"cap_w={cfg.get('cap_weight', '?')}",
            f"merge={cfg.get('merge_mode', '?')}",
            f"N=({cfg.get('n_front', '?')},{cfg.get('n_back', '?')})",
            f"(1+{cfg.get('lam', '?')})-ES",
        ]
    )
    return f"{base}\n" + " | ".join(parts)


def plot_history(
    data: Dict[str, np.ndarray],
    out_path: Path,
    title: str,
    x_axis: str = "generation",
    dpi: int = 150,
) -> None:
    if x_axis == "time":
        x = data["elapsed_sec"] / 60.0
        x_label = "Elapsed Time (min)"
    else:
        x = data["generation"]
        x_label = "Generation"

    has_val = "val_fitness" in data and np.any(~np.isnan(data["val_fitness"]))

    fig, axes = plt.subplots(2, 3, figsize=(16, 9), dpi=dpi)
    fig.suptitle(title, fontsize=13, fontweight="bold")

    # -----------------------------------------------------------------
    # (0, 0) Fitness
    # -----------------------------------------------------------------
    ax = axes[0, 0]
    ax.plot(x, data["train_fitness"], label="Train", color="#1f77b4", lw=1.6)
    if has_val:
        xv, yv = extract_valid(x, data["val_fitness"])
        ax.plot(
            xv, yv, label="Val", color="#ff7f0e", lw=1.6, marker="o", ms=3.5
        )
        best_i = int(np.argmax(yv))
        ax.scatter(
            [xv[best_i]],
            [yv[best_i]],
            color="#d62728",
            marker="*",
            s=110,
            zorder=5,
            label=f"Best Val ({yv[best_i]:+.4f})",
        )
    ax.axhline(0.0, color="gray", ls="--", lw=0.8, alpha=0.7)
    ax.set_title("Fitness (BoxScore - alpha * FPR)")
    ax.set_xlabel(x_label)
    ax.set_ylabel("Fitness")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8.5)

    # -----------------------------------------------------------------
    # (0, 1) Fill (Raw Fill & Box Score)
    # -----------------------------------------------------------------
    ax = axes[0, 1]
    tr_raw = data["train_raw_fill"]
    tr_box = data.get("train_box_score", tr_raw)
    show_box = np.nanmax(np.abs(tr_box - tr_raw)) > 1e-5

    ax.plot(x, tr_raw, label="Train Raw Fill", color="#1f77b4", lw=1.6)
    if show_box:
        ax.plot(
            x, tr_box, label="Train Box Score", color="#1f77b4", lw=1.2, ls="--", alpha=0.8
        )
    if has_val:
        xv, yv_raw = extract_valid(x, data["val_raw_fill"])
        ax.plot(
            xv, yv_raw, label="Val Raw Fill", color="#ff7f0e", lw=1.6, marker="o", ms=3.0
        )
        if show_box and "val_box_score" in data:
            xv_b, yv_box = extract_valid(x, data["val_box_score"])
            ax.plot(
                xv_b,
                yv_box,
                label="Val Box Score",
                color="#ff7f0e",
                lw=1.2,
                ls="--",
                alpha=0.8,
            )
    ax.set_title("Object Fill Ratio" + (" & Box Score" if show_box else ""))
    ax.set_xlabel(x_label)
    ax.set_ylabel("Ratio")
    ax.set_ylim(-0.02, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8.5)

    # -----------------------------------------------------------------
    # (0, 2) FPR (Background False Positive Rate)
    # -----------------------------------------------------------------
    ax = axes[0, 2]
    ax.plot(x, data["train_fpr"], label="Train FPR", color="#1f77b4", lw=1.6)
    if has_val:
        xv, yv = extract_valid(x, data["val_fpr"])
        ax.plot(
            xv, yv, label="Val FPR", color="#ff7f0e", lw=1.6, marker="o", ms=3.0
        )
    ax.set_title("Background FPR (Lower is Better)")
    ax.set_xlabel(x_label)
    ax.set_ylabel("FPR")
    ax.set_ylim(bottom=-0.01)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8.5)

    # -----------------------------------------------------------------
    # (1, 0) Object Recall
    # -----------------------------------------------------------------
    ax = axes[1, 0]
    ax.plot(x, data["train_obj_recall"], label="Train Recall", color="#1f77b4", lw=1.6)
    if has_val:
        xv, yv = extract_valid(x, data["val_obj_recall"])
        ax.plot(
            xv, yv, label="Val Recall", color="#ff7f0e", lw=1.6, marker="o", ms=3.0
        )
    ax.set_title("Object Recall")
    ax.set_xlabel(x_label)
    ax.set_ylabel("Recall")
    ax.set_ylim(-0.02, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8.5)

    # -----------------------------------------------------------------
    # (1, 1) Active Nodes & Used Pyramid Levels
    # -----------------------------------------------------------------
    ax = axes[1, 1]
    ax.step(
        x,
        data["active_front"],
        where="post",
        label="Active Front Nodes",
        color="#2ca02c",
        lw=1.5,
    )
    ax.step(
        x,
        data["active_back"],
        where="post",
        label="Active Back Nodes",
        color="#9467bd",
        lw=1.5,
    )
    ax.step(
        x,
        data["used_levels"],
        where="post",
        label="Used Pyramid Levels",
        color="#8c564b",
        lw=1.4,
        ls="--",
    )
    ax.set_title("Active CGP Structure")
    ax.set_xlabel(x_label)
    ax.set_ylabel("Count")
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8.5)

    # -----------------------------------------------------------------
    # (1, 2) Trade-off Trajectory: Object Recall vs FPR
    # -----------------------------------------------------------------
    ax = axes[1, 2]
    if has_val:
        mask = ~np.isnan(data["val_fpr"]) & ~np.isnan(data["val_obj_recall"])
        t_fpr = data["val_fpr"][mask]
        t_rec = data["val_obj_recall"][mask]
        t_gen = data["generation"][mask]
        traj_label = "Val"
    else:
        t_fpr = data["train_fpr"]
        t_rec = data["train_obj_recall"]
        t_gen = data["generation"]
        traj_label = "Train"

    ax.plot(t_fpr, t_rec, color="gray", lw=0.9, alpha=0.5, zorder=1)
    sc = ax.scatter(
        t_fpr, t_rec, c=t_gen, cmap="viridis", s=26, zorder=2, edgecolors="none"
    )
    cbar = fig.colorbar(sc, ax=ax, pad=0.02)
    cbar.set_label("Generation", fontsize=8.5)

    ax.set_title(f"Recall vs FPR Trajectory ({traj_label})")
    ax.set_xlabel("FPR (Lower is Better)")
    ax.set_ylabel("Object Recall (Higher is Better)")
    ax.set_xlim(left=-0.01)
    ax.set_ylim(-0.02, 1.05)
    ax.grid(True, alpha=0.3)

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=dpi)
    plt.close(fig)
    print(f"[INFO] 学習曲線を保存しました: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="train.py の history.csv から学習曲線をPNG保存する"
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("results/exp_001/history.csv"),
        help="入力 history.csv のパス",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="出力PNGパス (未指定時は history.csv と同階層に learning_curve.png を保存)",
    )
    parser.add_argument(
        "--x-axis",
        type=str,
        default="generation",
        choices=("generation", "time"),
        help="横軸の種類 (generation または time[分])",
    )
    parser.add_argument("--dpi", type=int, default=150, help="出力PNGの解像度")
    args = parser.parse_args()

    out_path = args.out if args.out is not None else args.csv.parent / "learning_curve.png"
    data = load_history_csv(args.csv)
    title = build_title(args.csv)
    plot_history(data, out_path=out_path, title=title, x_axis=args.x_axis, dpi=args.dpi)


if __name__ == "__main__":
    main()
    

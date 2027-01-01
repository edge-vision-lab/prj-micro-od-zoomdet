#!/usr/bin/env python3
"""
複数の学習済みフォルダの結果を，平均・標準偏差つきの表にまとめるスクリプト．

【まとめる時点】
  選ばれた遺伝子 : 選択用の点数が最も高かったもの（best_val_genome.json）．実際に使う遺伝子
  最終世代       : 最後の世代の親（last_genome.json）

【表の列】
  fit    : 学習時の点数（見落としの減点を使った学習では，減点した後の値）
  減点前 : fill - alpha x fpr．見落としの減点を使わない以前の学習の fit と比べるための値
           （--cap-weight 0 の学習では，以前の fit と同じ式）
  見落とし: r が --recall-th 未満（既定 0.2）の物体の割合（1 - rec）

【使い方】 projects/Edge_poisson_asap/ で実行する．まとめたいシードをまとめて1組で渡す
  python -m cgp.tools.summarize_runs <学習済みフォルダ> [<学習済みフォルダ> ...]
"""

import argparse
import json
from pathlib import Path
from statistics import mean, stdev
from typing import Dict, List, Optional

COLUMNS = ("fit", "減点前", "fill", "fpr", "見落とし")
TIME_POINTS = (("選ばれた遺伝子", "best_val_genome.json"), ("最終世代", "last_genome.json"))


def metric_values(metrics: Optional[Dict], alpha: float) -> List[float]:
    """JSON の採点結果から，表の列の順に値を取り出す．"""
    if metrics is None:
        return [float("nan")] * len(COLUMNS)
    fill, fpr = metrics["mean_raw_fill"], metrics["fpr"]
    return [metrics["fitness"], fill - alpha * fpr, fill, fpr, 1.0 - metrics["obj_recall"]]


def format_row(label: str, gen: str, values: List[float]) -> str:
    train = " ".join(f"{v:8.4f}" for v in values[:len(COLUMNS)])
    val = " ".join(f"{v:8.4f}" for v in values[len(COLUMNS):])
    return f"  {label:10s} {gen:>8s} | {train} | {val}"


def print_table(title: str, runs: List[Path], file_name: str) -> None:
    print(f"\n[{title}]  列（学習用 | 選択用）: {', '.join(COLUMNS)}")
    rows: List[List[float]] = []
    gens: List[int] = []
    for run in runs:
        path = run / file_name
        if not path.exists():
            print(f"  [WARN] ファイルがないので飛ばします: {path}")
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        alpha = payload["eval_config"]["alpha"]
        values = metric_values(payload["train_metrics"], alpha) + metric_values(payload["val_metrics"], alpha)
        seed = json.loads((run / "config.json").read_text(encoding="utf-8"))["seed"]
        island = f" 島{payload['island']}" if "island" in payload else ""
        print(format_row(f"s{seed}{island}", str(payload["generation"]), values))
        rows.append(values)
        gens.append(payload["generation"])
    if rows:
        print(format_row("平均", f"{mean(gens):.1f}", [mean(c) for c in zip(*rows)]))
    if len(rows) >= 2:   # 標準偏差は n-1 で割る（以前のまとめと同じ）
        print(format_row("標準偏差", f"{stdev(gens):.1f}", [stdev(c) for c in zip(*rows)]))


def main() -> None:
    parser = argparse.ArgumentParser(description="学習済みフォルダの結果を平均・標準偏差つきでまとめる")
    parser.add_argument("runs", type=Path, nargs="+", help="学習済みフォルダ（同じ条件のシード違い）")
    args = parser.parse_args()

    print("=" * 70)
    for run in args.runs:
        print(run)
    for title, file_name in TIME_POINTS:
        print_table(title, args.runs, file_name)


if __name__ == "__main__":
    main()
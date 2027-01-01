#!/usr/bin/env python3
"""
行き詰まった遺伝子の「周り」に，もっと良い遺伝子があるかを調べるスクリプト（学習はしない）．

【目的】
  CGP の学習が途中で良くならなくなったとき，使われている設定を何か所変えれば
  抜けられるのかを，学習をやり直さずに確かめる．

【やること】
  1. 学習済みフォルダから，最終世代の親（last_genome.json）を読む
  2. 親から「使われている設定を n か所変えた子」をたくさん作る（n = 1, 2, 3 など）
  3. 学習用の画像で採点し，親より良くなった子の割合を n ごとに比べる
  4. n ごとに最も良かった子を選択用の画像でも採点し，学習用に合わせただけでないかを見る

【子の作り方】
  学習と同じ突然変異（cgp.py の mutate, single_active=True）で，「使われている設定」が
  n か所変わるまでランダムに変異を続ける．使われていない設定も一緒に変わる．
  注意: フィルタや2値化の種類を変えると，その値も選び直される．これは1か所と数える．

【使い方】 projects/Edge_poisson_asap/ で実行する
  python -m cgp.tools.check_mutation --runs <学習済みフォルダ> [<学習済みフォルダ> ...]

【変更】
  - n か所変える処理を cgp.py の mutate(n_active=n) に移し，ここではそれを使うようにした（結果は同じ）．
  - 見落としの減点（--miss-weight）を使った学習も，学習時と同じ点数で採点する．

【出力】 <workspace>/work_dirs/CGP/check_mutation/ の下
  summary.log          画面に出た内容すべて（追記）
  <フォルダ名>.csv     採点した子の一覧（同じ中身の子は1行にまとめ，count に個数を書く）
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import multiprocessing as mp
import os
from pathlib import Path
import random
import sys
import time
from typing import Dict, List, Sequence, Tuple

from ..cgp import PyramidCGPGenome
from ..evaluator import DatasetEvaluator, EvalResult, load_datasets
from ..filters import BACK_FILTERS, FRONT_FILTERS
# 学習と同じ採点になるよう，並列採点の関数は train.py のものをそのまま使う
from ..train import DEFAULT_WORK_ROOT, _init_worker, _worker_eval_one, redirect_to_log

# 点数の差がこれ以下なら「親と同じ」とみなす（小数の計算誤差のため）
EPS = 1e-9

# 1世代で少なくとも1つ良い子が出る確率を計算する組み合わせ {n: 子の数}
GENERATION_PLANS: Tuple[Tuple[str, Dict[int, int]], ...] = (
    ("今の設定: 1か所x4", {1: 4}),
    ("1か所x12", {1: 12}),
    ("2か所x12", {2: 12}),
    ("1か所x4 + 2か所x8", {1: 4, 2: 8}),
)


# =====================================================================
# 子を作る
# =====================================================================

def active_key(genome: PyramidCGPGenome) -> Tuple:
    """
    使われている部分だけを並べたもの．これが同じ子は出力も同じなので，採点は1回で済む．
    （入力が1つのフィルタの2つ目の入力 in1 は使われないので含めない）
    """
    active_f, used_l, active_b = genome.get_active_structure()

    def node_part(nodes, positions, filters):
        return tuple(
            (i, g.func_idx, g.in0, g.in1 if filters[g.func_idx].arity == 2 else -1, g.param_idx)
            for i, g in ((p, nodes[p]) for p in positions)
        )

    return (
        node_part(genome.front_nodes, active_f, FRONT_FILTERS),
        # どの層も使わない場合は，前段の出力の選び方も結果に影響しない
        genome.front_out_idx if used_l else -1,
        tuple(
            (lv, genome.bin_genes[lv].method_idx, genome.bin_genes[lv].param_idx)
            for lv in sorted(used_l)
        ),
        node_part(genome.back_nodes, active_b, BACK_FILTERS),
        genome.back_out_idx,
    )


def make_children(
    parent: PyramidCGPGenome, rng: random.Random, n_active: int, num_children: int
) -> Tuple[List[PyramidCGPGenome], List[int]]:
    """
    子を num_children 個作り，中身が同じものをまとめる．
    Returns: (中身の違う子の一覧, それぞれの個数)
    """
    unique: Dict[Tuple, int] = {}      # 中身 -> 一覧での番号
    children: List[PyramidCGPGenome] = []
    counts: List[int] = []
    for _ in range(num_children):
        child = parent.mutate(rng, single_active=True, n_active=n_active)
        key = active_key(child)
        if key in unique:
            counts[unique[key]] += 1
        else:
            unique[key] = len(children)
            children.append(child)
            counts.append(1)
    return children, counts


# =====================================================================
# 結果をまとめる
# =====================================================================

def summarize_children(
    parent_fit: float, results: Sequence[EvalResult], counts: Sequence[int]
) -> Dict[str, float]:
    """親より良い・同じ・悪い子の割合と，最も良い子の番号を返す．"""
    total = sum(counts)
    better = sum(c for r, c in zip(results, counts) if r.fitness > parent_fit + EPS)
    equal = sum(c for r, c in zip(results, counts) if abs(r.fitness - parent_fit) <= EPS)
    return {
        "total": total,
        "unique": len(counts),
        "num_better": better,
        "unique_better": sum(1 for r in results if r.fitness > parent_fit + EPS),
        "better": better / total,
        "equal": equal / total,
        "worse": (total - better - equal) / total,
        "best_idx": max(range(len(results)), key=lambda i: results[i].fitness),
    }


def format_result(res: EvalResult) -> str:
    return (
        f"fit={res.fitness:+.4f} (fill={res.mean_raw_fill:.3f}, "
        f"fpr={res.fpr:.3f}, rec={res.obj_recall:.3f})"
    )


def print_generation_plans(better_rate: Dict[int, float]) -> None:
    """1世代で少なくとも1つ「親より良い子」が出る確率を，子の分け方ごとに表示する．"""
    print("  1世代で，親より良い子が1つ以上出る確率（上の割合から計算）")
    for label, plan in GENERATION_PLANS:
        if not all(n in better_rate for n in plan):
            continue   # 調べていない n を使う組み合わせは飛ばす
        prob_none = 1.0
        for n, num in plan.items():
            prob_none *= (1.0 - better_rate[n]) ** num
        print(f"    {label:22s}: {1.0 - prob_none:8.3%}")


def write_csv(path: Path, rows: List[Dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


# =====================================================================
# 1つの学習済みフォルダを調べる
# =====================================================================

def load_run(run_dir: Path, genome_name: str) -> Tuple[PyramidCGPGenome, Dict, Dict]:
    """学習済みフォルダから，遺伝子・その JSON・学習時の設定を読む．"""
    payload = json.loads((run_dir / genome_name).read_text(encoding="utf-8"))
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    return PyramidCGPGenome.from_dict(payload["genome"]), payload, config


def evaluate_children(
    executor: ProcessPoolExecutor, genomes: Sequence[PyramidCGPGenome]
) -> List[EvalResult]:
    """学習用の画像で，まとめて並列に採点する．"""
    return list(executor.map(_worker_eval_one, [(g, None) for g in genomes], chunksize=4))


def check_run(run_dir: Path, args: argparse.Namespace, out_dir: Path) -> None:
    parent, payload, config = load_run(run_dir, args.genome)
    train_specs = [(name, Path(p)) for name, p in config["train_dirs"].items()]
    val_specs = [(name, Path(p)) for name, p in config["val_dirs"].items()]
    # 点数の計算に使う設定は，学習時の config.json に合わせる
    eval_args = {
        "alpha": config["alpha"],
        "cap_ratio": config["cap_ratio"],
        "cap_weight": config["cap_weight"],
        "recall_th": config["recall_th"],
        "balance_datasets": config["balance_datasets"],
        "miss_weight": config.get("miss_weight", 0.0),   # 以前の学習の config には無いので0とする
    }

    print("-" * 70)
    print(f"[{run_dir.name}] {args.genome}（{payload['generation']}世代）")
    print(f"  学習用: {', '.join(str(p) for _, p in train_specs)}")

    # 選択用の画像は，親と「最も良い子」だけを採点するので，親プロセスで読む
    val_eval = None
    if val_specs:
        val_eval = DatasetEvaluator(
            load_datasets(val_specs, num_levels=config["num_levels"], max_samples=config["max_val"]),
            strict_noise_check=False,
            **eval_args,
        )

    rows: List[Dict] = []
    better_rate: Dict[int, float] = {}
    t0 = time.perf_counter()
    with ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=mp.get_context("spawn"),   # train.py の既定と同じ起動方式
        initializer=_init_worker,
        initargs=(
            train_specs, config["num_levels"], config["max_train"], eval_args["alpha"],
            eval_args["cap_ratio"], eval_args["cap_weight"], eval_args["recall_th"],
            eval_args["balance_datasets"], None, eval_args["miss_weight"],
        ),
    ) as executor:
        parent_res = evaluate_children(executor, [parent])[0]
        print(f"  親  学習用: {format_result(parent_res)}")
        if val_eval is not None:
            print(f"      選択用: {format_result(val_eval.evaluate_genome(parent))}")

        # 学習時の記録と点数が違えば，画像か設定が学習時と違うので知らせる
        recorded = (payload.get("train_metrics") or {}).get("fitness")
        if recorded is not None and abs(recorded - parent_res.fitness) > 1e-6:
            print(f"  [WARN] 学習時の記録 {recorded:+.4f} と点数が違います．画像が変わっていないか確認してください．")

        for n in args.n_active:
            # n ごとに乱数を分け，調べる n の組み合わせを変えても同じ子ができるようにする
            rng = random.Random(f"{args.seed}-{n}")
            children, counts = make_children(parent, rng, n, args.num_children)
            results = evaluate_children(executor, children)
            s = summarize_children(parent_res.fitness, results, counts)
            better_rate[n] = s["better"]
            best = results[s["best_idx"]]

            print(f"  {n}か所: 子 {s['total']}個（中身の違う子 {s['unique']}個）")
            print(
                f"      親より良い {s['better']:.3%}（{s['num_better']}個，中身の違うもの {s['unique_better']}個） / "
                f"同じ {s['equal']:.1%} / 悪い {s['worse']:.1%}"
            )
            print(f"      最も良い子  学習用: {format_result(best)}  親との差 {best.fitness - parent_res.fitness:+.4f}")
            if val_eval is not None:
                best_val = val_eval.evaluate_genome(children[s["best_idx"]])
                print(f"                  選択用: {format_result(best_val)}")

            rows.extend(
                {
                    "n_active": n, "count": c, "fitness": f"{r.fitness:.6f}",
                    "diff_from_parent": f"{r.fitness - parent_res.fitness:+.6f}",
                    "fill": f"{r.mean_raw_fill:.6f}", "fpr": f"{r.fpr:.6f}",
                    "rec": f"{r.obj_recall:.6f}",
                }
                for r, c in zip(results, counts)
            )

    print_generation_plans(better_rate)
    # 別の場所にある同じ名前のフォルダの結果と混ざらないよう，親フォルダ名も付ける
    csv_path = out_dir / f"{run_dir.parent.name}_{run_dir.name}.csv"
    write_csv(csv_path, rows)
    print(f"  子の一覧: {csv_path}（{time.perf_counter() - t0:.0f}秒）")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="行き詰まった遺伝子から n か所変えた子を作り，親より良くなる割合を調べる"
    )
    parser.add_argument("--runs", type=Path, nargs="+", required=True, help="学習済みフォルダ（複数可）")
    parser.add_argument(
        "--genome", default="last_genome.json",
        help="調べる遺伝子のファイル名（既定は最終世代の親．行き詰まった状態を見るため）",
    )
    parser.add_argument("--n-active", type=int, nargs="+", default=[1, 2, 3], help="変える設定の数")
    parser.add_argument("--num-children", type=int, default=3000, help="n ごとに作る子の数")
    parser.add_argument("--workers", type=int, default=12, help="並列に採点する数")
    parser.add_argument("--seed", type=int, default=0, help="子を作るときの乱数シード")
    parser.add_argument(
        "--out-dir", type=Path, default=DEFAULT_WORK_ROOT / "check_mutation", help="出力先"
    )
    args = parser.parse_args()
    if min(args.n_active) < 1 or args.num_children < 1:
        parser.error("--n-active と --num-children は1以上にしてください．")
    args.n_active = sorted(set(args.n_active))
    args.workers = max(1, min(args.workers, os.cpu_count() or 1))

    # 途中で止まらないよう，必要なファイルがそろっているかを先に確かめる
    for run_dir in args.runs:
        for name in (args.genome, "config.json"):
            if not (run_dir / name).exists():
                parser.error(f"ファイルがありません: {run_dir / name}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    redirect_to_log(args.out_dir / "summary.log")   # 画面の内容をログにも残す
    print("=" * 70)
    print(f"開始: {time.strftime('%Y-%m-%d %H:%M:%S')}（コンテナの時刻．UTC）")
    print(f"コマンド: python -m cgp.tools.check_mutation {' '.join(sys.argv[1:])}")
    for run_dir in args.runs:
        check_run(run_dir.resolve(), args, args.out_dir)
    print(f"まとめ: {args.out_dir / 'summary.log'}")


if __name__ == "__main__":
    main()
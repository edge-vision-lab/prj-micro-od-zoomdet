#!/usr/bin/env python3
"""
ピラミッドCGP-IPの学習スクリプト ((1+lambda)-ES, ProcessPoolExecutor並列評価対応)．
1個以上のデータセット選択 (--datasets または --train-dir/--val-dir)，
データセット等重み平均 (デフォルト有効)，CSVログ，定期的なVal評価，最良遺伝子のJSON保存を行う．

【変更（パッケージ化）】
  projects/Edge_poisson_asap/cgp/train.py に置き，cgp, evaluator を相対 import に変更した．
  projects/Edge_poisson_asap/ で `python -m cgp.train ...` として実行する
  （mmdet の tools/train.py とは別物）．

【変更（出力先）】
  --out-dir を指定しなければ <workspace>/work_dirs/CGP/<日時>_<設定> に保存する
  （make_out_dir_name を参照．日時はコンテナの時刻 = UTC）．保存先の親は --work-root で変えられる．

【変更（学習ログ）】
  画面に出す内容（print・警告・エラー）を {out-dir}/train.log にも書く（追記）．
  並列評価のワーカー側の表示（画像の読み込み警告など）も同じファイルに書く．

【注意（Val の意味）】
  prepare_data.py の変更により，SeaDronesSee / HERIDAL の val/ は「公式 train から学習用と
  重ならないよう取った選択用」．ここでの Val 評価・best_val_genome はその選択用での値で，
  検出器の評価に使う公式 val / test は使っていない．

使い方の例（projects/Edge_poisson_asap/ で実行）:
  python -m cgp.train --datasets SeaDronesSee --generations 2000 --lam 4
  （前処理済みデータは既定で <workspace>/data_ann/CGP/<dataset>/{train,val} を読む）
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import csv
from dataclasses import asdict
import json
import multiprocessing as mp
import os
from pathlib import Path
import random
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import cv2

# 変更: 同じパッケージ内のファイルを相対 import する
from .cgp import PyramidCGPGenome
from .evaluator import (
    DatasetEvaluator,
    EvalResult,
    load_datasets,
    resolve_split_dirs,
)


# 変更: 既定の入出力先を workspace からの位置で決める
#   このファイルは <workspace>/projects/Edge_poisson_asap/cgp/train.py にある前提
#   parents[0]=cgp, [1]=Edge_poisson_asap, [2]=projects, [3]=workspace
WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PROCESSED_ROOT = WORKSPACE_ROOT / "data_ann" / "CGP"   # prepare_data.py の既定出力先
DEFAULT_WORK_ROOT = WORKSPACE_ROOT / "work_dirs" / "CGP"

# 学習ログのファイル名（out-dir の直下に置く）
LOG_NAME = "train.log"


# =====================================================================
# （変更: 追加）学習ログ（make_deformed_dataset.py と同じ仕組み）
# =====================================================================

class Tee:
    """
    書き込まれた文字列を，元の出力先（画面）とログファイルの両方に書くもの．
    sys.stdout / sys.stderr をこれに差し替えると，print も警告もエラー表示もログに残る．
    """

    def __init__(self, stream, log_file):
        self.stream = stream        # 元の出力先（sys.stdout または sys.stderr）
        self.log_file = log_file    # 開いたログファイル（stdout と stderr で共有）

    def write(self, text):
        self.stream.write(text)
        self.log_file.write(text)
        self.log_file.flush()       # 途中で止まっても，そこまでの内容が残るようにすぐ書き出す

    def flush(self):
        self.stream.flush()
        self.log_file.flush()


def redirect_to_log(log_path: Path) -> None:
    """画面への出力を log_path にも書くようにする（追記モード．プログラム終了まで開いたまま）．"""
    log_file = open(log_path, "a", encoding="utf-8")
    sys.stdout = Tee(sys.stdout, log_file)
    sys.stderr = Tee(sys.stderr, log_file)


def start_log(out_dir: Path) -> Path:
    """
    {out_dir}/train.log へのログを始め，区切りとして日時と実行したコマンドを書く．
    Returns: ログファイルのパス
    """
    log_path = out_dir / LOG_NAME
    redirect_to_log(log_path)
    print("=" * 70)
    print(f"開始: {time.strftime('%Y-%m-%d %H:%M:%S')}（コンテナの時刻．UTC）")
    print(f"コマンド: python -m cgp.train {' '.join(sys.argv[1:])}")
    return log_path


def make_out_dir_name(args: argparse.Namespace) -> str:
    """
    （変更: 追加）--out-dir 未指定時の保存先の名前 "<日時>_<設定>" を作る．
    日時を先頭にして名前順 = 実行順にし，主な設定（データセット・統合モード・alpha・
    cap_weight・seed）を後ろに付けて，フォルダ名だけで条件がわかるようにする．
    """
    stamp = time.strftime("%Y%m%d_%H%M%S")   # コンテナの時刻（UTC）
    ds = "+".join(dict.fromkeys(args.datasets)) if args.datasets else "custom"
    return (
        f"{stamp}_{ds}_{args.merge_mode}"
        f"_a{args.alpha:g}_cw{args.cap_weight:g}_s{args.seed}"
    )


# =====================================================================
# ワーカープロセス用グローバル状態・関数 (spawn 互換のためトップレベル定義)
# =====================================================================

_WORKER_EVAL: Optional[DatasetEvaluator] = None


def _init_worker(
    train_specs: List[Tuple[str, Path]],
    num_levels: int,
    max_samples: Optional[int],
    alpha: float,
    cap_ratio: float,
    cap_weight: float,
    recall_th: float,
    balance_datasets: bool,
    log_path: Optional[Path] = None,
) -> None:
    """各ワーカー起動時に1回だけ呼ばれ，データセットをキャッシュする．"""
    global _WORKER_EVAL
    # 変更: ワーカー側の表示（読み込みの警告など）も親と同じログファイルに書く
    if log_path is not None:
        redirect_to_log(log_path)
    # OpenCV内部スレッドとプロセス並列の競合を防ぐ
    cv2.setNumThreads(1)
    samples = load_datasets(
        train_specs, num_levels=num_levels, max_samples=max_samples
    )
    _WORKER_EVAL = DatasetEvaluator(
        samples,
        alpha=alpha,
        cap_ratio=cap_ratio,
        cap_weight=cap_weight,
        recall_th=recall_th,
        strict_noise_check=False,
        balance_datasets=balance_datasets,
    )


def _worker_get_meta() -> Tuple[int, str, float, Dict[str, List[int]]]:
    """ワーカー側で読み込んだデータセットのメタ情報を返す．"""
    assert _WORKER_EVAL is not None
    return (
        len(_WORKER_EVAL.samples),
        _WORKER_EVAL.mode_name,
        _WORKER_EVAL.min_safe_alpha,
        _WORKER_EVAL.dataset_sample_indices,
    )


def _worker_eval_one(
    task: Tuple[PyramidCGPGenome, Optional[Sequence[int]]]
) -> EvalResult:
    """1個体をワーカー上のキャッシュ済みデータセットで評価する．"""
    assert _WORKER_EVAL is not None
    genome, sample_indices = task
    return _WORKER_EVAL.evaluate_genome(genome, sample_indices)


def _worker_eval_one_detailed(
    task: Tuple[PyramidCGPGenome, Optional[Sequence[int]]]
) -> Tuple[EvalResult, Dict[str, EvalResult]]:
    """1個体を評価し，全体およびデータセット別スコアを返す．"""
    assert _WORKER_EVAL is not None
    genome, sample_indices = task
    return _WORKER_EVAL.evaluate_genome_detailed(genome, sample_indices)


# =====================================================================
# ユーティリティ
# =====================================================================

def _sample_stratified_batch(
    dataset_sample_indices: Dict[str, List[int]],
    batch_size: int,
    rng: random.Random,
) -> List[int]:
    """複数データセット時に各データセットから均等にミニバッチを抽出する．"""
    ds_names = list(dataset_sample_indices.keys())
    if len(ds_names) == 1:
        return rng.sample(dataset_sample_indices[ds_names[0]], batch_size)

    # 均等割当を計算し，不足があれば他データセットから補填
    n_ds = len(ds_names)
    order = ds_names[:]
    rng.shuffle(order)

    chosen: List[int] = []
    remaining_pool: List[int] = []
    base = batch_size // n_ds
    rem = batch_size % n_ds

    for i, ds in enumerate(order):
        pool = dataset_sample_indices[ds]
        quota = base + (1 if i < rem else 0)
        take = min(quota, len(pool))
        picked = rng.sample(pool, take)
        chosen.extend(picked)
        if take < len(pool):
            picked_set = set(picked)
            remaining_pool.extend(idx for idx in pool if idx not in picked_set)

    shortfall = batch_size - len(chosen)
    if shortfall > 0 and remaining_pool:
        chosen.extend(rng.sample(remaining_pool, min(shortfall, len(remaining_pool))))

    return chosen


def save_genome_json(
    path: Path,
    genome: PyramidCGPGenome,
    generation: int,
    eval_config: Dict,
    train_res: Optional[EvalResult] = None,
    val_res: Optional[EvalResult] = None,
    train_per_dataset: Optional[Dict[str, EvalResult]] = None,
    val_per_dataset: Optional[Dict[str, EvalResult]] = None,
) -> None:
    payload: Dict = {
        "generation": generation,
        "eval_config": eval_config,
        "train_metrics": asdict(train_res) if train_res is not None else None,
        "val_metrics": asdict(val_res) if val_res is not None else None,
        "genome": genome.to_dict(),
    }
    if train_per_dataset is not None:
        payload["train_per_dataset"] = {
            k: asdict(v) for k, v in train_per_dataset.items()
        }
    if val_per_dataset is not None:
        payload["val_per_dataset"] = {
            k: asdict(v) for k, v in val_per_dataset.items()
        }
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def _format_per_dataset_summary(
    label: str, per_ds: Dict[str, EvalResult]
) -> str:
    lines = [f"=== {label} データセット別スコア ==="]
    for ds_name, r in per_ds.items():
        lines.append(
            f"  {ds_name:14s}: fit={r.fitness:+.4f} "
            f"(box={r.mean_box_score:.4f}, fill={r.mean_raw_fill:.4f}, "
            f"fpr={r.fpr:.4f}, rec={r.obj_recall:.4f}, objs={r.num_objects})"
        )
    return "\n".join(lines)


def _serialize_arg_value(val):
    if isinstance(val, Path):
        return str(val)
    if isinstance(val, list):
        return [_serialize_arg_value(x) for x in val]
    return val


def _load_preprocess_meta(
    train_specs: Sequence[Tuple[str, Path]]
) -> Dict:
    """各データセットの meta.json があれば読み込み，共通リサイズ設定をまとめる．"""
    per_ds: Dict[str, Dict] = {}
    max_sides = set()
    divisors = set()
    for ds_name, sp_dir in train_specs:
        meta_path = sp_dir.parent / "meta.json"
        if not meta_path.exists():
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        per_ds[ds_name] = meta
        if "max_side" in meta:
            max_sides.add(int(meta["max_side"]))
        if "size_divisor" in meta:
            divisors.add(int(meta["size_divisor"]))

    summary: Dict = {"per_dataset": per_ds}
    if len(max_sides) == 1:
        summary["max_side"] = next(iter(max_sides))
    if len(divisors) == 1:
        summary["size_divisor"] = next(iter(divisors))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="ピラミッドCGP-IPを (1+lambda)-ES で学習する (複数データセット・並列評価対応)"
    )
    # データセット・入出力
    parser.add_argument(
        "--datasets",
        type=str,
        nargs="+",
        default=None,
        help="使用するデータセット名を1個以上指定 (例: --datasets VisDrone2019 SeaDronesSee HERIDAL)",
    )
    parser.add_argument(
        "--processed-root",
        type=Path,
        default=DEFAULT_PROCESSED_ROOT,   # 変更: 既定を <workspace>/data_ann/CGP に
        help="--datasets 指定時の前処理済みデータルート (<root>/<dataset>/{train,val})",
    )
    parser.add_argument(
        "--train-dir",
        type=Path,
        nargs="+",
        default=None,
        help="--datasets 未指定時に使用する学習データディレクトリ (複数指定可．デフォルト: data/processed/train)",
    )
    parser.add_argument(
        "--val-dir",
        type=Path,
        nargs="+",
        default=None,
        help="--datasets 未指定時に使用する検証データディレクトリ (複数指定可．デフォルト: data/processed/val)",
    )
    # 変更: 未指定なら <work-root>/<日時>_<設定> に保存する（make_out_dir_name）
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="出力先．未指定なら <work-root>/<日時>_<設定>",
    )
    parser.add_argument(
        "--work-root",
        type=Path,
        default=DEFAULT_WORK_ROOT,
        help="--out-dir 未指定時の保存先の親 (既定: <workspace>/work_dirs/CGP)",
    )
    parser.add_argument(
        "--max-train",
        type=int,
        default=None,
        help="学習サンプル上限 (複数データセット時は均等配分)",
    )
    parser.add_argument(
        "--max-val",
        type=int,
        default=None,
        help="検証サンプル上限 (複数データセット時は均等配分)",
    )

    # CGP構造
    parser.add_argument("--n-front", type=int, default=12, help="前段DAGのノード数")
    parser.add_argument("--n-back", type=int, default=8, help="後段DAGのノード数")
    parser.add_argument("--num-levels", type=int, default=3, help="ピラミッド層数")
    parser.add_argument(
        "--merge-mode",
        type=str,
        default="learned",
        choices=("learned", "or", "majority"),
        help="各層2値画像の統合モード",
    )

    # 進化計算 ((1+lambda)-ES)
    parser.add_argument("--generations", type=int, default=2000, help="総世代数")
    parser.add_argument("--lam", type=int, default=4, help="1世代あたりの子個体数")
    parser.add_argument(
        "--init-pop", type=int, default=20, help="第0世代の初期探索個体数"
    )
    parser.add_argument(
        "--mutation-mode",
        type=str,
        default="sam",
        choices=("sam", "prob"),
        help="sam: Single Active Mutation / prob: 確率的突然変異",
    )
    parser.add_argument(
        "--mutation-rate",
        type=float,
        default=0.08,
        help="mutation-mode=prob 時の各遺伝子座の変異確率",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=0,
        help="0なら全学習画像で評価．正数ならミニバッチ評価を行う",
    )
    parser.add_argument(
        "--batch-refresh",
        type=int,
        default=5,
        help="ミニバッチ使用時にバッチを入れ替える世代間隔",
    )

    # 並列化設定
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="並列ワーカー数 (0: min(lam, CPUコア数) を自動設定 / 1: 逐次実行)",
    )
    parser.add_argument(
        "--mp-start-method",
        type=str,
        default="spawn",
        choices=("spawn", "forkserver", "fork"),
        help="multiprocessing起動方式 (OpenCV安全のため spawn 推奨)",
    )

    # 評価関数パラメータ
    parser.add_argument("--alpha", type=float, default=1.2, help="FPRペナルティ係数")
    parser.add_argument("--cap-ratio", type=float, default=0.5, help="キャップ閾値 T")
    parser.add_argument(
        "--cap-weight",
        type=float,
        default=0.0,
        help="0.0: 線形 / 0<w<1: ソフトキャップ / 1.0: ハードキャップ",
    )
    parser.add_argument(
        "--recall-th", type=float, default=0.2, help="物体検出成功とみなす占有率閾値"
    )
    parser.add_argument(
        "--allow-unsafe-alpha",
        action="store_true",
        help="ランダムノイズ耐性チェックの例外送出を警告へ緩和する",
    )
    parser.add_argument(
        "--no-balance-datasets",
        action="store_true",
        help="複数データセット時のデータセット等重み平均を無効化し，全物体合算のMicro平均を使う",
    )

    # ログ・評価間隔・シード
    parser.add_argument("--val-interval", type=int, default=50, help="Val評価の世代間隔")
    parser.add_argument("--log-interval", type=int, default=20, help="標準出力の世代間隔")
    parser.add_argument("--seed", type=int, default=42, help="乱数シード")
    args = parser.parse_args()

    # 変更: 出力先を決めてすぐログを始める（以降の表示・エラーがすべて train.log に残る）
    if args.out_dir is None:
        args.out_dir = args.work_root / make_out_dir_name(args)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_path = start_log(args.out_dir)
    print(f"[INFO] 出力先: {args.out_dir}")

    balance_datasets = not args.no_balance_datasets

    # 起動前に評価パラメータを事前検証 (ワーカー起動前のフェイルファスト)
    if args.cap_ratio <= 0.0 or args.cap_ratio > 1.0:
        raise ValueError("cap_ratio は (0.0, 1.0] の範囲で指定してください．")
    if args.cap_weight < 0.0 or args.cap_weight > 1.0:
        raise ValueError("cap_weight は [0.0, 1.0] の範囲で指定してください．")
    if args.alpha < 0.0:
        raise ValueError("alpha は 0 以上で指定してください．")

    min_safe_alpha = DatasetEvaluator.compute_min_safe_alpha(
        args.cap_ratio, args.cap_weight
    )
    if args.alpha < min_safe_alpha - 1e-9:
        msg = (
            f"alpha={args.alpha:.4f} はランダムノイズ耐性の下限 "
            f"min_safe_alpha={min_safe_alpha:.4f} "
            f"(cap_weight={args.cap_weight}, cap_ratio={args.cap_ratio}) "
            f"を下回っています．ノイズ出力が全黒(0.0)より高スコアになる恐れがあります．"
        )
        if not args.allow_unsafe_alpha:
            raise ValueError(msg)
        print(f"[WARN] {msg}")

    # 学習・検証データセットパスの解決
    train_specs = resolve_split_dirs(
        processed_root=args.processed_root,
        datasets=args.datasets,
        split="train",
        explicit_dirs=args.train_dir,
        default_dir=Path("data/processed/train"),
    )
    for ds_name, sp_dir in train_specs:
        if not (sp_dir / "bboxes.json").exists():
            raise FileNotFoundError(
                f"学習データが見つかりません ({ds_name}): {sp_dir / 'bboxes.json'}\n"
                f"先に prepare_data.py を実行してください．"
            )

    raw_val_specs = resolve_split_dirs(
        processed_root=args.processed_root,
        datasets=args.datasets,
        split="val",
        explicit_dirs=args.val_dir,
        default_dir=Path("data/processed/val"),
    )
    val_specs: List[Tuple[str, Path]] = []
    for ds_name, sp_dir in raw_val_specs:
        if (sp_dir / "bboxes.json").exists():
            val_specs.append((ds_name, sp_dir))
        else:
            print(f"[WARN] 検証データが見つからないためスキップします ({ds_name}): {sp_dir}")

    # ワーカー数の決定 (世代ループの並列度は最大 lam のため無駄なメモリ消費を抑える)
    cpu_cnt = os.cpu_count() or 1
    if args.workers <= 0:
        num_workers = min(max(args.lam, 1), cpu_cnt)
    else:
        num_workers = args.workers
        if num_workers > args.lam:
            print(
                f"[INFO] --workers={num_workers} が --lam={args.lam} を超えているため，"
                f"ワーカー数を {args.lam} に制限します (並列度を上げる場合は --lam も増やしてください)．"
            )
            num_workers = max(args.lam, 1)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    # 検証データは親プロセスのみで保持 (Val評価は val_interval ごとに1個体のみ)
    val_eval: Optional[DatasetEvaluator] = None
    if val_specs:
        print(
            "[INFO] 検証データを読み込み中: "
            + ", ".join(f"{name}({p})" for name, p in val_specs)
        )
        val_samples = load_datasets(
            val_specs, num_levels=args.num_levels, max_samples=args.max_val
        )
        val_eval = DatasetEvaluator(
            val_samples,
            alpha=args.alpha,
            cap_ratio=args.cap_ratio,
            cap_weight=args.cap_weight,
            recall_th=args.recall_th,
            strict_noise_check=not args.allow_unsafe_alpha,
            balance_datasets=balance_datasets,
        )
    else:
        print("[WARN] 利用可能な検証データが見つからないためVal評価をスキップします．")

    with ExitStack() as stack:
        executor: Optional[ProcessPoolExecutor] = None
        local_train_eval: Optional[DatasetEvaluator] = None

        train_desc = ", ".join(f"{name}({p})" for name, p in train_specs)
        if num_workers > 1:
            print(
                f"[INFO] ワーカープールを起動中: workers={num_workers}, "
                f"method={args.mp_start_method}, train=[{train_desc}]"
            )
            mp_ctx = mp.get_context(args.mp_start_method)
            executor = stack.enter_context(
                ProcessPoolExecutor(
                    max_workers=num_workers,
                    mp_context=mp_ctx,
                    initializer=_init_worker,
                    initargs=(
                        train_specs,
                        args.num_levels,
                        args.max_train,
                        args.alpha,
                        args.cap_ratio,
                        args.cap_weight,
                        args.recall_th,
                        balance_datasets,
                        log_path,   # 変更: ワーカーも同じログに書く
                    ),
                )
            )
            # 全ワーカーの初期化完了とデータセット件数を確認
            meta_futs = [executor.submit(_worker_get_meta) for _ in range(num_workers)]
            (
                num_train_samples,
                eval_mode,
                min_safe_alpha,
                train_ds_indices,
            ) = meta_futs[0].result()
            for fut in meta_futs[1:]:
                fut.result()
        else:
            print(f"[INFO] 逐次モード (workers=1) で学習データを読み込み中: [{train_desc}]")
            train_samples = load_datasets(
                train_specs, num_levels=args.num_levels, max_samples=args.max_train
            )
            local_train_eval = DatasetEvaluator(
                train_samples,
                alpha=args.alpha,
                cap_ratio=args.cap_ratio,
                cap_weight=args.cap_weight,
                recall_th=args.recall_th,
                strict_noise_check=not args.allow_unsafe_alpha,
                balance_datasets=balance_datasets,
            )
            num_train_samples = len(train_samples)
            eval_mode = local_train_eval.mode_name
            min_safe_alpha = local_train_eval.min_safe_alpha
            train_ds_indices = local_train_eval.dataset_sample_indices

        def eval_train_genomes(
            genomes: Sequence[PyramidCGPGenome],
            batch_indices: Optional[Sequence[int]],
        ) -> List[EvalResult]:
            if executor is not None:
                if len(genomes) == 1:
                    return [
                        executor.submit(
                            _worker_eval_one, (genomes[0], batch_indices)
                        ).result()
                    ]
                tasks = [(g, batch_indices) for g in genomes]
                return list(executor.map(_worker_eval_one, tasks))
            assert local_train_eval is not None
            return [
                local_train_eval.evaluate_genome(g, batch_indices) for g in genomes
            ]

        def eval_train_detailed(
            genome: PyramidCGPGenome,
            batch_indices: Optional[Sequence[int]] = None,
        ) -> Tuple[EvalResult, Dict[str, EvalResult]]:
            if executor is not None:
                return executor.submit(
                    _worker_eval_one_detailed, (genome, batch_indices)
                ).result()
            assert local_train_eval is not None
            return local_train_eval.evaluate_genome_detailed(genome, batch_indices)

        active_dataset_names = list(train_ds_indices.keys())
        agg_mode = (
            "dataset_balanced"
            if (balance_datasets and len(active_dataset_names) > 1)
            else "micro"
        )
        preprocess_meta = _load_preprocess_meta(train_specs)

        eval_config = {
            "alpha": args.alpha,
            "cap_ratio": args.cap_ratio,
            "cap_weight": args.cap_weight,
            "recall_th": args.recall_th,
            "mode": eval_mode,
            "min_safe_alpha": min_safe_alpha,
            "balance_datasets": balance_datasets,
            "aggregation": agg_mode,
            "datasets": active_dataset_names,
        }
        if "max_side" in preprocess_meta:
            eval_config["max_side"] = preprocess_meta["max_side"]
        if "size_divisor" in preprocess_meta:
            eval_config["size_divisor"] = preprocess_meta["size_divisor"]

        config_to_save = {
            k: _serialize_arg_value(v) for k, v in vars(args).items()
        }
        config_to_save["datasets"] = active_dataset_names
        config_to_save["train_dirs"] = {name: str(p) for name, p in train_specs}
        config_to_save["val_dirs"] = {name: str(p) for name, p in val_specs}
        config_to_save["preprocess_meta"] = preprocess_meta
        config_to_save["balance_datasets"] = balance_datasets
        config_to_save["aggregation"] = agg_mode
        config_to_save["effective_workers"] = num_workers
        config_to_save["eval_mode"] = eval_mode
        config_to_save["num_train_samples"] = num_train_samples
        config_to_save["train_samples_per_dataset"] = {
            k: len(v) for k, v in train_ds_indices.items()
        }
        config_to_save["num_val_samples"] = len(val_eval.samples) if val_eval else 0
        config_to_save["val_samples_per_dataset"] = (
            {k: len(v) for k, v in val_eval.dataset_sample_indices.items()}
            if val_eval
            else {}
        )
        with (args.out_dir / "config.json").open("w", encoding="utf-8") as f:
            json.dump(config_to_save, f, indent=2, ensure_ascii=False)

        use_minibatch = args.batch_size > 0 and args.batch_size < num_train_samples
        cur_batch: Optional[List[int]] = (
            _sample_stratified_batch(train_ds_indices, args.batch_size, rng)
            if use_minibatch
            else None
        )

        train_counts_str = ", ".join(
            f"{k}:{len(v)}" for k, v in train_ds_indices.items()
        )
        val_counts_str = (
            ", ".join(
                f"{k}:{len(v)}" for k, v in val_eval.dataset_sample_indices.items()
            )
            if val_eval
            else "0"
        )
        print(
            f"[INFO] 学習開始: datasets={active_dataset_names} (agg={agg_mode})\n"
            f"       train={num_train_samples}枚 [{train_counts_str}], "
            f"val={len(val_eval.samples) if val_eval else 0}枚 [{val_counts_str}]\n"
            f"       mode={eval_mode}, alpha={args.alpha} (min_safe={min_safe_alpha:.2f}), "
            f"(1+{args.lam})-ES, workers={num_workers}, gens={args.generations}"
        )

        t0 = time.perf_counter()

        # 2. 第0世代の初期個体生成 (並列評価)
        init_cands = [
            PyramidCGPGenome(
                n_front=args.n_front,
                n_back=args.n_back,
                num_levels=args.num_levels,
                merge_mode=args.merge_mode,
                rng=rng,
            )
            for _ in range(max(1, args.init_pop))
        ]
        init_results = eval_train_genomes(init_cands, cur_batch)

        parent = init_cands[0]
        parent_res = init_results[0]
        for cand, res in zip(init_cands[1:], init_results[1:]):
            if res.fitness > parent_res.fitness:
                parent = cand
                parent_res = res

        best_train_fitness = parent_res.fitness
        best_train_genome = parent.copy()
        best_val_fitness = -float("inf")
        best_val_genome: Optional[PyramidCGPGenome] = None

        csv_path = args.out_dir / "history.csv"
        csv_fields = [
            "generation",
            "elapsed_sec",
            "train_fitness",
            "train_box_score",
            "train_raw_fill",
            "train_fpr",
            "train_obj_recall",
            "val_fitness",
            "val_box_score",
            "val_raw_fill",
            "val_fpr",
            "val_obj_recall",
            "active_front",
            "used_levels",
            "active_back",
        ]

        single_active = args.mutation_mode == "sam"

        with csv_path.open("w", newline="", encoding="utf-8") as csv_f:
            writer = csv.DictWriter(csv_f, fieldnames=csv_fields)
            writer.writeheader()

            def log_and_checkpoint(gen: int, do_val: bool, do_print: bool) -> None:
                nonlocal best_val_fitness, best_val_genome
                elapsed = time.perf_counter() - t0
                af, ul, ab = parent.get_active_structure()

                val_res: Optional[EvalResult] = None
                val_per_ds: Optional[Dict[str, EvalResult]] = None
                val_improved = False
                if do_val and val_eval is not None:
                    val_res, val_per_ds = val_eval.evaluate_genome_detailed(parent)
                    if val_res.fitness > best_val_fitness:
                        best_val_fitness = val_res.fitness
                        best_val_genome = parent.copy()
                        val_improved = True
                        save_genome_json(
                            args.out_dir / "best_val_genome.json",
                            best_val_genome,
                            gen,
                            eval_config,
                            train_res=parent_res,
                            val_res=val_res,
                            val_per_dataset=val_per_ds if len(val_per_ds) > 1 else None,
                        )

                row = {
                    "generation": gen,
                    "elapsed_sec": f"{elapsed:.2f}",
                    "train_fitness": f"{parent_res.fitness:.6f}",
                    "train_box_score": f"{parent_res.mean_box_score:.6f}",
                    "train_raw_fill": f"{parent_res.mean_raw_fill:.6f}",
                    "train_fpr": f"{parent_res.fpr:.6f}",
                    "train_obj_recall": f"{parent_res.obj_recall:.6f}",
                    "val_fitness": f"{val_res.fitness:.6f}" if val_res else "",
                    "val_box_score": f"{val_res.mean_box_score:.6f}" if val_res else "",
                    "val_raw_fill": f"{val_res.mean_raw_fill:.6f}" if val_res else "",
                    "val_fpr": f"{val_res.fpr:.6f}" if val_res else "",
                    "val_obj_recall": f"{val_res.obj_recall:.6f}" if val_res else "",
                    "active_front": len(af),
                    "used_levels": len(ul),
                    "active_back": len(ab),
                }
                writer.writerow(row)
                csv_f.flush()

                if do_print or val_improved:
                    msg = (
                        f"Gen {gen:5d} ({elapsed:6.1f}s) | "
                        f"Train fit={parent_res.fitness:+.4f} "
                        f"(fill={parent_res.mean_raw_fill:.3f}, fpr={parent_res.fpr:.3f}, "
                        f"rec={parent_res.obj_recall:.3f}) "
                        f"[F:{len(af)} L:{len(ul)} B:{len(ab)}]"
                    )
                    if val_res is not None:
                        mark = " *BEST_VAL*" if val_improved else ""
                        msg += (
                            f" | Val fit={val_res.fitness:+.4f} "
                            f"(fill={val_res.mean_raw_fill:.3f}, fpr={val_res.fpr:.3f}, "
                            f"rec={val_res.obj_recall:.3f}){mark}"
                        )
                    print(msg)

            # 第0世代を記録
            save_genome_json(
                args.out_dir / "best_train_genome.json",
                best_train_genome,
                0,
                eval_config,
                train_res=parent_res,
            )
            log_and_checkpoint(gen=0, do_val=True, do_print=True)

            # 3. 進化ループ
            for gen in range(1, args.generations + 1):
                if use_minibatch and (gen % args.batch_refresh == 0):
                    cur_batch = _sample_stratified_batch(
                        train_ds_indices, args.batch_size, rng
                    )
                    parent_res = eval_train_genomes([parent], cur_batch)[0]

                # 決定性を保つため，子個体の生成は親プロセスで順序通りに実施
                children = [
                    parent.mutate(
                        rng,
                        single_active=single_active,
                        mutation_rate=args.mutation_rate,
                    )
                    for _ in range(args.lam)
                ]
                child_results = eval_train_genomes(children, cur_batch)

                best_child = children[0]
                best_child_res = child_results[0]
                for child, c_res in zip(children[1:], child_results[1:]):
                    if c_res.fitness >= best_child_res.fitness:
                        best_child = child
                        best_child_res = c_res

                # CGPの中立的進化: 子が親以上 (>=) なら親を更新
                train_improved = False
                if best_child_res.fitness >= parent_res.fitness:
                    if best_child_res.fitness > best_train_fitness and not use_minibatch:
                        best_train_fitness = best_child_res.fitness
                        best_train_genome = best_child.copy()
                        train_improved = True
                        save_genome_json(
                            args.out_dir / "best_train_genome.json",
                            best_train_genome,
                            gen,
                            eval_config,
                            train_res=best_child_res,
                        )
                    parent = best_child
                    parent_res = best_child_res

                is_last = gen == args.generations
                do_val = (gen % args.val_interval == 0) or is_last
                do_print = (gen % args.log_interval == 0) or train_improved or is_last
                if do_val or do_print:
                    log_and_checkpoint(gen=gen, do_val=do_val, do_print=do_print)

        # 4. 最終成果物の保存 (全学習データで最終評価)
        final_train_res, final_train_per_ds = eval_train_detailed(parent, None)
        final_val_res: Optional[EvalResult] = None
        final_val_per_ds: Optional[Dict[str, EvalResult]] = None
        if val_eval is not None:
            final_val_res, final_val_per_ds = val_eval.evaluate_genome_detailed(parent)

        save_genome_json(
            args.out_dir / "last_genome.json",
            parent,
            args.generations,
            eval_config,
            train_res=final_train_res,
            val_res=final_val_res,
            train_per_dataset=(
                final_train_per_ds if len(final_train_per_ds) > 1 else None
            ),
            val_per_dataset=(
                final_val_per_ds
                if final_val_per_ds and len(final_val_per_ds) > 1
                else None
            ),
        )

        if use_minibatch:
            save_genome_json(
                args.out_dir / "best_train_genome.json",
                parent,
                args.generations,
                eval_config,
                train_res=final_train_res,
                val_res=final_val_res,
                train_per_dataset=(
                    final_train_per_ds if len(final_train_per_ds) > 1 else None
                ),
                val_per_dataset=(
                    final_val_per_ds
                    if final_val_per_ds and len(final_val_per_ds) > 1
                    else None
                ),
            )

        if len(final_train_per_ds) > 1:
            print("\n" + _format_per_dataset_summary("Final Train", final_train_per_ds))
        if final_val_per_ds and len(final_val_per_ds) > 1:
            print("\n" + _format_per_dataset_summary("Final Val", final_val_per_ds))

    rep_genome = best_val_genome if best_val_genome is not None else best_train_genome
    pipeline_text = rep_genome.describe()
    (args.out_dir / "best_pipeline.txt").write_text(
        pipeline_text + "\n", encoding="utf-8"
    )

    print("\n=== 獲得された最良パイプライン ===")
    print(pipeline_text)
    print(f"\n[INFO] 学習完了．出力先: {args.out_dir}")
    # 変更: 終了時刻とログの場所
    print(f"終了: {time.strftime('%Y-%m-%d %H:%M:%S')}（UTC）, ログ: {log_path}")


if __name__ == "__main__":
    main()
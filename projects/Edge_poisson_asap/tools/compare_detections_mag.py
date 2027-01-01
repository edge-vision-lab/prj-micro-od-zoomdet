#!/usr/bin/env python3
r"""
compare_detections_mag.py
compare_detections.py に拡大率を加えたもの．
基準の手法（ふつうは一様縮小）とほかの手法を「同じ正解物体どうし」で比べ，
検出の可否の内訳（両方 / 手法だけ / 基準だけ / どちらも×）を，その物体が拡大されたかどうかでさらに分ける．

「検出できた」の定義（compare_detections.py と同じ）:
  同じクラスで IoU が --iou-thr 以上の検出があり，そのスコアが --score-thrs 以上
「拡大された」の定義:
  その手法での辺の倍率（length_ratio．一様縮小 = 1）が --mag-thrs 以上

もとにしたもの: compare_detections.py（Tee, parse_named_paths, make_groups, print_table, load_all をそのまま使う）
違うところ:
  - 総当たりではなく，--method の1つ目を基準にして，ほかの手法と比べる
  - --mag で，手法ごとの拡大率の CSV（calc_magnification.py の --csv）を渡す
  - 学習シードが複数あるときは，場所に {seed} と書いて --seeds を渡すと，シードごとの表と平均の表を出す
    （同じ番号のシードどうしを比べる）．このとき，基準どうしをシードを変えて比べた列も自動で足す
    （学習し直すだけで起きる入れ替わりの目安）

出力（--out-dir の下）:
  compare_mag.log : 画面に出した表（追記）

置き場所: projects/Edge_poisson_asap/tools/compare_detections_mag.py（compare_detections.py と同じ場所）
使い方の例（workspace/ で実行．--mag は CSV のファイルでも，CSV が入ったフォルダでもよい）:
  python projects/Edge_poisson_asap/tools/compare_detections_mag.py \
      --gt data_ann/HERIDAL/my_test.json \
      --method uniform=work_dirs/yolox_tiny_heridal/eval_uniform_b16e50_trainseed{seed} \
               edge=work_dirs/yolox_tiny_heridal/eval_poisson_asap_2-05_map1_b16e50_trainseed{seed} \
      --mag edge=<拡大率のフォルダ>/poisson_asap_2-05_map1 \
      --seeds 1 2 3 --iou-thr 0.0025 \
      --out-dir work_dirs/compare_detections/heridal_2-05
  シードが1つだけなら，{seed} を使わずに場所を書き，--seeds を省く
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
import sys
import time

from compare_detections import Tee, load_all, make_groups, parse_named_paths, print_table
from compare_detections_lib import is_detected

MAG_CSV_NAME = "mag_per_object.csv"   # --mag にフォルダを渡したときに探すファイル名

# 内訳の行: (基準で検出, 手法で検出, 合計の行の名前, 拡大ありの行の名前, 拡大なしの行の名前)
STATES = [
    (True, True, "元々検出できていた（今も検出）", "拡大された", "拡大されていない"),
    (False, True, "新しく検出できた", "拡大して検出できた", "拡大なしで検出できた"),
    (True, False, "検出できなくなった", "拡大されたのに検出できなくなった", "拡大されずに検出できなくなった"),
    (False, False, "どちらも検出できない", "拡大したが検出できない", "拡大も検出もできない"),
]


# =====================================================================
# 引数
# =====================================================================

def parse_args():
    """コマンドライン引数を読む（--gt, --method, --iou-thr, --score-thrs, --out-dir は compare_detections.py と同じ）"""
    p = argparse.ArgumentParser(description="同じ物体どうしで，検出の可否と拡大の有無を合わせて比べる")
    p.add_argument("--gt", required=True, help="元画像の座標の正解（COCO 形式 json）")
    p.add_argument("--method", nargs="+", required=True, metavar="NAME=PATH",
                   help="手法名=評価結果のフォルダ（json を直接渡してもよい）．1つ目が基準．{seed} が使える")
    p.add_argument("--mag", nargs="+", required=True, metavar="NAME=PATH",
                   help=f"手法名=拡大率の CSV，またはそれが入ったフォルダ（{MAG_CSV_NAME}）．基準には不要")
    p.add_argument("--seeds", nargs="+", default=None, help="場所の {seed} に入れる値（例: 1 2 3）")
    p.add_argument("--iou-thr", type=float, default=0.5, help="検出とみなす IoU の下限")
    p.add_argument("--score-thrs", type=float, nargs="+", default=[0.3], help="検出とみなすスコアの下限（複数可）")
    p.add_argument("--mag-thrs", type=float, nargs="+", default=[1.1],
                   help="拡大されたとみなす辺の倍率の下限（複数可．値ごとに表を出す）")
    p.add_argument("--by-group", action="store_true", help="平均の表を，サイズ別・クラス別にも出す")
    p.add_argument("--out-dir", type=Path, required=True, help="ログの保存先")
    return p.parse_args()


def check_args(args):
    """手法と拡大率の組み合わせを確かめて，({手法: 場所}, {手法: CSV の場所}) を返す"""
    methods, mags = parse_named_paths(args.method, "--method"), parse_named_paths(args.mag, "--mag")
    if len(methods) < 2:
        raise ValueError("--method は2個以上指定してください（1つ目が基準）")
    unknown = [name for name in mags if name not in methods]
    missing = [name for name in list(methods)[1:] if name not in mags]
    if unknown:
        raise ValueError(f"--mag の名前が --method にありません: {', '.join(unknown)}")
    if missing:
        raise ValueError(f"--mag が足りません: {', '.join(missing)}")
    uses_seed = any("{seed}" in path for path in methods.values())
    if uses_seed != (args.seeds is not None):
        raise ValueError("場所の {seed} と --seeds は，両方書くか，両方省いてください")
    return methods, mags


# =====================================================================
# 拡大率の読み込み
# =====================================================================

def load_mag(path, objects):
    """
    拡大率の CSV を読み，{物体の ann_id: 辺の倍率} を返す．
    train・val・test をまとめた CSV でもよい（分割の間で ann_id が重なるので，
    画像 id と元の枠の大きさまで正解と合う分割を1つ選ぶ）．
    """
    path = Path(path)
    if path.is_dir():
        path = path / MAG_CSV_NAME
    if not path.is_file():
        raise FileNotFoundError(f"拡大率の CSV がありません: {path}")
    by_split = defaultdict(dict)   # 分割名 -> {ann_id: CSV の行}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            by_split[row.get("split", "")][int(row["ann_id"])] = row

    def same(obj, row):
        return (row is not None and int(row["image_id"]) == obj["image_id"]
                and abs(float(row["w"]) - obj["w"]) < 0.01 and abs(float(row["h"]) - obj["h"]) < 0.01)

    fits = [s for s, rows in by_split.items() if all(same(o, rows.get(o["ann_id"])) for o in objects)]
    if len(fits) != 1:
        raise ValueError(f"正解の物体と合う分割が CSV に{'ありません' if not fits else '複数あります'}: {path}"
                         f"（CSV の分割: {', '.join(f'{s}={len(r)}個' for s, r in by_split.items())}，正解: {len(objects)}個）")
    print(f"拡大率: {path}（分割 {fits[0] or '指定なし'}，{len(objects)} 個）")
    return {o["ann_id"]: float(by_split[fits[0]][o["ann_id"]]["length_ratio"]) for o in objects}


# =====================================================================
# 集計
# =====================================================================

def detected_ids(objects, method, score_thr):
    """その手法で検出できた物体の ann_id の集合"""
    return {o["ann_id"] for o in objects if is_detected(o, method, score_thr)}


def count_states(ids, base, other, enlarged):
    """
    検出の可否の内訳を，表の行の順に数えて返す．
    ids: 数える物体の id，base / other: 基準 / 手法で検出できた id，enlarged: 拡大された id（None なら分けない）
    """
    values = []
    for in_base, in_other, *_ in STATES:
        hit = {i for i in ids if (i in base) == in_base and (i in other) == in_other}
        values.append(len(hit))
        values += [None, None] if enlarged is None else [len(hit & enlarged), len(hit - enlarged)]
    values += [len(ids & other), len(ids & other) - len(ids & base),
               None if enlarged is None else len(ids & enlarged)]
    return values


def row_labels(base_name):
    """表の行の名前（count_states の並びと同じ）"""
    labels = []
    for *_, total, big, small in STATES:
        labels += [total, f"  {big}", f"  {small}"]
    return labels + ["検出できた数", f"{base_name} との差", "拡大された物体の数"]


def mean_columns(columns):
    """シードごとの列を平均する（値がない行は None のまま）"""
    return [None if None in row else sum(row) / len(row) for row in zip(*columns)]


# =====================================================================
# 表の表示
# =====================================================================

def print_state_table(columns, base_name):
    """内訳の表を出す．columns は {手法名: count_states の結果}"""
    labels = row_labels(base_name)

    def text(v, label):
        if v is None:
            return "-"
        s = f"{v:.1f}" if isinstance(v, float) else str(v)
        return s if not label.endswith("との差") or v < 0 else "+" + s

    rows = [[label] + [text(col[i], label) for col in columns.values()] for i, label in enumerate(labels)]
    print_table(["内訳"] + list(columns), rows)


def compare_all(runs, ids, mags, base, score_thr, mag_thr):
    """
    シードごとに，基準と各手法の内訳を数える．runs: {シード: 物体のリスト}
    Returns: {シード: {手法名: count_states の結果}}
    """
    seeds = list(runs)
    enlarged = {m: {i for i in ids if mag[i] >= mag_thr} for m, mag in mags.items()}
    hits = {s: {m: detected_ids(objs, m, score_thr) for m in [base, *mags]} for s, objs in runs.items()}
    result = {}
    for k, s in enumerate(seeds):
        cols = {}
        if len(seeds) > 1:   # 基準どうしを，1つ隣のシードと比べる（学習し直すだけで起きる入れ替わり）
            other = hits[seeds[(k + 1) % len(seeds)]][base]
            cols[f"{base}(別シード)"] = count_states(ids, hits[s][base], other, None)
        for m in mags:
            cols[m] = count_states(ids, hits[s][base], hits[s][m], enlarged[m])
        result[s] = cols
    return result


def print_results(runs, groups, mags, base, score_thr, mag_thr, by_group):
    """シードごとの表（全体）と，シードの平均の表を出す"""
    for label, objs in groups if by_group else groups[:1]:
        ids = {o["ann_id"] for o in objs}
        result = compare_all(runs, ids, mags, base, score_thr, mag_thr)
        if label == "all":
            for s, cols in result.items():
                print(f"\n--- 全体（{len(ids)} 個）{'' if s is None else f' シード {s}'} ---")
                print_state_table(cols, base)
        if len(result) > 1:
            names = list(next(iter(result.values())))
            mean = {m: mean_columns([cols[m] for cols in result.values()]) for m in names}
            print(f"\n--- {'全体' if label == 'all' else label}（{len(ids)} 個） シード {len(result)} 個の平均 ---")
            print_state_table(mean, base)
        elif label != "all":
            print(f"\n--- {label}（{len(ids)} 個） ---")
            print_state_table(next(iter(result.values())), base)


# =====================================================================
# 本体
# =====================================================================

def main():
    args = parse_args()
    method_paths, mag_paths = check_args(args)
    base = next(iter(method_paths))   # 1つ目の手法を基準にする

    # ログを始める（以降の表示とエラーが compare_mag.log にも残る）
    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_file = open(args.out_dir / "compare_mag.log", "a", encoding="utf-8")
    sys.stdout = Tee(sys.stdout, log_file)
    sys.stderr = Tee(sys.stderr, log_file)
    print("=" * 70)
    print(f"開始: {time.strftime('%Y-%m-%d %H:%M:%S')}（コンテナの時刻）")
    print(f"コマンド: python {' '.join(sys.argv)}")
    print(f"検出の条件: 同じクラスで IoU >= {args.iou_thr} / 基準: {base}")

    # シードごとに，正解と全手法の検出結果を読んで対応付ける
    runs = {}
    for s in args.seeds or [None]:
        paths = {m: p if s is None else p.replace("{seed}", s) for m, p in method_paths.items()}
        runs[s] = load_all(args.gt, paths, args.iou_thr)
    objects = next(iter(runs.values()))
    mags = {m: load_mag(mag_paths[m], objects) for m in list(method_paths)[1:]}

    for score_thr in args.score_thrs:
        for mag_thr in args.mag_thrs:
            print(f"\n########## score >= {score_thr} / 拡大 = 辺の倍率 {mag_thr} 以上 ##########")
            print_results(runs, make_groups(objects), mags, base, score_thr, mag_thr, args.by_group)

    print(f"\nログ: {args.out_dir / 'compare_mag.log'}")


if __name__ == "__main__":
    main()
#!/usr/bin/env python3
r"""
compare_detections.py
複数の手法の検出結果を「同じ正解物体どうし」で比べ，
「手法Aでは検出できたが手法Bではできなかった物体」を数える．
手法の数・データセットは自由（計算部分は compare_detections_lib.py）．

「検出できた」の定義:
  同じクラスで IoU が --iou-thr 以上の検出があり，そのスコアが --score-thrs 以上

出力（--out-dir の下）:
  compare.log : 画面に出した表（追記）

表の種類（スコア閾値ごとに出す）:
  表1 手法ごとの検出率（サイズ・クラス別）
  表2 2手法の組ごとの内訳（両方 / Aだけ / Bだけ / どちらも×）

【変更】拡大率の区間ごとの表（表3）と，物体ごとの CSV をやめた（拡大率は calc_magnification.py で出せるため）．
        それに合わせて --warp-dir もやめ，元画像の正解は --gt で渡す．
        片方の手法だけ検出できた物体を画像で見るには draw_compare_detections.py を使う．

置き場所: projects/Edge_poisson_asap/tools/compare_detections.py（eval_common.py と同じ場所）
使い方の例（workspace/ で実行．--method の1つ目が基準になる必要はなく，何個でもよい）:
  python projects/Edge_poisson_asap/tools/compare_detections.py \
      --gt data_ann/SeaDronesSee/my_val.json \
      --method uniform=<一様縮小の評価先> \
               edge=work_dirs/yolox_tiny_sds/eval_poisson_asap_2-05_map1 \
               cgp=work_dirs/yolox_tiny_sds/eval_poisson_asap_2-05_cgp1 \
      --out-dir work_dirs/compare_detections/sds_2-05

注意: 検出結果は，どの手法も「元画像の座標」のものを渡す
"""

import argparse
from itertools import combinations
from pathlib import Path
import sys
import time

from compare_detections_lib import (
    ORIG_PRED_NAMES,
    SIZE_NAMES,
    find_pred_json,
    is_detected,
    load_gt,
    load_predictions,
    match_objects,
)
from eval_common import text_width


class Tee:
    """書き込まれた文字列を，画面とログファイルの両方に書くもの（cgp/train.py と同じ仕組み）"""

    def __init__(self, stream, log_file):
        self.stream = stream
        self.log_file = log_file

    def write(self, text):
        self.stream.write(text)
        self.log_file.write(text)
        self.log_file.flush()

    def flush(self):
        self.stream.flush()
        self.log_file.flush()


# =====================================================================
# 引数
# =====================================================================

def parse_named_paths(items, option):
    """ "NAME=PATH" の並びを {NAME: PATH} にする（同じ名前が2回あればエラー）"""
    result = {}
    for item in items or []:
        name, sep, path = item.partition("=")
        if not sep or not name or not path:
            raise ValueError(f"{option} は NAME=PATH の形で指定してください: {item}")
        if name in result:
            raise ValueError(f"{option} に同じ名前が2回あります: {name}")
        result[name] = path
    return result


def parse_args():
    """コマンドライン引数を読む"""
    p = argparse.ArgumentParser(description="同じ物体どうしで手法間の検出の可否を比べる")
    p.add_argument("--gt", required=True, help="元画像の座標の正解（COCO 形式 json）")
    p.add_argument("--method", nargs="+", required=True, metavar="NAME=PATH",
                   help="手法名=評価結果のフォルダ（検出結果の json がある所．json を直接渡してもよい）．2個以上")
    p.add_argument("--iou-thr", type=float, default=0.5, help="検出とみなす IoU の下限")
    p.add_argument("--score-thrs", type=float, nargs="+", default=[0.3],
                   help="検出とみなすスコアの下限（複数可．値ごとに表を出す）")
    p.add_argument("--out-dir", type=Path, required=True, help="ログの保存先")
    return p.parse_args()


# =====================================================================
# 集計のグループ分け
# =====================================================================

def make_groups(objects):
    """
    集計の単位を (表示名, 物体のリスト) の並びで返す．
    全体 → サイズ別 → クラス別 → クラス×サイズ別 の順．物体が0個のものは省く．
    """
    groups = [("all", objects)]
    groups += [(s, [o for o in objects if o["size"] == s]) for s in SIZE_NAMES]
    categories = sorted({o["category"] for o in objects})
    if len(categories) > 1:   # 1クラスだけなら全体と同じになるので出さない
        for c in categories:
            in_class = [o for o in objects if o["category"] == c]
            groups.append((c, in_class))
            groups += [(f"{c}/{s}", [o for o in in_class if o["size"] == s]) for s in SIZE_NAMES]
    return [(label, objs) for label, objs in groups if objs]


def count_detected(objects, method, score_thr):
    """その手法で検出できた物体の数"""
    return sum(is_detected(o, method, score_thr) for o in objects)


def count_pair(objects, a, b, score_thr):
    """2手法での検出の可否の内訳 (両方, aだけ, bだけ, どちらも×) を数える"""
    both = only_a = only_b = neither = 0
    for o in objects:
        hit_a, hit_b = is_detected(o, a, score_thr), is_detected(o, b, score_thr)
        if hit_a and hit_b:
            both += 1
        elif hit_a:
            only_a += 1
        elif hit_b:
            only_b += 1
        else:
            neither += 1
    return both, only_a, only_b, neither


# =====================================================================
# 表の表示
# =====================================================================

def print_table(header, rows):
    """列幅をそろえて表を表示する（1列目は左寄せ，ほかは右寄せ）"""
    table = [[str(v) for v in row] for row in [header] + rows]
    widths = [max(text_width(row[i]) for row in table) for i in range(len(header))]
    for row in table:
        pads = [" " * (w - text_width(v)) for v, w in zip(row, widths)]   # 足りない幅を埋める空白
        cells = [row[0] + pads[0]] + [pad + v for v, pad in zip(row[1:], pads[1:])]
        print("  ".join(cells))


def print_rate_table(groups, methods, score_thr):
    """表1: 手法ごとの検出率（検出できた数 / 物体の数）"""
    print(f"\n--- 表1 検出率（score >= {score_thr}） ---")
    rows = []
    for label, objs in groups:
        rates = [f"{count_detected(objs, m, score_thr) / len(objs):.3f}" for m in methods]
        rows.append([label, len(objs)] + rates)
    print_table(["group", "n"] + methods, rows)


def print_pair_tables(groups, methods, score_thr):
    """表2: 2手法の組ごとの内訳．diff は（bだけ − aだけ）で，正なら b の方が多く検出"""
    for a, b in combinations(methods, 2):
        print(f"\n--- 表2 {a} と {b} の比較（score >= {score_thr}） ---")
        rows = []
        for label, objs in groups:
            both, only_a, only_b, neither = count_pair(objs, a, b, score_thr)
            rows.append([label, len(objs), both, only_a, only_b, neither, f"{only_b - only_a:+d}"])
        print_table(["group", "n", "both", f"only_{a}", f"only_{b}", "neither", "diff"], rows)


# =====================================================================
# 本体
# =====================================================================

def load_all(gt_path, method_paths, iou_thr):
    """正解と検出結果を読み，物体ごとに手法ごとの対応（hit）を入れて返す"""
    objects, image_ids = load_gt(gt_path)
    if not objects:
        raise ValueError(f"正解に物体がありません: {gt_path}")
    print(f"正解: {gt_path}（画像 {len(image_ids)} 枚，物体 {len(objects)} 個）")
    for name, path in method_paths.items():
        path = find_pred_json(path, ORIG_PRED_NAMES)
        match_objects(objects, load_predictions(path, image_ids), name, iou_thr)
        print(f"検出結果 {name}: {path}")
    return objects


def main():
    args = parse_args()
    method_paths = parse_named_paths(args.method, "--method")
    if len(method_paths) < 2:
        raise ValueError("--method は2個以上指定してください")

    # ログを始める（以降の表示とエラーが compare.log にも残る）
    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_file = open(args.out_dir / "compare.log", "a", encoding="utf-8")
    sys.stdout = Tee(sys.stdout, log_file)
    sys.stderr = Tee(sys.stderr, log_file)
    print("=" * 70)
    print(f"開始: {time.strftime('%Y-%m-%d %H:%M:%S')}（コンテナの時刻）")
    print(f"コマンド: python {' '.join(sys.argv)}")
    print(f"検出の条件: 同じクラスで IoU >= {args.iou_thr}")

    objects = load_all(args.gt, method_paths, args.iou_thr)
    methods = list(method_paths)
    groups = make_groups(objects)

    for thr in args.score_thrs:
        print(f"\n########## score >= {thr} ##########")
        print_rate_table(groups, methods, thr)
        print_pair_tables(groups, methods, thr)

    print(f"\nログ: {args.out_dir / 'compare.log'}")


if __name__ == "__main__":
    main()
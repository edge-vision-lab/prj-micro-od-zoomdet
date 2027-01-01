"""
run_iou.sh の結果をまとめる（ふつうは .sh から呼ばれる）

出す表:
  1. IoU 0.0025 と 0.5 の AP（eval_iou_thr.py のログから読む）
  2. 見つけた物体の数と誤検出の数（保存済みの検出結果から、ここで数える）
  3. 条件どうしの比較（CGP は、CGPシードごとに学習シードを平均し、その3つの値の平均と標準偏差を出す）

見つけた数は全クラスの合計で、クラスが違う検出は「見つけた」に入れない。
AP はスコアの順位と誤検出も含めた値なので、「何個見つけたか」そのものは 2 で見る。
"""
import argparse
import contextlib
import io
import json
import re
import statistics as st
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

THRS = (0.0025, 0.5)
SPACES = {"元": "元画像の座標", "変形": "非一様縮小後の座標"}      # 表での名前 → ログの見出しの言葉
AP_COLS = [f"{s}AP@{t:g}" for s in SPACES for t in THRS]
COUNT_COLS = [f"{s}{k}@{t:g}" for s in SPACES for t in THRS for k in ("発見", "誤検出")]


def read_ap(log_path):
    """eval_iou_thr.py のログの「全体の AP」の表から、全サイズの AP を読む"""
    result, space = {}, None
    for line in log_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("全体の AP（"):
            space = next(s for s, word in SPACES.items() if word in line)
        elif space and (m := re.match(r"\s*([\d.]+)\s+(-?[\d.]+|nan)\s", line)):
            result[f"{space}AP@{float(m[1]):g}"] = float(m[2])
    return result


def count_found(gt_path, pred_path, score_thr):
    """
    スコアが score_thr 以上の検出だけを使い、IoU の閾値ごとに (見つけた物体の数, 誤検出の数) を数える。
    対応の付け方は COCO と同じ: スコアの高い検出から順に、まだ対応のない正解のうち IoU が最も高いものと組む。
    1つの正解に対応するのは1つだけなので、同じ物体への2つ目の検出は誤検出に入る。
    """
    with contextlib.redirect_stdout(io.StringIO()):       # pycocotools の表示を出さない
        gt = COCO(str(gt_path))
        preds = [d for d in json.loads(Path(pred_path).read_text()) if d["score"] >= score_thr]
        if not preds:
            return {t: (0, 0) for t in THRS}
        ev = COCOeval(gt, gt.loadRes(preds), "bbox")
        ev.params.iouThrs = np.array(THRS)
        ev.params.maxDets = [1000]
        ev.params.areaRng, ev.params.areaRngLbl = [[0, 1e10]], ["all"]
        ev.evaluate()
    found = np.zeros(len(THRS), dtype=int)
    for e in ev.evalImgs:
        if e is not None:
            found += (e["gtMatches"] > 0).sum(axis=1)      # 検出と組めた正解の数 = 見つけた物体の数
    return {t: (int(f), len(preds) - int(f)) for t, f in zip(THRS, found)}


def check_ap50(eval_dir, ap):
    """IoU 0.5 の AP が、前の評価の mAP_50 と同じかを調べる（検出結果の取り違えを見つけるため）"""
    found = {}
    hit = re.findall(r"bbox_mAP_copypaste:\s*([-\d. ]+)", (eval_dir / "eval.log").read_text(errors="replace"))
    if hit:
        found["元"] = float(hit[-1].split()[1])
    log = eval_dir / "deformed_eval/eval_orig_sizes.log"
    if log.is_file():
        hit = re.findall(r"^bbox（非一様縮小後の座標.*?mAP_50 ([\d.]+)", log.read_text(errors="replace"), re.M)
        if hit:
            found["変形"] = float(hit[-1])
    # 小数第3位までの表示なので、丸めの差（0.001）までは同じとみなす
    return [f"{eval_dir.name}: {s} {ap[f'{s}AP@0.5']:.3f}（前の評価 {v:.3f}）"
            for s, v in found.items() if abs(ap[f"{s}AP@0.5"] - v) > 0.0011]


def one_run(root, tag, gt, warp_gt, cond, seed, score_thr):
    """1回の学習の値を {列名: 値} にする（warp_gt は変形後の座標の正解。一様縮小では使わない）"""
    d = root / f"eval_{cond}{tag}_trainseed{seed}"
    row = read_ap(d / "iou_eval/eval_iou_thr.log")
    warnings = check_ap50(d, row)
    if cond == "uniform":
        targets = {"元": (gt, d / "results.bbox.json")}
    else:
        targets = {"元": (gt, d / "deformed_eval/pred_orig.json"),
                   "変形": (warp_gt, d / "deformed_eval/pred_deformed.json")}
    for space, (g, p) in targets.items():
        for t, (found, false) in count_found(g, p, score_thr).items():
            row[f"{space}発見@{t:g}"], row[f"{space}誤検出@{t:g}"] = found, false
    return row, warnings


def fmt(x, col):
    """AP は小数第3位、個数は小数第1位まで（値がなければ -）"""
    if x is None:
        return "-"
    return f"{x:.3f}" if "AP" in col else f"{x:.1f}"


def mean_of(rows, col):
    """複数の行の、ある列の平均（値がなければ None）"""
    v = [r[col] for r in rows if r.get(col) is not None]
    return st.mean(v) if v else None


def sd_of(rows, col):
    v = [r[col] for r in rows if r.get(col) is not None]
    return st.stdev(v) if len(v) > 1 else None


def print_runs(title, cols, runs):
    """条件ごとに、学習シード別の値と平均・標準偏差を出す"""
    print(f"\n######## {title} ########")
    print("条件 | シード | " + " | ".join(cols))
    for cond, rows in runs.items():
        for seed, r in rows.items():
            print(f"{cond} | {seed} | " + " | ".join(fmt(r.get(c), c) for c in cols))
        print(f"{cond} | 平均 | " + " | ".join(fmt(mean_of(rows.values(), c), c) for c in cols))
        print(f"{cond} | 標準偏差 | " + " | ".join(fmt(sd_of(rows.values(), c), c) for c in cols))


def print_groups(title, cols, runs):
    """一様縮小・エッジ・以前のCGP・新しいCGP を比べる（CGP の標準偏差は、CGPシード間のばらつき）"""
    groups = [("一様縮小", r"uniform"), ("エッジ", r".*_map1"),
              ("以前のCGP", r".*_cgp_s\d+"), ("新しいCGP", r".*_cgp_isl2_s\d+")]
    print(f"\n######## {title} ########")
    print("条件 | 値 | " + " | ".join(cols))
    means = {}
    for name, pattern in groups:
        # 条件（CGP ならCGPシード）ごとに、まず学習シードを平均する
        rows = [{c: mean_of(r.values(), c) for c in cols} for cond, r in runs.items() if re.fullmatch(pattern, cond)]
        if not rows:
            continue
        means[name] = {c: mean_of(rows, c) for c in cols}
        print(f"{name} | 平均 | " + " | ".join(fmt(means[name][c], c) for c in cols))
        if len(rows) > 1:
            print(f"{name} | CGPシード間の標準偏差 | " + " | ".join(fmt(sd_of(rows, c), c) for c in cols))
    for a, b in [("新しいCGP", "一様縮小"), ("新しいCGP", "エッジ"), ("新しいCGP", "以前のCGP")]:
        if a in means and b in means:
            diff = [None if means[a][c] is None or means[b][c] is None else means[a][c] - means[b][c] for c in cols]
            print(f"{a} − {b} | 差 | " + " | ".join(
                "-" if x is None else ("+" if x >= 0 else "") + fmt(x, c) for x, c in zip(diff, cols)))


def main():
    ap = argparse.ArgumentParser(description="IoU 0.0025 / 0.5 の評価をまとめる")
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--tag", default="", help="設定の印（_b16e50 など）")
    ap.add_argument("--gt", required=True, help="元画像の座標の正解")
    ap.add_argument("--data-head", required=True, help="変形データの名前の頭（HERIDAL、SeaDronesSee）")
    ap.add_argument("--split", required=True, help="評価に使った分割（test か val）")
    ap.add_argument("--conds", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", required=True)
    ap.add_argument("--score-thr", type=float, default=0.3, help="見つけた数を数えるときのスコアの下限")
    args = ap.parse_args()

    runs, warnings = {}, []
    for cond in args.conds:
        runs[cond] = {}
        warp_gt = f"data_ann/{args.data_head}_{cond}/{args.split}/annotations.json"
        for seed in args.seeds:
            runs[cond][seed], w = one_run(args.root, args.tag, args.gt, warp_gt, cond, seed, args.score_thr)
            warnings += w

    total = len(json.loads(Path(args.gt).read_text())["annotations"])
    print(f"設定: {args.tag.lstrip('_') or 'base'} / {args.split} の物体: {total} 個")
    print("元 = 元画像の座標、変形 = 変形後の座標。一様縮小は、どちらの座標でも同じ値になるので「元」だけ")
    print(f"発見 = スコア {args.score_thr:g} 以上の検出で見つけた物体の数、誤検出 = 正解と組めなかった検出の数")
    print("確認（IoU 0.5 の AP と前の評価の mAP_50）: " + ("すべて一致" if not warnings else "警告: 一致しません"))
    for w in warnings:
        print("  " + w)
    print_groups("条件どうしの比較：AP", AP_COLS, runs)
    print_groups("条件どうしの比較：見つけた数", COUNT_COLS, runs)
    print_runs("学習シードごと：AP", AP_COLS, runs)
    print_runs("学習シードごと：見つけた数", COUNT_COLS, runs)


if __name__ == "__main__":
    main()
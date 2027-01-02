"""
run_seeds.sh の結果を、条件・学習シードごとの表にまとめる（ふつうは .sh から呼ばれる）

出す表: 最終評価の mAP など、10エポックごとの val mAP、学習の損失の推移
注意  : HERIDAL の test は small と large が5個ずつしかないので、mAP_s と mAP_l では判断しないこと
"""
import argparse
import re
import statistics as st
import time
from collections import defaultdict
from pathlib import Path

COLS = ["val mAP", "mAP", "mAP_50", "mAP_75", "mAP_s", "mAP_m", "mAP_l", "変形mAP", "変形75", "損失", "跳ね上がり"]
# 学習のフォルダ名: <条件><設定の印>_trainseed<シード>
DIR_NAME = re.compile(r"(?P<cond>.+?)(?P<tag>(?:_b\d+e\d+)?(?:_clip)?)_trainseed(?P<seed>\d+)")


def read(path):
    """ファイルの中身を返す（なければ空の文字列）"""
    return path.read_text(encoding="utf-8", errors="replace") if path.is_file() else ""


def read_curves(text):
    """学習ログから、エポックごとの val mAP と損失の平均を読む"""
    val = {int(ep): float(v) for ep, v in
           re.findall(r"Epoch\(val\)\s+\[(\d+)\].*?coco/bbox_mAP: (-?[\d.]+)", text)}
    per = defaultdict(list)   # 1エポックの中に何回か出る損失を集める
    for ep, v in re.findall(r"Epoch\(train\)\s+\[\s*(\d+)\].*?\sloss: ([\d.]+|nan|inf)", text):
        per[int(ep)].append(float(v))
    return val, {ep: st.mean(v) for ep, v in per.items()}


def one_run(train_dir, eval_dir, epoch):
    """1回の学習の値をまとめる（読めない項目は None）"""
    r = dict.fromkeys(COLS)
    val, loss = read_curves(read(train_dir / "train.log"))
    r["val mAP"] = val.get(epoch)
    if epoch in loss:
        r["損失"] = loss[epoch]
        # ウォームアップ（全体の 3/50 を四捨五入。run_seeds.sh と同じ）が終わった後で、損失が前のエポックより増えた量の最大
        first = max(1, (epoch * 3 + 25) // 50) + 1
        r["跳ね上がり"] = max([loss[e] - loss[e - 1] for e in loss if e > first and e - 1 in loss] + [0.0])
    hit = re.findall(r"bbox_mAP_copypaste:\s*([-\d. ]+)", read(eval_dir / "eval.log"))
    if hit:   # 並びは mAP, 50, 75, s, m, l
        v = [float(x) for x in hit[-1].split()]
        r.update({"mAP": v[0], "mAP_50": v[1], "mAP_75": v[2], "mAP_s": v[3], "mAP_m": v[4], "mAP_l": v[5]})
    hit = re.findall(r"^bbox（非一様縮小後の座標.*$", read(eval_dir / "deformed_eval/eval_orig_sizes.log"), re.M)
    if hit:
        f = dict(re.findall(r"(mAP\w*) (-?[\d.]+)", hit[-1]))
        r["変形mAP"], r["変形75"] = float(f["mAP"]), float(f["mAP_75"])
    return r, val, loss


def collect_runs(root, tag, epoch):
    """同じ設定で学習が終わっている結果を {条件: {シード: 値}} の形で集める"""
    runs = defaultdict(dict)
    for d in root.glob("*_trainseed*"):
        m = DIR_NAME.fullmatch(d.name)
        if d.name.startswith("eval_") or m is None or m["tag"] != tag:
            continue
        if (d / f"epoch_{epoch}.pth").is_file():
            runs[m["cond"]][int(m["seed"])] = one_run(d, root / f"eval_{d.name}", epoch)
    return runs


def fmt(x):
    """表に書く形にする（値がなければ -）"""
    return "-" if x is None else f"{x:.3f}"


def print_table(header, rows):
    """シードごとの行と、平均・標準偏差の行を出す（rows は {シード: 値のリスト}）"""
    print("シード | " + " | ".join(header))
    for s in sorted(rows):
        print(f"{s} | " + " | ".join(fmt(x) for x in rows[s]))
    columns = [[x for x in col if x is not None] for col in zip(*rows.values())]
    print("平均 | " + " | ".join(fmt(st.mean(c) if c else None) for c in columns))
    print("標準偏差 | " + " | ".join(fmt(st.stdev(c) if len(c) > 1 else None) for c in columns))


def main():
    ap = argparse.ArgumentParser(description="学習結果をまとめる")
    ap.add_argument("--root", type=Path, required=True, help="学習結果の親フォルダ")
    ap.add_argument("--tag", default="", help="設定の印（base は空、他は _clip や _b16e50 など）")
    ap.add_argument("--setting", required=True, help="表の見出しに書く設定の名前")
    ap.add_argument("--epoch", type=int, default=50, help="学習したエポック数（このエポックの値をまとめる）")
    ap.add_argument("--eval-split", default="test", help="最終評価に使った分割の名前（表の説明に書く）")
    args = ap.parse_args()

    runs = collect_runs(args.root, args.tag, args.epoch)
    marks = list(range(10, args.epoch + 1, 10))   # 推移の表に載せるエポック
    print("作成:", time.strftime("%F %T"), "/ 学習の設定:", args.setting)
    print(f"値は{args.epoch}エポック目。「val mAP」は学習中の評価、ほかの mAP は {args.eval_split} での最終評価（- は未評価）。「変形」は変形後座標での評価")
    print("損失 = 最後のエポックの学習の損失、跳ね上がり = ウォームアップ後に、損失が前のエポックより増えた量の最大")
    for cond in sorted(runs):
        rows = runs[cond]
        print(f"\n######## {cond}（{len(rows)}回） ########")
        print_table(COLS, {s: [r[c] for c in COLS] for s, (r, _, _) in rows.items()})
        print("\n[val mAP の推移]")
        print_table([f"{e}ep" for e in marks], {s: [v.get(e) for e in marks] for s, (_, v, _) in rows.items()})
        print("\n[損失の推移]")
        print_table([f"{e}ep" for e in marks], {s: [l.get(e) for e in marks] for s, (_, _, l) in rows.items()})


if __name__ == "__main__":
    main()
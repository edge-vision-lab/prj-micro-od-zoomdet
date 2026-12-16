"""
画像サイズの集計スクリプト（VisDrone などの画像フォルダ用）

使い方:
  python count_image_sizes.py <画像フォルダ> [<画像フォルダ> ...] [--target 640x480] [--csv out.csv]

例:
  python projects/Edge_poisson_asap/tools/count_image_sizes.py data/VisDrone/VisDrone2019-DET-train/images data/VisDrone/VisDrone2019-DET-val/images

出力:
  - フォルダごと / 全体の (幅, 高さ) ごとの枚数と割合
  - 縦横比ごとの枚数
  - 出力サイズ(--target)に縮小したとき、縦横の縮小率がどれだけずれるか
"""
import argparse
import csv
from collections import Counter
from fractions import Fraction
from pathlib import Path

from PIL import Image  # ヘッダだけ読むので画素は展開しない

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def list_images(folder):
    return sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in EXTS)


def read_size(path):
    with Image.open(path) as im:
        return im.size  # (幅, 高さ)


def aspect_label(w, h):
    f = Fraction(w, h).limit_denominator(20)
    return f"{f.numerator}:{f.denominator} ({w / h:.3f})"


def print_table(title, counter, total):
    print(f"\n=== {title}（合計 {total} 枚）===")
    print(f"{'幅x高さ':>12} {'枚数':>7} {'割合':>7}")
    for (w, h), n in counter.most_common():
        print(f"{w:>5}x{h:<6} {n:>7} {n / total * 100:>6.1f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+", help="画像フォルダ（サブフォルダも探索）")
    ap.add_argument("--target", default="640x480", help="出力サイズ 幅x高さ（既定 640x480）")
    ap.add_argument("--csv", default=None, help="画像ごとのサイズをCSVに保存する場合のパス")
    args = ap.parse_args()

    tw, th = map(int, args.target.lower().split("x"))
    all_sizes = Counter()
    rows = []
    failed = []

    for folder in args.folders:
        paths = list_images(folder)
        if not paths:
            print(f"\n[注意] 画像が見つかりません: {folder}")
            continue
        sizes = Counter()
        for p in paths:
            try:
                w, h = read_size(p)
            except Exception as e:  # 壊れた画像などは記録して続ける
                failed.append((str(p), repr(e)))
                continue
            sizes[(w, h)] += 1
            rows.append((str(p), w, h))
        all_sizes.update(sizes)
        print_table(folder, sizes, sum(sizes.values()))

    total = sum(all_sizes.values())
    if total == 0:
        print("\n画像を1枚も読めませんでした。フォルダを確認してください。")
        return
    if len(args.folders) > 1:
        print_table("全体", all_sizes, total)

    # 縦横比ごと
    aspects = Counter()
    for (w, h), n in all_sizes.items():
        aspects[aspect_label(w, h)] += n
    print(f"\n=== 縦横比ごと（全体）===")
    for a, n in aspects.most_common():
        print(f"{a:>20} {n:>7} {n / total * 100:>6.1f}%")

    # 出力サイズへの縮小で縦横の倍率がどれだけずれるか
    print(f"\n=== {tw}x{th} に縮小したときの縦横倍率の比（1.00 なら縦横比は保たれる）===")
    print(f"{'幅x高さ':>12} {'横倍率':>8} {'縦倍率':>8} {'縦/横':>7} {'枚数':>7}")
    for (w, h), n in sorted(all_sizes.items(), key=lambda kv: -kv[1]):
        sx, sy = tw / w, th / h
        print(f"{w:>5}x{h:<6} {sx:>8.4f} {sy:>8.4f} {sy / sx:>7.3f} {n:>7}")

    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            wr = csv.writer(f)
            wr.writerow(["path", "width", "height"])
            wr.writerows(rows)
        print(f"\nCSVを保存しました: {args.csv}")

    if failed:
        print(f"\n[注意] 読めなかった画像 {len(failed)} 枚（先頭5件）:")
        for p, e in failed[:5]:
            print(f"  {p}: {e}")


if __name__ == "__main__":
    main()
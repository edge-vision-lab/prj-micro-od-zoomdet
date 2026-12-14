"""
画像の非一様縮小（全体の手順7）と、比較用の一様縮小

  - warp_image        : 逆写像 (map_x, map_y) を使い、元画像から直接読み取って
                        非一様縮小した画像を作る（cv2.remap）
  - resize_uniform    : 比較用の一様縮小（同じ枠・同じ補間。mmdet の Resize と同じ処理）
  - nonuniform_resize : 1枚の画像について、マップ -> 順写像 -> 逆写像 -> remap をまとめて行う
  - edge_nonuniform_resize : 画像だけを渡すと、make_expand_region.get_expand_region で
                        マップを作ってから nonuniform_resize を行う（実際に使う入口）
  - adaptive_scale_expand : （変更: 追加）拡大領域の割合 p から、その画像の拡大率を決める

【変更（画像ごとの拡大率）】
  拡大領域の割合 p（元画像のマップの画素単位）に応じて、拡大率を画像ごとに変える。
  （修正: 2次元の面積の保存に変更）
  外周固定なので変形の前後で全体の面積は変わらない。拡大領域のセルが縦横とも s_e 倍、
  縮小領域のセルが縦横とも s_s 倍になるとすると、目標が矛盾しないための必要条件は
      p * s_e^2 + (1 - p) * s_s^2 = 1   ->   p = (1 - s_s^2) / (s_e^2 - s_s^2)   （balanced_ratio）
  （必要条件: 満たさないと目標どおりにはならない条件。満たしても目標どおりになるとは限らない）
  # 修正前（1次元の式。1本の直線上の長さの保存しか考えていなかった）:
  #     p * s_e + (1 - p) * s_s = 1   ->   p = (1 - s_s) / (s_e - s_s)
  （修正: 直線をやめ、この式を s_e について解いたものでそのまま決める。上限・下限なし）
      s_e = sqrt( (1 - (1 - p) * s_s^2) / p )
  例（s_s=0.5）: p=0.012 -> 7.92,  p=0.2 -> 2.00,  p=0.303 -> 1.65,  p=0.737 -> 1.13,  p=1 -> 1.00
  p が小さいほど拡大率は大きくなり、p -> 0 で際限なく大きくなる。
  p = 0（拡大領域なし）のときは拡大するノードがないので拡大率は使われない。1.0 を返す。
  # 修正前（直線で決めていた）:
  #   この式で、基準の拡大率 s_base（= --scale-expand）と下限 s_min が釣り合う p を求め、
  #   2点 (p_base, s_base), (p_hi, s_min) を通る直線で拡大率を決める。
  #   範囲外は s_min（p が大きい側）と s_max（p が小さい側）で頭打ちにする。
  #   例: s_base=2.0, s_s=0.5, s_min=1.2 -> p_base=1/3, p_hi=0.714（p = 0 で約 2.70）
  固定値はないので、データセットを分析してパラメータを決める必要はない。
  --adaptive-expand のときは --scale-expand は使わない（縮小率 --scale-shrink だけを使う）。
  縮小率 s_s は固定。行列（LU 分解）は倍率に依存しないので、画像ごとに倍率を変えても使い回せる。

nonuniform_resize(..., name=名前, show_img=True) とすると、メッシュの可視化を
poisson_asap_warp.DEBUG_DIR（debug_mesh/）に {名前}_mesh.png として保存する。

32 の倍数へのパディングはここでは行わない（検出器に入れる直前に mmdet 側で行う）。

動作確認 / make_deformed_dataset.py のデバッグ用（projects/Edge_poisson_asap/ で実行）:
    python -m edge_poisson_asap.poisson_asap_image --image 画像 [画像 ...] \
        [--scale-expand 2.0 --scale-shrink 0.5 --w-target 1.0 --w-asap 1.0 --thresh 0.5]
        [--adaptive-expand]   # 画像ごとの拡大率（変更: 追加。修正: --expand-min, --expand-max は廃止）
  --image には画像ファイルかフォルダを1つ以上指定する（フォルダなら中の画像を名前順に --limit 枚）。
  変形の強さ（--scale-expand など）は make_deformed_dataset.py と同じ引数・同じ既定値にしてあるので、
  データセットを作る前に、使う設定での変形・メッシュ・裏返りを数枚で下見するのに使える。
  結果の画像はこのファイルと同じ場所の deform_images/ に保存する（--out-dir で変更可）。
  メッシュの可視化は同じ場所の debug_mesh/ に保存する（poisson_asap_warp.DEBUG_DIR）。
  （変更: 追加）最後に目標の拡大率の分布を出し、画像ごとの記録を {out-dir}/per_image.csv に保存する
  （make_deformed_dataset.py と同じ出力。分布の表示は print_scale_summary を共通で使う）
"""
import argparse
import csv   # 変更: per_image.csv の保存
import os
import time

import cv2
import numpy as np

# 同じパッケージ内のファイルを相対 import する
from .make_expand_region import get_expand_region      # 利用者のマップ作成（元画像 -> 0/1）
from .poisson_asap_warp import build_forward_map, compute_content_size, save_fold_overlay
from .poisson_asap_remap import build_inverse_map


# ===========================================================================
# 手順7: remap と一様縮小
# ===========================================================================
def warp_image(img, map_x, map_y, interpolation=cv2.INTER_LINEAR):
    """
    出力画素 (r, c) に、元画像の (map_x[r, c], map_y[r, c]) の位置の値を入れる。
    map_x, map_y は build_inverse_map の出力（元画像の座標, float32）。
    出力の大きさは map の大きさ（= 内容サイズ）になる。

    interpolation: 元画像の画素の間を読むときの補間。既定は双線形（一様縮小と同じ）。
    borderMode   : 参照先は外周固定のため元画像の内側に収まるが、画素の端ぎりぎりを
                   読むときに外側の値が混ざらないよう、端の画素を延長して使う。
    注意: 縮小領域では元画像を数画素おきに読むので、双線形補間では間の画素の情報が
          使われず、細かい模様がギザギザになる（エイリアシング）ことがある。
    """
    return cv2.remap(img, map_x, map_y, interpolation=interpolation,
                     borderMode=cv2.BORDER_REPLICATE)


def resize_uniform(img, box_size=(800, 800), interpolation=cv2.INTER_LINEAR):
    """
    比較用の一様縮小。非一様縮小と同じ枠・同じ丸め方で内容サイズを決め、cv2.resize で縮小する。
    （mmdet の Resize(keep_ratio=True) も cv2.resize の双線形補間を使う）
    """
    in_h, in_w = img.shape[:2]
    out_h, out_w, _ = compute_content_size(in_h, in_w, box_size)
    return cv2.resize(img, (out_w, out_h), interpolation=interpolation)


def nonuniform_resize(img, region_map, box_size=(800, 800), thresh=0.5,
                      scale_expand=2.0, scale_shrink=0.5, w_target=1.0, w_asap=1.0,
                      inverse_method="fast", interpolation=cv2.INTER_LINEAR,
                      name=None, show_img=False):
    """
    1枚の画像を非一様縮小する（手順2〜7をまとめて実行）。
    img       : 元画像 (H, W) または (H, W, C)
    region_map: get_expand_region(img) の出力。img と同じ (H, W) の 0/1 マップ
    name      : 可視化画像のファイル名に使う名前（show_img=True のとき）
    show_img  : True のとき、メッシュの可視化を debug_mesh/{name}_mesh.png に保存する
    Returns:
      warped : 非一様縮小した画像（内容サイズ）
      fmap   : ForwardMap（順写像。正解ボックスの変換に使う）
      maps   : (map_x, map_y) 逆写像（検出結果を元画像の座標に戻すのに使う）
    """
    if region_map.shape[:2] != img.shape[:2]:
        raise ValueError(f"マップの大きさ {region_map.shape[:2]} が画像 {img.shape[:2]} と違います")
    # 手順2〜5: 順写像（各ノードの元画像上の位置 src と、変形後の位置 dst）
    #   show_img=True ならメッシュ作成側（poisson_asap_warp）で可視化を保存する
    fmap = build_forward_map(region_map, box_size, thresh, scale_expand, scale_shrink,
                             w_target, w_asap, name=name, show_img=show_img)
    # 手順6: 逆写像（出力の各画素が読む元画像の座標）
    map_x, map_y = build_inverse_map(fmap, method=inverse_method)
    # 手順7: 元画像から読み取って非一様縮小
    warped = warp_image(img, map_x, map_y, interpolation)
    return warped, fmap, (map_x, map_y)


# ===========================================================================
# （変更: 追加）画像ごとの拡大率
# ===========================================================================
# 修正前（1次元の式）:
# def balanced_ratio(scale_expand, scale_shrink):
#     """
#     拡大率 scale_expand・縮小率 scale_shrink のとき、目標が矛盾しない拡大領域の割合 p。
#       p * s_e + (1 - p) * s_s = 1  を p について解いたもの
#     例: (2.0, 0.5) -> 1/3,  (1.2, 0.5) -> 0.714,  (3.0, 0.5) -> 0.2
#     """
#     return (1.0 - scale_shrink) / (scale_expand - scale_shrink)


def balanced_ratio(scale_expand, scale_shrink):
    """
    （修正: 2次元の面積の保存に変更）
    拡大率 scale_expand・縮小率 scale_shrink のとき、全体の面積が保たれる拡大領域の割合 p。
      p * s_e^2 + (1 - p) * s_s^2 = 1  を p について解いたもの
      （セルは縦横とも同じ倍率になると考えるので、面積の倍率は倍率の2乗）
    例: (2.0, 0.5) -> 0.2,  (1.2, 0.5) -> 0.630,  (3.0, 0.5) -> 0.0857
    """
    return (1.0 - scale_shrink ** 2) / (scale_expand ** 2 - scale_shrink ** 2)


# 修正前（2点を通る直線を上限・下限で切り詰めていた）:
# def adaptive_scale_expand(p, scale_base=2.0, scale_shrink=0.5, scale_min=1.2, scale_max=3.0):
#     """
#     拡大領域の割合 p（0〜1）から、その画像の拡大率を決める。
#       p_base = balanced_ratio(scale_base, scale_shrink)  基準の拡大率が釣り合う割合
#       p_hi   = balanced_ratio(scale_min,  scale_shrink)  下限の拡大率が釣り合う割合
#       2点 (p_base, scale_base), (p_hi, scale_min) を通る直線を
#       [scale_min, scale_max] の範囲に切り詰める
#     p が小さい（拡大領域が狭い）ほど大きく拡大する。
#     scale_base: 基準の拡大率（--scale-expand）
#     scale_min, scale_max: 拡大率の下限・上限
#     """
#     if not (scale_shrink < 1.0 < scale_min < scale_base <= scale_max):
#         raise ValueError("縮小率 < 1 < 下限 < 基準 <= 上限 である必要があります"
#                          f"（縮小 {scale_shrink}, 下限 {scale_min}, 基準 {scale_base}, 上限 {scale_max}）")
#     p_base = balanced_ratio(scale_base, scale_shrink)
#     p_hi = balanced_ratio(scale_min, scale_shrink)
#     slope = (scale_base - scale_min) / (p_hi - p_base)   # p が 1 増えたときの拡大率の減り方
#     s = scale_base + slope * (p_base - p)
#     return float(np.clip(s, scale_min, scale_max))


def adaptive_scale_expand(p, scale_shrink=0.5):
    """
    （修正: 面積の保存の式そのもので決める。上限・下限なし）
    拡大領域の割合 p（0〜1）から、その画像の拡大率を決める。
      p * s_e^2 + (1 - p) * s_s^2 = 1  を s_e について解いたもの
      s_e = sqrt( (1 - (1 - p) * s_s^2) / p )
    p が小さい（拡大領域が狭い）ほど大きく拡大する。p = 1 で 1.0。
    p: 拡大領域の割合（expand_ratio の値）
    scale_shrink: 縮小率 s_s（--scale-shrink）。0 < s_s < 1
    Returns: 拡大率。p = 0 のときは拡大するノードがなく値は使われないので 1.0
    """
    if not (0.0 < scale_shrink < 1.0):
        raise ValueError(f"縮小率は 0 より大きく 1 より小さい必要があります（縮小 {scale_shrink}）")
    if not (0.0 <= p <= 1.0):
        raise ValueError(f"拡大領域の割合 p は 0〜1 である必要があります（p {p}）")
    if p == 0.0:
        return 1.0
    return float(np.sqrt((1.0 - (1.0 - p) * scale_shrink ** 2) / p))


def expand_ratio(region_map):
    """拡大領域の割合（元画像のマップの画素単位。マップは 0/1 の前提）"""
    return float(np.mean(region_map == 1))


def edge_nonuniform_resize(img, box_size=(800, 800), **kwargs):
    """
    画像だけを渡して非一様縮小する入口。
      1. get_expand_region(img) で元画像サイズの 0/1 マップを作る（make_expand_region.py）
      2. nonuniform_resize でマップ -> 順写像 -> 逆写像 -> remap を行う
    img   : cv2.imread で読んだ元画像（BGR, uint8）
    kwargs: nonuniform_resize の引数（thresh, scale_expand, scale_shrink など）
    Returns: warped, fmap, (map_x, map_y), region_map
    """
    region_map = get_expand_region(img)
    warped, fmap, maps = nonuniform_resize(img, region_map, box_size, **kwargs)
    return warped, fmap, maps, region_map


# ===========================================================================
# 動作確認 / make_deformed_dataset.py のデバッグ
# ===========================================================================
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


def collect_images(paths, limit):
    """ファイルはそのまま、フォルダは中の画像を名前順に limit 枚取り出す"""
    files = []
    for p in paths:
        if os.path.isdir(p):
            names = sorted(f for f in os.listdir(p) if f.lower().endswith(IMAGE_EXTS))
            files += [os.path.join(p, f) for f in names[:limit]]
        else:
            files.append(p)
    return files


def overlay_region(img, region_map, alpha=0.4):
    """マップの 1（拡大領域）を赤く重ねた画像（確認用）"""
    color = img.copy() if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    red = np.zeros_like(color)
    red[..., 2] = 255   # BGR の R
    mask = region_map.astype(bool)
    color[mask] = (alpha * red[mask] + (1 - alpha) * color[mask]).astype(np.uint8)
    return color


def save_comparison(path, img, region_map, uniform, warped):
    """元画像（拡大領域を赤で表示）、一様縮小、非一様縮小を横に並べて保存する"""
    import matplotlib
    matplotlib.use("Agg")   # 画面表示が使えない環境なのでファイルに保存する
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(24, 5))
    panels = [(overlay_region(img, region_map), "original + expand region (red)"),
              (uniform, f"uniform {uniform.shape[1]}x{uniform.shape[0]}"),
              (warped, f"poisson+ASAP {warped.shape[1]}x{warped.shape[0]}")]
    for ax, (im, title) in zip(axes, panels):
        ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))   # matplotlib は RGB
        ax.set_title(title)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=100)
    plt.close(fig)


def add_adaptive_args(parser):
    """
    （変更: 追加）画像ごとの拡大率の引数。make_deformed_dataset.py でも同じものを使う。
    （修正: 拡大率は面積の保存の式から決めるので、--scale-expand は使わない）
    """
    parser.add_argument("--adaptive-expand", action="store_true",
                        help="拡大領域の割合に応じて、画像ごとに拡大率を変える（面積の保存の式。--scale-expand は使わない）")
    # 修正前（上限・下限は廃止）:
    # parser.add_argument("--expand-min", type=float, default=1.2,
    #                     help="画像ごとの拡大率の下限（--adaptive-expand のとき。既定 1.2）")
    # parser.add_argument("--expand-max", type=float, default=3.0,
    #                     help="画像ごとの拡大率の上限（--adaptive-expand のとき。既定 3.0）")


def decide_scale_expand(args_or_cfg, region_map):
    """
    （変更: 追加）この画像で使う拡大率と、拡大領域の割合 p を返す。
    args_or_cfg: argparse の結果（属性）または cfg の dict。
      adaptive_expand, scale_expand, scale_shrink を読む
      （修正: expand_min, expand_max は読まない）
    --adaptive-expand がなければ、これまでどおり --scale-expand をそのまま使う。
    Returns: (拡大率, p)
    """
    get = (args_or_cfg.get if isinstance(args_or_cfg, dict)
           else lambda k: getattr(args_or_cfg, k))
    p = expand_ratio(region_map)
    if not get("adaptive_expand"):
        return get("scale_expand"), p
    # 修正前:
    # s = adaptive_scale_expand(p, get("scale_expand"), get("scale_shrink"),
    #                           get("expand_min"), get("expand_max"))
    s = adaptive_scale_expand(p, get("scale_shrink"))
    return s, p


# 修正前（直線のルールの説明）:
# def describe_adaptive(scale_base, scale_shrink, scale_min, scale_max):
#     """（変更: 追加）ルールの設定を1行で表す（ログの最初に出す用）"""
#     p_base = balanced_ratio(scale_base, scale_shrink)
#     p_hi = balanced_ratio(scale_min, scale_shrink)
#     p_max = p_base - (scale_max - scale_base) * (p_hi - p_base) / (scale_base - scale_min)
#     return (f"画像ごとの拡大率: 拡大領域 {p_base * 100:.1f}% で {scale_base}, "
#             f"{p_hi * 100:.1f}% 以上で {scale_min}（下限）, "
#             f"上限 {scale_max}（{max(p_max, 0) * 100:.1f}% 以下"
#             + ("。割合 0 でも届かない" if p_max < 0 else "") + "）")


# 修正: ログに例として出す拡大領域の割合
DESCRIBE_RATIOS = (0.05, 0.1, 0.2, 0.3, 0.5, 0.7)


def describe_adaptive(scale_shrink):
    """
    （修正: 面積の保存の式に合わせて書き直し）ルールの設定を1行で表す（ログの最初に出す用）。
    scale_shrink: 縮小率 s_s（--scale-shrink）
    """
    examples = ", ".join(f"{p * 100:.0f}% -> {adaptive_scale_expand(p, scale_shrink):.2f}"
                         for p in DESCRIBE_RATIOS)
    return (f"画像ごとの拡大率: s_e = sqrt((1 - (1 - p) * {scale_shrink}^2) / p)（上限・下限なし）。"
            f"例: {examples}")


# 変更: 拡大率の分布を区間ごとの枚数で出すときの区間の幅
SCALE_BIN_WIDTH = 0.2


def print_distribution(label, values, bin_width=None, fmt=".3f"):
    """
    （変更: 追加）値の分布を出す: 平均と分位点（最小, 5%, 25%, 中央値, 75%, 95%, 最大）。
    bin_width を指定すると、区間ごとの枚数も出す（例: 幅 0.2 なら [1.2, 1.4) の枚数 …）。
    """
    v = np.asarray(values, dtype=float)
    q = np.percentile(v, [0, 5, 25, 50, 75, 95, 100])
    print(f"  {label}（{len(v)} 枚）: 平均 {v.mean():{fmt}}")
    print(f"    分位点: 最小 {q[0]:{fmt}}, 5% {q[1]:{fmt}}, 25% {q[2]:{fmt}}, 中央値 {q[3]:{fmt}}, "
          f"75% {q[4]:{fmt}}, 95% {q[5]:{fmt}}, 最大 {q[6]:{fmt}}")
    if bin_width:
        # 区間の端を bin_width の倍数にそろえる（値が全部同じでも1区間はできるようにする）
        lo = np.floor(v.min() / bin_width) * bin_width
        hi = max(np.ceil(v.max() / bin_width) * bin_width, lo + bin_width)
        edges = np.arange(lo, hi + bin_width / 2, bin_width)
        counts, _ = np.histogram(v, bins=edges)
        print("    区間ごとの枚数: " + ", ".join(
            f"[{a:.1f}, {b:.1f}) {c}" for a, b, c in zip(edges[:-1], edges[1:], counts)))


def print_scale_summary(scales, args):
    """
    （変更: 追加）目標の拡大率の分布を出す。make_deformed_dataset.py とこのファイルのテストで共通。
    scales: 画像ごとの目標の拡大率
    args  : 修正: 使わなくなった（呼び出し側を変えずに済むよう引数は残している）
    """
    s_all = np.asarray(scales, dtype=float)
    print_distribution("目標の拡大率", s_all, bin_width=SCALE_BIN_WIDTH)
    # 修正前（上限・下限は廃止したので、頭打ちの枚数は出さない）:
    # if args.adaptive_expand:
    #     # 下限・上限で頭打ちになった画像の数（ルールの範囲が合っているかの目安）
    #     print(f"    下限 {args.expand_min} の画像: {int(np.sum(s_all <= args.expand_min))} 枚, "
    #           f"上限 {args.expand_max} の画像: {int(np.sum(s_all >= args.expand_max))} 枚")


def parse_args():
    """
    コマンドライン引数を読む（main が長くならないよう分けた）。
    変形の強さ（--scale-expand など）は make_deformed_dataset.py と同じ名前・同じ既定値にして、
    データセット作成前に同じ設定で下見できるようにしている。
    """
    parser = argparse.ArgumentParser(description="非一様縮小（remap）の動作確認 / データセット作成のデバッグ")
    parser.add_argument("--image", nargs="+", required=True,
                        help="元画像のファイルまたはフォルダ（複数可）")
    parser.add_argument("--limit", type=int, default=3, help="フォルダから取り出す枚数（既定 3）")
    parser.add_argument("--box", type=int, nargs=2, default=[800, 800], metavar=("W", "H"),
                        help="縮小の枠（幅 高さ）。既定 800 800")
    # --- 変形の強さ（make_deformed_dataset.py と同じ引数・既定値）---
    parser.add_argument("--thresh", type=float, default=0.5,
                        help="マップ縮小時の閾値。面積平均した拡大領域の割合がこれ以上なら拡大")
    parser.add_argument("--scale-expand", type=float, default=2.0,
                        help="拡大領域のセルを何倍にするかの目標倍率（既定 2.0）")
    parser.add_argument("--scale-shrink", type=float, default=0.5,
                        help="縮小領域のセルを何倍にするかの目標倍率（既定 0.5）")
    parser.add_argument("--w-target", type=float, default=1.0,
                        help="目標倍率を優先する強さ（大きいほど倍率どおりに変形）")
    parser.add_argument("--w-asap", type=float, default=1.0,
                        help="形のゆがみを抑える強さ（大きいほど裏返りにくいが倍率は甘くなる）")
    add_adaptive_args(parser)   # 変更: 画像ごとの拡大率の引数
    parser.add_argument("--out-dir",
                        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "deform_images"),
                        help="結果の保存先。既定はこのファイルと同じ場所の deform_images/")
    return parser.parse_args()


def main():
    args = parse_args()
    box_size = tuple(args.box)
    os.makedirs(args.out_dir, exist_ok=True)
    # nonuniform_resize に渡す変形の設定を1つにまとめる（無変形チェック以外は常にこれを使う）
    warp_kwargs = dict(thresh=args.thresh, scale_expand=args.scale_expand,
                       scale_shrink=args.scale_shrink, w_target=args.w_target,
                       w_asap=args.w_asap)
    # どの設定で動かしているかを最初に出す（デバッグ用。make_deformed_dataset.py と見比べやすく）
    print(f"変形の設定: box={box_size}, thresh={args.thresh}, "
          f"scale_expand={args.scale_expand}, scale_shrink={args.scale_shrink}, "
          f"w_target={args.w_target}, w_asap={args.w_asap}")
    # 変更: 画像ごとの拡大率を使うときは、ルールの中身も出す
    if args.adaptive_expand:
        # 修正前:
        # print(describe_adaptive(args.scale_expand, args.scale_shrink,
        #                         args.expand_min, args.expand_max))
        print(describe_adaptive(args.scale_shrink))

    files = collect_images(args.image, args.limit)
    if not files:
        raise FileNotFoundError(f"画像が見つかりません: {args.image}")

    records = []   # 変更: 画像ごとの記録（名前, 拡大領域の割合, 目標の拡大率）

    for n, path in enumerate(files):
        img = cv2.imread(path)            # BGR, uint8
        if img is None:
            print(f"[スキップ] 画像を読めません: {path}")
            continue
        name = os.path.splitext(os.path.basename(path))[0]

        # --- マップ作成と非一様縮小（時間を分けて測る）---
        t0 = time.perf_counter()
        region_map = get_expand_region(img,name,show_img=True)
        t1 = time.perf_counter()
        # 変更: この画像の拡大率を決める（--adaptive-expand がなければ --scale-expand のまま）
        s_e, p = decide_scale_expand(args, region_map)
        warp_kwargs["scale_expand"] = s_e
        # show_img=True: メッシュの可視化を debug_mesh/{name}_mesh.png に保存（時間に含まれる）
        # warp_kwargs: コマンドラインで指定した変形の強さ（--scale-expand など）
        warped, fmap, _ = nonuniform_resize(img, region_map, box_size,
                                            name=name, show_img=True, **warp_kwargs)
        t2 = time.perf_counter()
        uniform = resize_uniform(img, box_size)
        # 裏返りの領域を変形後画像に重ねた画像も保存する（debug_mesh/{name}_fold_overlay.png）
        #   メッシュ上の可視化（_mesh.png, _fold.png）は build_forward_map 側で保存済み
        save_fold_overlay(warped, fmap, name)
        print(f"[{name}] 元画像 {img.shape[1]}x{img.shape[0]} -> {warped.shape[1]}x{warped.shape[0]}, "
              f"拡大領域 {p * 100:.1f}%, 拡大率 {s_e:.3f}, 裏返り={fmap.n_fold}, "
              f"マップ作成 {t1 - t0:.2f}s, 非一様縮小 {t2 - t1:.2f}s（サイズの初回は分解を含む）")
        # 変更: 画像ごとの記録（テストには image_id がないので、ファイル名で残す）
        records.append({"file_name": os.path.basename(path),
                        "region": round(p, 6), "scale_expand": round(float(s_e), 6)})

        # --- 1枚目だけ: 変形しない設定の remap が一様縮小（cv2.resize）と一致するか ---
        #   これは remap 処理そのものの正しさを確かめる検証なので、指定した倍率とは無関係に
        #   scale_expand=scale_shrink=1.0（無変形）で固定する
        if n == 0:
            same, _, _ = nonuniform_resize(img, region_map, box_size,
                                           scale_expand=1.0, scale_shrink=1.0)
            diff = np.abs(same.astype(int) - uniform.astype(int))
            print(f"    無変形の remap と一様縮小の差: 最大 {diff.max()}, 平均 {diff.mean():.3f}（画素値 0〜255）")

        # --- 保存: 個別の画像（拡大して見る用）と並べた図 ---
        cv2.imwrite(os.path.join(args.out_dir, f"{name}_uniform.png"), uniform)
        cv2.imwrite(os.path.join(args.out_dir, f"{name}_warped.png"), warped)
        save_comparison(os.path.join(args.out_dir, f"{name}_remap_check.png"),
                        img, region_map, uniform, warped)
    print(f"保存先: {args.out_dir}（*_remap_check.png, *_uniform.png, *_warped.png）")

    # 変更: 目標の拡大率の分布と、画像ごとの記録（make_deformed_dataset.py と同じ内容）
    if records:
        print_scale_summary([r["scale_expand"] for r in records], args)
        csv_path = os.path.join(args.out_dir, "per_image.csv")
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["file_name", "region", "scale_expand"])
            writer.writeheader()
            writer.writerows(records)
        print(f"  画像ごとの記録: {csv_path}")


if __name__ == "__main__":
    main()
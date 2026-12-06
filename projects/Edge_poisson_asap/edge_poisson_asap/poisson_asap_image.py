"""
画像の非一様縮小（全体の手順7）と、比較用の一様縮小

  - warp_image        : 逆写像 (map_x, map_y) を使い、元画像から直接読み取って
                        非一様縮小した画像を作る（cv2.remap）
  - resize_uniform    : 比較用の一様縮小（同じ枠・同じ補間。mmdet の Resize と同じ処理）
  - nonuniform_resize : 1枚の画像について、マップ -> 順写像 -> 逆写像 -> remap をまとめて行う
  - edge_nonuniform_resize : 画像だけを渡すと、make_expand_region.get_expand_region で
                        マップを作ってから nonuniform_resize を行う（実際に使う入口）

【変更（3段階マップ対応）】
  - get_expand_region にマップの作り方を渡すようにした（edge_nonuniform_resize の引数 edgemap_mode と
    コマンドラインの --edgemap-mode）。get_expand_region へはキーワード引数 edgemap_mode として渡す。
      "binary": 0/1 の2値マップ（以前と同じ）
      "three" : 0(縮小) / 0.5(緩衝帯) / 1(拡大) の3段階マップ
    選択肢の名前は EDGEMAP_MODES で決めている。get_expand_region 側の名前と合わせること
    （bbox の --bbox-mode と区別しやすいよう、引数名を mode から edgemap-mode に変えた）
  - overlay_region: 緩衝帯を黄色で重ねるようにした
  - main の表示: 拡大・緩衝帯の割合を分けて出すようにした（mean だと 0.5 が半分として数えられるため）

nonuniform_resize(..., name=名前, show_img=True) とすると、メッシュの可視化を
poisson_asap_warp.DEBUG_DIR（debug_mesh/）に {名前}_mesh.png として保存する。

32 の倍数へのパディングはここでは行わない（検出器に入れる直前に mmdet 側で行う）。

動作確認 / make_deformed_dataset.py のデバッグ用（projects/Edge_poisson_asap/ で実行）:
    python -m edge_poisson_asap.poisson_asap_image --image 画像 [画像 ...] \
        [--edgemap-mode binary --scale-expand 2.0 --scale-shrink 0.5 --w-target 1.0 --w-asap 1.0 --thresh 0.5]
  --image には画像ファイルかフォルダを1つ以上指定する（フォルダなら中の画像を名前順に --limit 枚）。
  変形の強さ（--scale-expand など）は make_deformed_dataset.py と同じ引数・同じ既定値にしてあるので、
  データセットを作る前に、使う設定での変形・メッシュ・裏返りを数枚で下見するのに使える。
  結果の画像はこのファイルと同じ場所の deform_images/ に保存する（--out-dir で変更可）。
  メッシュの可視化は同じ場所の debug_mesh/ に保存する（poisson_asap_warp.DEBUG_DIR）。
"""
import argparse
import os
import time

import cv2
import numpy as np

# 同じパッケージ内のファイルを相対 import する
from .make_expand_region import get_expand_region      # 利用者のマップ作成（元画像 -> 0/1）
from .poisson_asap_warp import build_forward_map, compute_content_size, save_fold_overlay
from .poisson_asap_remap import build_inverse_map

# get_expand_region に渡すマップの作り方（--edgemap-mode の選択肢）
#   "binary": 0/1 の2値、"three": 0/0.5/1 の3段階
#   get_expand_region 側で使う名前と同じにしておくこと
EDGEMAP_MODES = ("binary", "three")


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
    region_map: get_expand_region(img, edgemap_mode=...) の出力。img と同じ (H, W) のマップ
                （0:縮小, 0.5:緩衝帯, 1:拡大。2値の 0/1 でもよい）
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


def edge_nonuniform_resize(img, box_size=(800, 800), edgemap_mode="binary", **kwargs):
    """
    画像だけを渡して非一様縮小する入口。
      1. get_expand_region(img, edgemap_mode=edgemap_mode) で元画像サイズのマップを作る（make_expand_region.py）
      2. nonuniform_resize でマップ -> 順写像 -> 逆写像 -> remap を行う
    img   : cv2.imread で読んだ元画像（BGR, uint8）
    edgemap_mode: マップの作り方。"binary"（0/1, 既定。以前と同じ）か "three"（0/0.5/1）
            （変更: 引数を追加。既定を "binary" にしたので、渡さない呼び出しは以前と同じ動き）
    kwargs: nonuniform_resize の引数（thresh, scale_expand, scale_shrink など）
    Returns: warped, fmap, (map_x, map_y), region_map
    """
    if edgemap_mode not in EDGEMAP_MODES:
        raise ValueError(f"edgemap_mode は {EDGEMAP_MODES} のどれかです（指定: {edgemap_mode}）")
    region_map = get_expand_region(img, edgemap_mode=edgemap_mode)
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
    """
    マップの 1（拡大領域）を赤、0.5（緩衝帯）を黄色で重ねた画像（確認用）。
    変更: 以前は astype(bool) で 0 以外をすべて赤にしていたが、それだと緩衝帯も
          拡大と同じ赤になるので、値ごとに色を分けた。
    """
    color = img.copy() if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    # (マップの値, BGR の色) の組ごとに重ねる
    for value, bgr in ((1.0, (0, 0, 255)),       # 拡大: 赤
                       (0.5, (0, 215, 255))):    # 緩衝帯: 黄
        mask = region_map == value
        paint = np.zeros_like(color)
        paint[:] = bgr
        color[mask] = (alpha * paint[mask] + (1 - alpha) * color[mask]).astype(np.uint8)
    return color


def save_comparison(path, img, region_map, uniform, warped):
    """元画像（拡大領域を赤、緩衝帯を黄で表示）、一様縮小、非一様縮小を横に並べて保存する"""
    import matplotlib
    matplotlib.use("Agg")   # 画面表示が使えない環境なのでファイルに保存する
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(24, 5))
    panels = [(overlay_region(img, region_map), "original + expand (red) / buffer (yellow)"),
              (uniform, f"uniform {uniform.shape[1]}x{uniform.shape[0]}"),
              (warped, f"poisson+ASAP {warped.shape[1]}x{warped.shape[0]}")]
    for ax, (im, title) in zip(axes, panels):
        ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))   # matplotlib は RGB
        ax.set_title(title)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=100)
    plt.close(fig)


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
    # --- マップの作り方（変更: 追加）---
    parser.add_argument("--edgemap-mode", choices=EDGEMAP_MODES, default="binary",
                        help="マップの作り方。binary: 0/1 の2値（既定）、three: 0/0.5/1 の3段階（緩衝帯あり）")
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
    print(f"変形の設定: box={box_size}, edgemap_mode={args.edgemap_mode}, thresh={args.thresh}, "
          f"scale_expand={args.scale_expand}, scale_shrink={args.scale_shrink}, "
          f"w_target={args.w_target}, w_asap={args.w_asap}")

    files = collect_images(args.image, args.limit)
    if not files:
        raise FileNotFoundError(f"画像が見つかりません: {args.image}")

    for n, path in enumerate(files):
        img = cv2.imread(path)            # BGR, uint8
        if img is None:
            print(f"[スキップ] 画像を読めません: {path}")
            continue
        name = os.path.splitext(os.path.basename(path))[0]

        # --- マップ作成と非一様縮小（時間を分けて測る）---
        t0 = time.perf_counter()
        # 変更: --edgemap-mode で指定したマップの作り方を渡す
        region_map = get_expand_region(img, name, show_img=True, edgemap_mode=args.edgemap_mode)
        t1 = time.perf_counter()
        # show_img=True: メッシュの可視化を debug_mesh/{name}_mesh.png に保存（時間に含まれる）
        # warp_kwargs: コマンドラインで指定した変形の強さ（--scale-expand など）
        warped, fmap, _ = nonuniform_resize(img, region_map, box_size,
                                            name=name, show_img=True, **warp_kwargs)
        t2 = time.perf_counter()
        uniform = resize_uniform(img, box_size)
        # 裏返りの領域を変形後画像に重ねた画像も保存する（debug_mesh/{name}_fold_overlay.png）
        #   メッシュ上の可視化（_mesh.png, _fold.png）は build_forward_map 側で保存済み
        save_fold_overlay(warped, fmap, name)
        # 拡大・緩衝帯の割合（元画像のマップでの割合）
        #   変更: 以前は region_map.mean() だったが、3段階では 0.5 が半分として数えられてしまうので値ごとに数える
        expand_pct = np.mean(region_map == 1) * 100
        buffer_pct = np.mean(region_map == 0.5) * 100
        print(f"[{name}] 元画像 {img.shape[1]}x{img.shape[0]} -> {warped.shape[1]}x{warped.shape[0]}, "
              f"拡大領域 {expand_pct:.1f}%, 緩衝帯 {buffer_pct:.1f}%, 裏返り={fmap.n_fold}, "
              f"マップ作成 {t1 - t0:.2f}s, 非一様縮小 {t2 - t1:.2f}s（サイズの初回は分解を含む）")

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


if __name__ == "__main__":
    main()
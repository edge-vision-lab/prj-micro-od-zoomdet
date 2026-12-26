"""
画像の非一様縮小（全体の手順7）と、比較用の一様縮小

  - warp_image        : 逆写像 (map_x, map_y) を使い、元画像から直接読み取って
                        非一様縮小した画像を作る（cv2.remap）
  - resize_uniform    : 比較用の一様縮小（同じ枠・同じ補間。mmdet の Resize と同じ処理）
  - nonuniform_resize : 1枚の画像について、マップ -> 順写像 -> 逆写像 -> remap をまとめて行う
  - edge_nonuniform_resize : 画像だけを渡すと、get_region_map でマップを作ってから
                        nonuniform_resize を行う（実際に使う入口）
  - get_region_map    : （変更: 追加）マップを作る大きさ（map_scale）まで画像を縮めてから
                        make_expand_region.get_expand_region でマップを作る
                        （変更: map_method="cgp" のときは cgp.expand_region_cgp でマップを作る）

【変更（手順5 の解き方の切り替え: ポアソン＋ASAP / 重み付きポアソン＋制約）】
  --solver で、変形の解き方を切り替える（nonuniform_resize の solver, weighted_opts）。
      asap     : これまでどおり ポアソン＋ASAP（既定）。--w-target, --w-asap を使う
      weighted : 重み付きポアソン＋追い越し禁止・4隅外積の制約（weighted/solver.py）。
                 --w-expand, --w-shrink, --w-mix（辺の重み）と --constraint などを使う。
                 --w-target, --w-asap は使わない
  weighted 用の引数を --solver asap と一緒に指定するとエラーにする（指定したつもりで使われないのを防ぐ。
  validate_solver_args）。引数は add_solver_args（make_deformed_dataset.py と共通）。

【変更（マップの作り方の切り替え: エッジ処理 / CGP）】
  map_method（コマンドラインでは --map-method）でマップの作り方を切り替える．
      edge : これまでどおり make_expand_region.get_expand_region（既定）
      cgp  : CGP で求めた前処理手順（cgp/expand_region_cgp.get_expand_region_cgp）
             手順と解像度は遺伝子JSON（--cgp-genome）で決まる．マップの大きさは遺伝子JSONの
             max_side, size_divisor（長辺800px など）になり，元画像とは違ってよい
             （nonuniform_resize は大きさの違うマップを受け付ける）．
  cgp のとき --map-scale は使わない（解像度を2か所で指定できると取り違えるので，両方あればエラー．
  validate_map_args）．cgp パッケージは map_method="cgp" のときだけ読み込むので，
  edge のときの動作・必要なファイルはこれまでと同じ．
  コマンドラインの引数は add_map_args（make_deformed_dataset.py と共通）に追加した．

【変更（マップを作る画像の大きさ）】
  これまではマップを常に元画像から作っていた。map_scale を指定すると、
  画像を「内容サイズ（一様縮小・非一様縮小の出力と同じ大きさ）× map_scale」に縮めてから
  マップを作る。
      map_scale = None : 元画像のまま（これまでと同じ。既定）
      map_scale = 1.0  : 内容サイズ（一様縮小した画像と同じ大きさ）
      map_scale = 2.0  : 内容サイズの2倍（元画像より大きくなる場合は元画像のまま）
      map_scale = 0.5  : 内容サイズの半分（マップは build_forward_map で内容サイズへ拡大される）
  元画像の大きさは build_forward_map に in_size で渡すので、内容サイズと src は変わらない。
  縮めた画像はマップを作るためだけに使い、remap は常に元画像から読み取る。
  コマンドラインでは --map-scale（make_deformed_dataset.py と共通。add_map_args）。

【変更（画像ごとの拡大率の削除）】
  画像ごとに拡大率を変える処理（--adaptive-expand など）と、その記録（per_image.csv、
  拡大率の分布の表示）はこのファイルから削除した。拡大率は全画像 --scale-expand で固定。

nonuniform_resize(..., name=名前, show_img=True) とすると、メッシュの可視化を
{名前}_mesh.png として保存する。保存先は save_dir で渡し、渡さなければ
poisson_asap_warp.DEBUG_DIR（debug_mesh/）。

【変更（確認用画像の保存先を1か所に）】
  動作確認（このファイルの main）では、--out-dir を親ディレクトリとして、マップ作成
  （get_expand_region）・メッシュ・裏返り・比較図のすべての確認用画像をそこに保存する。
  get_expand_region に save_dir を渡すので、make_expand_region.py 側にも
  save_dir 引数が必要（get_region_map を参照）。

32 の倍数へのパディングはここでは行わない（検出器に入れる直前に mmdet 側で行う）。

動作確認 / make_deformed_dataset.py のデバッグ用（projects/Edge_poisson_asap/ で実行）:
    python -m edge_poisson_asap.poisson_asap_image --image 画像 [画像 ...] \
        [--scale-expand 2.0 --scale-shrink 0.5 --w-target 1.0 --w-asap 1.0 --thresh 0.5]
        [--map-scale 1.0]   # マップを作る画像の大きさ（内容サイズに対する倍率。変更: 追加）
        [--solver weighted --w-expand 10 --constraint both]   # 重み付きポアソン＋制約（変更: 追加）
    python -m edge_poisson_asap.poisson_asap_image --image ../../data/SeaDronesSee/images/val --limit 3 \
         --out-dir ../../work_dirs/yolox_tiny_sds/eval_yolox_tiny_sds_poisson_asap_2-05/test_images/
    （変更）CGP のマップで下見する場合は --map-method cgp --cgp-genome 遺伝子JSON を付ける
            （--map-scale は付けない）
  --image には画像ファイルかフォルダを1つ以上指定する（フォルダなら中の画像を名前順に --limit 枚）。
  変形の強さ（--scale-expand など）は make_deformed_dataset.py と同じ引数・同じ既定値にしてあるので、
  データセットを作る前に、使う設定での変形・メッシュ・裏返りを数枚で下見するのに使える。
  結果の画像とメッシュ・裏返り・マップの確認用画像は、すべて --out-dir に保存する
  （既定はこのファイルと同じ場所の deform_images/）。
"""
import argparse
import os
import time

import cv2
import numpy as np

# 同じパッケージ内のファイルを相対 import する
from .make_expand_region import get_expand_region      # 利用者のマップ作成（画像 -> 0/1）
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

    interpolation: 元画像の画素の間を読むときの補間。既定はバイリニア補間（一様縮小と同じ）。
    borderMode   : 参照先は外周固定のため元画像の内側に収まるが、画素の端ぎりぎりを
                   読むときに外側の値が混ざらないよう、端の画素を延長して使う。
    注意: 縮小領域では元画像を数画素おきに読むので、バイリニア補間では間の画素の情報が
          使われず、細かい模様がギザギザになる（エイリアシング）ことがある。
    """
    return cv2.remap(img, map_x, map_y, interpolation=interpolation,
                     borderMode=cv2.BORDER_REPLICATE)


def resize_uniform(img, box_size=(800, 800), interpolation=cv2.INTER_LINEAR):
    """
    比較用の一様縮小。非一様縮小と同じ枠・同じ丸め方で内容サイズを決め、cv2.resize で縮小する。
    （mmdet の Resize(keep_ratio=True) も cv2.resize のバイリニア補間を使う）
    """
    in_h, in_w = img.shape[:2]
    out_h, out_w, _ = compute_content_size(in_h, in_w, box_size)
    return cv2.resize(img, (out_w, out_h), interpolation=interpolation)


def nonuniform_resize(img, region_map, box_size=(800, 800), thresh=0.5,
                      scale_expand=2.0, scale_shrink=0.5, w_target=1.0, w_asap=1.0,
                      inverse_method="fast", interpolation=cv2.INTER_LINEAR,
                      name=None, show_img=False, save_dir=None,
                      solver="asap", weighted_opts=None):
    """
    1枚の画像を非一様縮小する（手順2〜7をまとめて実行）。
    img       : 元画像 (H, W) または (H, W, C)
    region_map: 0/1 マップ。get_expand_region(img) の出力（img と同じ大きさ）か、
                （変更）get_region_map で縮めた画像から作ったマップ（大きさは img と違ってよい）
    name      : 可視化画像のファイル名に使う名前（show_img=True のとき）
    show_img  : True のとき、メッシュの可視化を {save_dir}/{name}_mesh.png に保存する
    save_dir  : （変更: 追加）可視化の保存先（親ディレクトリ）。None なら poisson_asap_warp.DEBUG_DIR
    solver, weighted_opts: （変更: 追加）手順5 の解き方（build_forward_map にそのまま渡す）
    Returns:
      warped : 非一様縮小した画像（内容サイズ）
      fmap   : ForwardMap（順写像。正解ボックスの変換に使う）
      maps   : (map_x, map_y) 逆写像（検出結果を元画像の座標に戻すのに使う）
    """
    # 変更: マップの大きさが元画像と同じという制限をなくした（縮めた画像から作ったマップも受け付ける）。
    #       代わりに、縦横比が元画像と大きく違うマップ（別の画像のマップなど）だけを弾く
    check_map_aspect(region_map, img)
    # 手順2〜5: 順写像（各ノードの元画像上の位置 src と、変形後の位置 dst）
    #   show_img=True ならメッシュ作成側（poisson_asap_warp）で可視化を保存する
    #   変更: 元画像の大きさを in_size で渡す（内容サイズと src はマップではなく元画像から決める）
    fmap = build_forward_map(region_map, box_size, thresh, scale_expand, scale_shrink,
                             w_target, w_asap, name=name, show_img=show_img,
                             in_size=img.shape[:2], save_dir=save_dir,   # 変更: 保存先も渡す
                             solver=solver, weighted_opts=weighted_opts)  # 変更: 解き方も渡す
    # 手順6: 逆写像（出力の各画素が読む元画像の座標）
    map_x, map_y = build_inverse_map(fmap, method=inverse_method)
    # 手順7: 元画像から読み取って非一様縮小
    warped = warp_image(img, map_x, map_y, interpolation)
    return warped, fmap, (map_x, map_y)


# ===========================================================================
# （変更: 追加）マップを作る画像の大きさ
# ===========================================================================
def map_input_size(in_h, in_w, box_size=(800, 800), map_scale=None):
    """
    マップを作る画像の大きさ (高さ, 幅) を決める。
      map_scale = None : 元画像の大きさ（これまでと同じ）
      map_scale = s    : 内容サイズ × s（丸め方は compute_content_size と同じ int(x + 0.5)）
                         元画像より大きくなる場合は元画像の大きさで止める
                         （元画像にない細かさは作れず、拡大しても計算が増えるだけのため）
    """
    if map_scale is None:
        return in_h, in_w
    if map_scale <= 0:
        raise ValueError(f"map_scale は正の値である必要があります（{map_scale}）")
    out_h, out_w, _ = compute_content_size(in_h, in_w, box_size)
    map_h = max(1, int(out_h * map_scale + 0.5))
    map_w = max(1, int(out_w * map_scale + 0.5))
    if map_h >= in_h or map_w >= in_w:
        return in_h, in_w
    return map_h, map_w


def make_map_input(img, box_size=(800, 800), map_scale=None):
    """
    マップを作るために、元画像を map_input_size の大きさへ縮める。
    縮小にはエリア補間（cv2.INTER_AREA）を使う。バイリニア補間（一様縮小と同じ）で大きく縮めると
    画素を飛ばして読むためギザギザ（エイリアシング）が出て、偽のエッジが増えるおそれがあるため。
    （一様縮小した画像と全く同じものからマップを作りたい場合は INTER_LINEAR に変える）
    大きさが元画像と同じなら、元画像をそのまま返す（コピーしない）。
    """
    in_h, in_w = img.shape[:2]
    map_h, map_w = map_input_size(in_h, in_w, box_size, map_scale)
    if (map_h, map_w) == (in_h, in_w):
        return img
    return cv2.resize(img, (map_w, map_h), interpolation=cv2.INTER_AREA)


def get_region_map(img, box_size=(800, 800), map_scale=None, name=None, show_img=False,
                   save_dir=None, map_method="edge", cgp_genome=None):
    """
    map_scale の大きさまで縮めた画像から、get_expand_region でマップを作る。
    img      : 元画像（BGR, uint8）
    name, show_img: get_expand_region にそのまま渡す（確認用の画像の保存）
    save_dir : （変更: 追加）確認用の画像の保存先（親ディレクトリ）。get_expand_region に渡す。
               None のときは渡さない（get_expand_region の既定の保存先のまま。
               make_expand_region.py を直す前でも動くようにするため）
    map_method: （変更: 追加）"edge"（既定。これまでどおり）または "cgp"
    cgp_genome: （変更: 追加）map_method="cgp" のときの遺伝子JSONのパス
    Returns: 0/1 マップ（大きさは map_input_size のもの。cgp なら遺伝子JSONの解像度。元画像と違ってよい）
    """
    # 変更: CGP のときは遺伝子JSONの解像度で作る（map_scale は使わない。validate_map_args で確認済み）
    if map_method == "cgp":
        # cgp パッケージは使うときだけ読み込む（edge のときは不要なため）
        from cgp.expand_region_cgp import get_expand_region_cgp
        return get_expand_region_cgp(img, cgp_genome, name, show_img=show_img, save_dir=save_dir)

    map_img = make_map_input(img, box_size, map_scale)
    # name を渡さないときは、get_expand_region の既定の引数のまま呼ぶ（これまでの呼び方と同じ）
    if name is None:
        return get_expand_region(map_img)
    if save_dir is None:
        return get_expand_region(map_img, name, show_img=show_img)
    # 変更: 保存先を渡す（make_expand_region.py の get_expand_region に save_dir 引数が必要）
    return get_expand_region(map_img, name, show_img=show_img, save_dir=save_dir)


def check_map_aspect(region_map, img, tol=0.05):
    """
    マップの縦横比が元画像とほぼ同じかを確かめる（大きさは違ってよい）。
    丸めで 1 画素ずれる分は許すよう、比の差が tol（既定 5%）を超えたときだけエラーにする。
    （4:3 と 16:9 の取り違えは約 33% の差になるので、これで弾ける）
    """
    if region_map.ndim != 2:
        raise ValueError(f"マップは2次元 (H, W) である必要があります（実際: {region_map.shape}）")
    mh, mw = region_map.shape
    ih, iw = img.shape[:2]
    if abs((mw / mh) / (iw / ih) - 1.0) > tol:
        raise ValueError(f"マップ {mw}x{mh} と画像 {iw}x{ih} の縦横比が違います")


def edge_nonuniform_resize(img, box_size=(800, 800), map_scale=None, map_method="edge",
                           cgp_genome=None, **kwargs):
    """
    画像だけを渡して非一様縮小する入口。
      1. get_region_map で 0/1 マップを作る（中で get_expand_region を呼ぶ。make_expand_region.py）
      2. nonuniform_resize でマップ -> 順写像 -> 逆写像 -> remap を行う
    img      : cv2.imread で読んだ元画像（BGR, uint8）
    map_scale: （変更: 追加）マップを作る画像の大きさ（内容サイズに対する倍率）。None なら元画像のまま
    map_method, cgp_genome: （変更: 追加）マップの作り方（get_region_map を参照）
    kwargs   : nonuniform_resize の引数（thresh, scale_expand, scale_shrink など）
    Returns: warped, fmap, (map_x, map_y), region_map
    """
    # 変更: map_scale の大きさまで縮めてからマップを作る（None ならこれまでどおり元画像から）
    validate_map_args(map_method, map_scale, cgp_genome)   # 変更: 組み合わせの確認
    region_map = get_region_map(img, box_size, map_scale,
                                map_method=map_method, cgp_genome=cgp_genome)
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
    マップの 1（拡大領域）を赤く重ねた画像（確認用）。
    （変更）マップが縮めた画像から作られていて大きさが違うときは、最近傍補間（0/1 のまま
    一番近い画素の値を使う）で元画像の大きさへ広げてから重ねる。
    """
    color = img.copy() if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    red = np.zeros_like(color)
    red[..., 2] = 255   # BGR の R
    if region_map.shape[:2] != color.shape[:2]:
        region_map = cv2.resize(region_map.astype(np.uint8), (color.shape[1], color.shape[0]),
                                interpolation=cv2.INTER_NEAREST)
    mask = region_map.astype(bool)
    color[mask] = (alpha * red[mask] + (1 - alpha) * color[mask]).astype(np.uint8)
    return color


def save_comparison(path, img, region_map, uniform, warped):
    """元画像（拡大領域を赤で表示）、一様縮小、非一様縮小を横に並べて保存する"""
    import matplotlib
    matplotlib.use("Agg")   # 画面表示が使えない環境なのでファイルに保存する
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(24, 5))
    # 変更: マップを作った大きさもタイトルに出す（元画像と違う大きさで作ったかがわかるように）
    panels = [(overlay_region(img, region_map),
               f"original + expand region (red, map {region_map.shape[1]}x{region_map.shape[0]})"),
              (uniform, f"uniform {uniform.shape[1]}x{uniform.shape[0]}"),
              (warped, f"poisson+ASAP {warped.shape[1]}x{warped.shape[0]}")]
    for ax, (im, title) in zip(axes, panels):
        ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))   # matplotlib は RGB
        ax.set_title(title)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=100)
    plt.close(fig)


def add_map_args(parser):
    """
    （変更: 追加）マップを作る画像の大きさの引数。make_deformed_dataset.py でも同じものを使う。
    """
    parser.add_argument("--map-scale", type=float, default=None,
                        help="マップを作る画像の大きさ（内容サイズに対する倍率。1.0 = 一様縮小と同じ大きさ）。"
                             "指定しなければ元画像のまま（これまでと同じ）。--map-method cgp では使わない")
    # 変更: マップの作り方の切り替え（エッジ処理 / CGP）
    parser.add_argument("--map-method", choices=("edge", "cgp"), default="edge",
                        help="マップの作り方。edge: エッジ処理（get_expand_region、既定）/ "
                             "cgp: CGP で求めた前処理手順（--cgp-genome の遺伝子JSONを使う）")
    parser.add_argument("--cgp-genome", default=None,
                        help="--map-method cgp のときの遺伝子JSON（train.py の best_val_genome.json など）。"
                             "マップを作る解像度もこの中の設定で決まる")


def validate_map_args(map_method, map_scale, cgp_genome):
    """
    （変更: 追加）マップの作り方の引数の組み合わせを確かめる。
      - cgp なのに遺伝子JSONが無い / 見つからない -> エラー
      - cgp なのに map_scale がある -> エラー（解像度は遺伝子JSONで決まるので、取り違え防止）
      - edge なのに遺伝子JSONがある -> エラー（指定したつもりで使われないのを防ぐ）
    """
    if map_method == "cgp":
        if cgp_genome is None:
            raise ValueError("--map-method cgp では --cgp-genome（遺伝子JSON）が必要です")
        if not os.path.isfile(cgp_genome):
            raise FileNotFoundError(f"遺伝子JSONが見つかりません: {cgp_genome}")
        if map_scale is not None:
            raise ValueError("--map-method cgp では --map-scale は使いません"
                             "（マップの解像度は遺伝子JSONの max_side, size_divisor で決まる）")
    elif cgp_genome is not None:
        raise ValueError("--cgp-genome は --map-method cgp のときだけ指定してください")


# ===========================================================================
# （変更: 追加）手順5 の解き方（solver）の引数
# ===========================================================================
# weighted 用の引数の名前と、指定しなかったときの値（deform_mesh_weighted の既定値と同じ）
WEIGHTED_DEFAULTS = {"w_expand": 1.0, "w_shrink": 1.0, "w_mix": None, "constraint": "both",
                     "min_area_ratio": 0.05, "min_edge_ratio": 0.1, "tile": 16, "margin": 6}


def add_solver_args(parser):
    """
    （変更: 追加）手順5 の解き方の引数。make_deformed_dataset.py でも同じものを使う。
    weighted 用の引数は既定値を None にしておき、指定されたかどうかを区別できるようにする
    （--solver asap なのに指定されたらエラーにするため。既定値は solver_kwargs で入れる）。
    """
    parser.add_argument("--solver", choices=("asap", "weighted"), default="asap",
                        help="変形の解き方。asap: ポアソン＋ASAP（既定。これまでどおり）/ "
                             "weighted: 重み付きポアソン＋追い越し禁止・4隅外積の制約")
    parser.add_argument("--w-expand", type=float, default=None,
                        help="[weighted] 両端が拡大ノードの辺の重み（既定 1.0）")
    parser.add_argument("--w-shrink", type=float, default=None,
                        help="[weighted] 両端が縮小ノードの辺の重み（既定 1.0）")
    parser.add_argument("--w-mix", type=float, default=None,
                        help="[weighted] 種類の違う辺（拡大と縮小の境目・外周に接する辺）の重み。"
                             "指定しなければ --w-shrink と同じ（パターンA）")
    parser.add_argument("--constraint", choices=("none", "order", "cross", "both"), default=None,
                        help="[weighted] 制約。none: なし / order: 追い越し禁止 / cross: 4隅外積 / "
                             "both: 両方（既定）")
    parser.add_argument("--min-area-ratio", type=float, default=None,
                        help="[weighted] 4隅の外積の下限（変形前は 1。既定 0.05）")
    parser.add_argument("--min-edge-ratio", type=float, default=None,
                        help="[weighted] 追い越し禁止で、隣どうしの最小の間隔（変形前は 1。既定 0.1）")
    parser.add_argument("--window-tile", type=int, default=None,
                        help="[weighted] 制約を解き直す窓の区画の大きさ（セル数。既定 16）")
    parser.add_argument("--window-margin", type=int, default=None,
                        help="[weighted] 窓の余白（セル数。既定 6）")


def _given_weighted_args(args):
    """weighted 用の引数のうち、コマンドラインで指定されたもの（値が None でないもの）"""
    names = {"w_expand": args.w_expand, "w_shrink": args.w_shrink, "w_mix": args.w_mix,
             "constraint": args.constraint, "min_area_ratio": args.min_area_ratio,
             "min_edge_ratio": args.min_edge_ratio, "tile": args.window_tile,
             "margin": args.window_margin}
    return {k: v for k, v in names.items() if v is not None}


def validate_solver_args(args):
    """（変更: 追加）--solver asap なのに weighted 用の引数が指定されていたらエラーにする"""
    given = _given_weighted_args(args)
    if args.solver == "asap" and given:
        raise ValueError(f"weighted 用の引数 {sorted(given)} は --solver weighted のときだけ指定してください")


def solver_kwargs(args):
    """
    （変更: 追加）nonuniform_resize に渡す solver, weighted_opts を引数から作る。
    weighted のときは、指定されなかった引数に既定値（WEIGHTED_DEFAULTS）を入れる。
    """
    if args.solver == "asap":
        return {"solver": "asap", "weighted_opts": None}
    opts = dict(WEIGHTED_DEFAULTS)
    opts.update(_given_weighted_args(args))
    return {"solver": "weighted", "weighted_opts": opts}


def describe_solver(kwargs, w_target, w_asap):
    """（変更: 追加）解き方の設定を1行で表す（ログの最初に出す用）"""
    if kwargs["solver"] == "asap":
        return f"解き方: ポアソン＋ASAP（w_target={w_target}, w_asap={w_asap}）"
    return f"解き方: 重み付きポアソン＋制約（{kwargs['weighted_opts']}。w_target, w_asap は使わない）"


def describe_solve_info(fmap):
    """（変更: 追加）weighted の解き方の記録を1行の文字列にする（asap なら空文字）"""
    info = fmap.solve_info
    if info is None:
        return ""
    return (f", 制約: 違反 {info['n_bad_before']}->{info['n_bad_after']} 箇所, 窓 {info['n_windows']}, "
            f"時間 {info['time_unconstrained']:.1f}+{info['time_constrained']:.1f}s")


def describe_map_scale(map_scale):
    """（変更: 追加）マップを作る大きさの設定を1行で表す（ログの最初に出す用）"""
    if map_scale is None:
        return "マップを作る画像: 元画像のまま"
    return f"マップを作る画像: 内容サイズ x {map_scale}（元画像を超える場合は元画像のまま）"


def describe_map_method(map_method, map_scale, cgp_genome):
    """
    （変更: 追加）マップの作り方と大きさの設定を文字列にする（ログの最初に出す用）。
    cgp のときは遺伝子JSONの場所・世代・解像度・処理手順を出す。
    """
    if map_method == "cgp":
        from cgp.expand_region_cgp import describe_cgp_map   # 使うときだけ読み込む
        return "マップの作り方: CGP\n" + describe_cgp_map(cgp_genome)
    return "マップの作り方: エッジ処理（get_expand_region）\n" + describe_map_scale(map_scale)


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
                        help="マップ縮小時の閾値。エリア補間で求めた拡大領域の割合がこれ以上なら拡大")
    parser.add_argument("--scale-expand", type=float, default=2.0,
                        help="拡大領域のセルを何倍にするかの目標倍率（既定 2.0）")
    parser.add_argument("--scale-shrink", type=float, default=0.5,
                        help="縮小領域のセルを何倍にするかの目標倍率（既定 0.5）")
    parser.add_argument("--w-target", type=float, default=1.0,
                        help="目標倍率を優先する強さ（大きいほど倍率どおりに変形）")
    parser.add_argument("--w-asap", type=float, default=1.0,
                        help="形のゆがみを抑える強さ（大きいほど裏返りにくいが倍率は甘くなる）")
    add_map_args(parser)        # 変更: マップを作る画像の大きさの引数
    add_solver_args(parser)     # 変更: 手順5 の解き方（asap / weighted）の引数
    parser.add_argument("--out-dir",
                        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "deform_images"),
                        help="結果の保存先。既定はこのファイルと同じ場所の deform_images/")
    return parser.parse_args()


def main():
    args = parse_args()
    # 変更: マップの作り方の引数を先に確かめる（cgp なのに遺伝子JSONが無い、など）
    validate_map_args(args.map_method, args.map_scale, args.cgp_genome)
    validate_solver_args(args)   # 変更: --solver asap に weighted 用の引数を付けていないか
    box_size = tuple(args.box)
    os.makedirs(args.out_dir, exist_ok=True)
    # nonuniform_resize に渡す変形の設定を1つにまとめる（無変形チェック以外は常にこれを使う）
    #   変更: 手順5 の解き方（solver, weighted_opts）も入れる
    solver_kw = solver_kwargs(args)
    warp_kwargs = dict(thresh=args.thresh, scale_expand=args.scale_expand,
                       scale_shrink=args.scale_shrink, w_target=args.w_target,
                       w_asap=args.w_asap, **solver_kw)
    # どの設定で動かしているかを最初に出す（デバッグ用。make_deformed_dataset.py と見比べやすく）
    print(f"変形の設定: box={box_size}, thresh={args.thresh}, "
          f"scale_expand={args.scale_expand}, scale_shrink={args.scale_shrink}, "
          f"w_target={args.w_target}, w_asap={args.w_asap}")
    # 変更: マップの作り方と大きさ（cgp なら遺伝子JSONの処理手順も）
    print(describe_map_method(args.map_method, args.map_scale, args.cgp_genome))
    print(describe_solver(solver_kw, args.w_target, args.w_asap))   # 変更: 解き方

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
        # 変更: --map-scale の大きさまで縮めてからマップを作る（縮める時間もマップ作成に含める）
        #       確認用の画像は --out-dir に保存する（変更: 保存先を1か所に）
        #       変更: --map-method cgp なら遺伝子JSONの手順で作る
        region_map = get_region_map(img, box_size, args.map_scale, name, show_img=True,
                                    save_dir=args.out_dir, map_method=args.map_method,
                                    cgp_genome=args.cgp_genome)
        t1 = time.perf_counter()
        # show_img=True: メッシュの可視化を {out-dir}/{name}_mesh.png に保存（時間に含まれる）
        # warp_kwargs: コマンドラインで指定した変形の強さ（--scale-expand など）
        warped, fmap, _ = nonuniform_resize(img, region_map, box_size,
                                            name=name, show_img=True, save_dir=args.out_dir,
                                            **warp_kwargs)
        t2 = time.perf_counter()
        uniform = resize_uniform(img, box_size)
        # 裏返りの領域を変形後画像に重ねた画像も保存する（{out-dir}/{name}_fold_overlay.png）
        #   メッシュ上の可視化（_mesh.png, _fold.png）は build_forward_map 側で保存済み
        save_fold_overlay(warped, fmap, name, save_dir=args.out_dir)   # 変更: 保存先を --out-dir に
        # 変更: マップを作った大きさも出す
        # 変更: 拡大領域の割合 p（マップの 1 の画素の割合）も出す
        p = np.count_nonzero(region_map) / region_map.size
        print(f"[{name}] 元画像 {img.shape[1]}x{img.shape[0]} -> {warped.shape[1]}x{warped.shape[0]}, "
              f"マップ {region_map.shape[1]}x{region_map.shape[0]}, p={p:.3f}, 裏返り={fmap.n_fold}, "
              f"マップ作成 {t1 - t0:.2f}s, 非一様縮小 {t2 - t1:.2f}s（サイズの初回は分解を含む）"
              f"{describe_solve_info(fmap)}")   # 変更: weighted なら制約の記録も出す

        # --- 1枚目だけ: 変形しない設定の remap が一様縮小（cv2.resize）と一致するか ---
        #   これは remap 処理そのものの正しさを確かめる検証なので、指定した倍率とは無関係に
        #   scale_expand=scale_shrink=1.0（無変形）で固定する
        if n == 0:
            #   変更: 解き方も指定のものにそろえる（asap の行列の分解を余計に作らないため）
            same, _, _ = nonuniform_resize(img, region_map, box_size,
                                           scale_expand=1.0, scale_shrink=1.0, **solver_kw)
            diff = np.abs(same.astype(int) - uniform.astype(int))
            print(f"    無変形の remap と一様縮小の差: 最大 {diff.max()}, 平均 {diff.mean():.3f}（画素値 0〜255）")

        # --- 保存: 個別の画像（拡大して見る用）と並べた図 ---
        cv2.imwrite(os.path.join(args.out_dir, f"{name}_uniform.png"), uniform)
        cv2.imwrite(os.path.join(args.out_dir, f"{name}_warped.png"), warped)
        save_comparison(os.path.join(args.out_dir, f"{name}_remap_check.png"),
                        img, region_map, uniform, warped)
    # 変更: メッシュ・裏返り・マップの確認用画像も同じ場所に保存される
    print(f"保存先: {args.out_dir}（*_remap_check.png, *_uniform.png, *_warped.png, "
          f"*_mesh.png, *_fold.png, *_fold_overlay.png, マップの確認用画像）")


if __name__ == "__main__":
    main()
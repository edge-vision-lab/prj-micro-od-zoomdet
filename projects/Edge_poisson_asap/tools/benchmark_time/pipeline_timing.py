"""
非一様縮小の処理時間を、段階ごとに分けて測るための関数（benchmark_pipeline.py から使う）

測る段階（1枚あたり）:
  map          : マップ作成（get_region_map。エッジ処理 / CGP）
  forward      : 順写像（build_forward_map。変形の連立方程式を解く部分）
  inverse_map  : 逆写像（build_inverse_map。出力の各画素が読む元画像の座標）
  remap        : 画像の再サンプリング（warp_image = cv2.remap）
  detect       : 検出器の推論（バッチ1。test パイプラインの前処理と、結果を CPU へ移すところまで）
  inverse_bbox : 検出結果を元画像の座標へ戻す（box_transform.inverse_bbox）
  uniform      : 比較用。一様縮小の検出器に元画像を渡したときの推論（mmdet の Resize を含む）

nonuniform_resize（poisson_asap_image.py）は「順写像 -> 逆写像 -> remap」をまとめて行うので、
ここでは同じ処理を同じ順番・同じ引数で1段ずつ呼び、それぞれの時間を測る。
（処理の中身は nonuniform_resize と同じ。可視化の保存は時間に入れないため行わない）

置き場所: projects/Edge_poisson_asap/tools/benchmark_time/pipeline_timing.py
         （変更: tools/ から tools/benchmark_time/ へ移動。中身の処理は変更なし）
"""
import time

import numpy as np


# ===========================================================================
# 時間の測り方
# ===========================================================================
def sync_cuda():
    """
    GPU の処理が終わるまで待つ。
    GPU は非同期に動くため、待たずに時計を止めると、GPU の処理が終わる前の時間になってしまう。
    torch がない・GPU がない場合は何もしない。
    """
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except ImportError:
        pass


def timed(fn, *args, **kwargs):
    """fn(*args, **kwargs) を実行し、(戻り値, かかった秒数) を返す（前後で GPU の完了を待つ）"""
    sync_cuda()
    t0 = time.perf_counter()
    out = fn(*args, **kwargs)
    sync_cuda()
    return out, time.perf_counter() - t0


# ===========================================================================
# 非一様縮小（マップ作成 -> 順写像 -> 逆写像 -> remap）
# ===========================================================================
def time_warp(img, box_size, map_kw, warp_kw):
    """
    1枚の画像を非一様縮小し、段階ごとの時間を測る。
    img    : 元画像（BGR, uint8）。読み込み（cv2.imread）の時間は含めない
    map_kw : マップの作り方 {"map_scale", "map_method", "cgp_genome"}
    warp_kw: 変形の設定 {"thresh", "scale_expand", "scale_shrink", "w_target", "w_asap",
                        "inverse_method", "solver", "weighted_opts"}
    Returns:
      times  : {"map", "forward", "inverse_map", "remap"}（秒）
      outputs: {"warped", "maps", "p", "n_fold"}（検出と逆変換、記録に使う）
    """
    from edge_poisson_asap.poisson_asap_image import get_region_map, check_map_aspect, warp_image
    from edge_poisson_asap.poisson_asap_warp import build_forward_map
    from edge_poisson_asap.poisson_asap_remap import build_inverse_map

    # マップ作成（map_scale までの縮小、または CGP の手順も含む）
    region_map, t_map = timed(get_region_map, img, box_size, map_kw["map_scale"],
                              map_method=map_kw["map_method"], cgp_genome=map_kw["cgp_genome"])
    # マップの縦横比の確認（nonuniform_resize と同じ。時間はほぼ0なので測らない）
    check_map_aspect(region_map, img)
    # 順写像: 変形の連立方程式を解く（nonuniform_resize と同じ引数。可視化はしない）
    fmap, t_fwd = timed(build_forward_map, region_map, box_size, warp_kw["thresh"],
                        warp_kw["scale_expand"], warp_kw["scale_shrink"],
                        warp_kw["w_target"], warp_kw["w_asap"],
                        name=None, show_img=False, in_size=img.shape[:2], save_dir=None,
                        solver=warp_kw["solver"], weighted_opts=warp_kw["weighted_opts"])
    # 逆写像: 出力の各画素が読む元画像の座標
    (map_x, map_y), t_inv = timed(build_inverse_map, fmap, method=warp_kw["inverse_method"])
    # 画像の再サンプリング（元画像から読み取って非一様縮小した画像を作る）
    warped, t_remap = timed(warp_image, img, map_x, map_y)

    times = {"map": t_map, "forward": t_fwd, "inverse_map": t_inv, "remap": t_remap}
    outputs = {"warped": warped, "maps": (map_x, map_y),
               "p": np.count_nonzero(region_map) / region_map.size,   # 拡大領域の割合
               "n_fold": fmap.n_fold}                                   # 裏返りの数
    return times, outputs


# ===========================================================================
# 検出器
# ===========================================================================
def build_array_pipeline(model):
    """
    画像の配列（読み込み済みの画像）を受け取る test パイプラインを1回だけ作る。
    inference_detector は test_pipeline を渡さないと呼ぶたびに作り直すので、
    その時間が推論の時間に混ざらないよう、先に作っておく
    （作り方は mmdet 3.x の inference_detector の中と同じ: 先頭の読み込みを配列用に替える）。
    """
    from mmcv.transforms import Compose
    from mmdet.utils import get_test_pipeline_cfg
    pipeline_cfg = get_test_pipeline_cfg(model.cfg.copy())
    pipeline_cfg[0]["type"] = "mmdet.LoadImageFromNDArray"
    return Compose(pipeline_cfg)


def detect_xywh(model, img, pipeline):
    """
    画像1枚（配列）で推論し、検出のボックスを COCO の [x, y, w, h] で返す。
    結果を CPU（numpy）へ移すところまでを推論に含める（実際に使うにはここまで必要なため）。
    """
    from mmdet.apis import inference_detector
    inst = inference_detector(model, img, test_pipeline=pipeline).pred_instances
    xyxy = inst.bboxes.cpu().numpy()
    return np.c_[xyxy[:, :2], xyxy[:, 2:] - xyxy[:, :2]]   # x1y1x2y2 -> xywh（deformed_predict.detect と同じ）


def time_inverse_bbox(boxes, maps, box_method):
    """
    検出結果を逆写像で元画像の座標へ戻し、その時間を測る。
    box_method: (bbox_mode, n_per_side)。deformed_predict.run_detection と同じ渡し方
    検出が0個なら戻す処理を呼ばない（run_detection と同じ）ので、時間は0とする。
    """
    from edge_poisson_asap.box_transform import inverse_bbox
    if len(boxes) == 0:
        return boxes, 0.0
    return timed(inverse_bbox, boxes, *maps, *box_method)


# ===========================================================================
# 集計と保存
# ===========================================================================
def median_row(reps, keys):
    """同じ画像を繰り返し測った結果（dict のリスト）から、段階ごとの中央値を取る"""
    return {k: float(np.median([r[k] for r in reps])) for k in keys if k in reps[0]}


def summarize(rows, keys):
    """
    全画像の結果から、段階ごとの 平均・中央値・最小・最大（ミリ秒）の表を文字列で返す。
    rows に入っていない段階（検出器を指定しなかった場合など）は飛ばす。
    """
    lines = [f"{'段階':<14}{'平均[ms]':>12}{'中央値[ms]':>12}{'最小[ms]':>12}{'最大[ms]':>12}"]
    for k in keys:
        vals = np.array([r[k] for r in rows if k in r]) * 1000.0   # 秒 -> ミリ秒
        if len(vals) == 0:
            continue
        lines.append(f"{k:<14}{vals.mean():>12.1f}{np.median(vals):>12.1f}"
                     f"{vals.min():>12.1f}{vals.max():>12.1f}")
    return "\n".join(lines)


def write_csv(path, rows, keys, info_keys):
    """1枚ごとの結果を CSV に保存する（時間はミリ秒。info_keys は画像名などの情報の列）"""
    import csv
    cols = info_keys + [k for k in keys if any(k in r for r in rows)]
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(cols)
        for r in rows:
            writer.writerow([r.get(c, "") if c in info_keys else f"{r[c] * 1000.0:.2f}" if c in r else ""
                             for c in cols])
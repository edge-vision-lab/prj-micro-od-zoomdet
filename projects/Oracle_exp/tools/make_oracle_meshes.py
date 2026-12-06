"""
tools/make_oracle_meshes.py

--save-mesh を付けずに作ったオラクル拡大のデータセットに、あとから逆写像（メッシュ）を足すツール（応急処置）。
画像は作り直さず、逆写像だけを {split}/meshes/{元の名前}.npz に保存する（val だけでよい）。

作り方:
  objects.csv には物体の位置やずらす量が入っていないので、そこからはメッシュを作れない。
  代わりに、データセットを作ったときの settings.json（引数すべて）と元の正解 json を読み、
  make_oracle_dataset.py と同じ関数（oracle/warp_maps.py の compute_layout_and_maps）で
  配置と逆写像を計算し直す。入力と設定が同じなら、結果も同じになる。

作り直したものが本当に同じかの確認（すべてログに出す）:
  1. 配置の一致: 計算し直したクラスタの記録（members, dst, parts）を、保存済みの transforms.json と比べる。
     ずれ（dst, parts の差の最大値[px]）が --dst-tol を超えた画像は「不一致」として数える
  2. 画像の一致（--check-images N のとき、先頭 N 枚）: 作り直した逆写像で元画像を変形し、
     保存済みの PNG と画素値を比べる（元画像を読むので少し時間がかかる）
  3. 正解の往復: 変形後の正解（annotations.json）を、作った逆写像と 8 点の平均（Edge_poisson_asap の
     box_transform.inverse_bbox, mode=mean, n_per_side=3）で元の座標に戻し、元の正解（orig_bbox）との
     IoU をサイズ区分ごとに集計する。戻し方そのものの誤差の目安（検出器が完璧でもこれ以上は合わない）。
     手直しなしの逆写像と、枠の外側を --seam-px 画素手直しした逆写像（評価で使う形）の両方で測る

置き場所: projects/Oracle_exp/tools/make_oracle_meshes.py（部品は projects/Oracle_exp/oracle/）
実行場所: workspace（いちばん上）。PYTHONPATH の設定は不要
  settings.json に書かれた --ann などの相対パスは、データセットを作ったときの実行場所から見たもの。
  settings.json に cwd（作成時の実行場所）があればそこを基準に、なければ --settings-base を基準に読む
  （11/28 より前に作ったデータセットは projects/Oracle_exp で作ったので、既定はそこ）
使い方:
  python projects/Oracle_exp/tools/make_oracle_meshes.py \
      --split-dir data_ann/VisDrone_oracle_shift_a2.00/val \
      --workers 12 --check-images 3
  出力:
    {split-dir}/meshes/{元の名前}.npz           逆写像（中身は oracle/warp_maps.py を参照）
    {split-dir}/meshes/make_oracle_meshes.log   ログ
    {split-dir}/meshes/mesh_check.json          確認の集計
  途中で止めても、もう一度実行すれば保存済みの npz は飛ばす（--overwrite で作り直す）。
  ただし飛ばした画像は、確認 1・3 の集計に入らない。

前回からの変更点:
  - 実行場所を workspace にした。settings.json の相対パスの基準を --settings-base（または settings.json の cwd）で決める

前々回からの変更点: 新規作成
"""
import argparse
import json
import logging
import os
import sys
import time
from collections import defaultdict
from multiprocessing import Pool

import cv2
import numpy as np

# tools/ から実行しても oracle パッケージを読み込めるよう、1つ上（プロジェクト）を探索先に加える
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_DIR)
from oracle.annotations import classify_annotations, clusters_to_record   # noqa: E402
from oracle.warp_maps import (compute_layout_and_maps, mesh_path,          # noqa: E402
                              paint_object_seams, save_mesh)

# Edge_poisson_asap の既定の場所（projects/ の下で Oracle_exp と並んでいる）
DEFAULT_EDGE_DIR = os.path.join(os.path.dirname(PROJECT_DIR), "Edge_poisson_asap")
# COCO のサイズ区分の境界（面積 [px^2]）
SMALL_MAX, MEDIUM_MAX = 32 ** 2, 96 ** 2

# 各ワーカー（並列処理のプロセス）が共有する設定と関数。initializer で一度だけ入れる
_CFG = None
_INVERSE_BBOX = None


def import_inverse_bbox(edge_dir):
    """Edge_poisson_asap の inverse_bbox（ポアソン＋ASAP の評価と同じ戻し方）を読み込む。"""
    if edge_dir not in sys.path:
        sys.path.insert(0, edge_dir)
    from edge_poisson_asap.box_transform import inverse_bbox
    return inverse_bbox


def _init_worker(cfg):
    global _CFG, _INVERSE_BBOX
    _CFG = cfg
    _INVERSE_BBOX = import_inverse_bbox(cfg["edge_dir"])


def size_class(area):
    """面積から COCO のサイズ区分を返す。"""
    if area <= SMALL_MAX:
        return "small"
    return "medium" if area <= MEDIUM_MAX else "large"


def iou_xywh(a, b):
    """同じ並びのボックス同士の IoU。a, b: [x, y, w, h] (K, 4) -> (K,)"""
    iw = np.clip(np.minimum(a[:, 0] + a[:, 2], b[:, 0] + b[:, 2]) - np.maximum(a[:, 0], b[:, 0]), 0, None)
    ih = np.clip(np.minimum(a[:, 1] + a[:, 3], b[:, 1] + b[:, 3]) - np.maximum(a[:, 1], b[:, 1]), 0, None)
    inter = iw * ih
    union = a[:, 2] * a[:, 3] + b[:, 2] * b[:, 3] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def compare_records(rec_new, rec_saved):
    """
    計算し直したクラスタの記録と、transforms.json の記録を比べる。
    戻り値: (members が一致したか, dst と parts の差の最大値[px])
    """
    if len(rec_new) != len(rec_saved):
        return False, float("inf")
    max_diff = 0.0
    for a, b in zip(rec_new, rec_saved):
        if a["members"] != b["members"]:
            return False, float("inf")
        max_diff = max(max_diff, float(np.abs(np.array(a["dst"]) - np.array(b["dst"])).max()))
        if "parts" in a and "parts" in b:
            max_diff = max(max_diff, float(np.abs(np.array(a["parts"]) - np.array(b["parts"])).max()))
    return True, max_diff


def check_image(img_info, map_x, map_y, identity):
    """作り直した逆写像で元画像を変形し、保存済みの PNG との画素値の差の最大値を返す。"""
    cfg = _CFG
    img = cv2.imread(os.path.join(cfg["img_dir"], img_info["file_name"]))
    saved = cv2.imread(os.path.join(cfg["split_dir"], "images",
                                    os.path.splitext(img_info["file_name"])[0] + ".png"))
    if img is None or saved is None:
        return None
    if cfg["layout"] == "shift" and identity:
        out = img
    else:
        out = cv2.remap(img, map_x, map_y, interpolation=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE)
    if out.shape != saved.shape:
        return float("inf")
    return int(np.abs(out.astype(int) - saved.astype(int)).max())


def process_one(job):
    """
    1枚分の処理。job = (元の画像情報, 元の正解, 変形後の画像情報, 変形後の正解, 保存済みの記録, 画像を確かめるか)
    戻り値: 集計用の dict
    """
    img_info, anns, warped_info, warped_anns, rec_saved, do_check_image = job
    cfg = _CFG
    out_path = mesh_path(cfg["mesh_dir"], img_info["file_name"])
    if os.path.exists(out_path) and not cfg["overwrite"]:
        return {"image_id": img_info["id"], "skipped": True}

    # 画像の大きさは、データセット作成時に実画像から書いた変形後の画像情報を使う
    h, w = warped_info["height"], warped_info["width"]
    target_anns, target_boxes, protected_anns, protected_boxes = classify_annotations(
        anns, w, h, cfg["small_thr"], cfg["protect_cat_ids"])
    clusters, with_protected, info, map_x, map_y, identity = compute_layout_and_maps(
        h, w, target_boxes, protected_boxes, cfg)
    member_anns = target_anns + protected_anns if with_protected else target_anns

    # 1. 配置の一致（transforms.json と比べる）
    same_members, dst_diff = compare_records(clusters_to_record(clusters, member_anns), rec_saved)
    save_mesh(out_path, map_x, map_y, identity)

    # 3. 正解の往復（変形後の正解 → 逆写像と 8 点の平均で元の座標へ → 元の正解との IoU）
    #    手直しなしの逆写像（seam=0）と、枠の外側 seam_px 画素を手直しした逆写像の両方で測る
    roundtrip = {}
    if warped_anns:
        warped_boxes = np.array([a["bbox"] for a in warped_anns], dtype=float)
        orig_boxes = np.array([a["orig_bbox"] for a in warped_anns], dtype=float)
        variants = {0.0: (map_x, map_y)}
        if cfg["seam_px"] > 0 and not identity:
            sx, sy = map_x.copy(), map_y.copy()
            paint_object_seams(sx, sy, rec_saved, cfg["seam_px"])
            variants[cfg["seam_px"]] = (sx, sy)
        for seam, (mx, my) in variants.items():
            back = _INVERSE_BBOX(warped_boxes, mx, my, cfg["bbox_mode"], cfg["bbox_n_per_side"])
            ious = iou_xywh(orig_boxes, np.asarray(back, dtype=float))
            roundtrip[seam] = [(size_class(a["area"]), float(v)) for a, v in zip(warped_anns, ious)]
        if cfg["seam_px"] > 0 and identity:
            roundtrip[cfg["seam_px"]] = roundtrip[0.0]   # 変形がなければ手直しも同じ

    # 2. 画像の一致（指定した枚数だけ）
    img_diff = check_image(img_info, map_x, map_y, identity) if do_check_image else None
    return {"image_id": img_info["id"], "skipped": False, "identity": identity,
            "same_members": same_members, "dst_diff": dst_diff,
            "roundtrip": roundtrip, "img_diff": img_diff, "n_fold": info["n_fold"]}


def setup_logger(log_path):
    """コンソールと .log ファイルの両方に出すロガーを作る。"""
    logger = logging.getLogger("make_oracle_meshes")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for handler in (logging.FileHandler(log_path, encoding="utf-8"), logging.StreamHandler()):
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    return logger


def settings_path(path, settings, args):
    """settings.json に書かれた相対パスを、作成時の実行場所（cwd か --settings-base）から見たパスに直す。"""
    if os.path.isabs(path):
        return path
    return os.path.join(settings.get("cwd") or args.settings_base, path)


def build_jobs(args, settings):
    """settings.json・元の正解・変形後の正解・transforms.json から、1枚ごとの仕事を作る。"""
    with open(args.ann or settings_path(settings["ann"], settings, args)) as f:
        coco = json.load(f)
    with open(os.path.join(args.split_dir, "annotations.json")) as f:
        warped = json.load(f)
    with open(os.path.join(args.split_dir, "transforms.json")) as f:
        records = json.load(f)["images"]

    # 元の正解は、データセット作成時と同じ並び（json の順）で画像ごとにまとめる（配置の結果が並びに依存するため）
    anns_by_img = defaultdict(list)
    for a in coco["annotations"]:
        anns_by_img[a["image_id"]].append(a)
    warped_anns_by_img = defaultdict(list)
    for a in warped["annotations"]:
        warped_anns_by_img[a["image_id"]].append(a)
    warped_info = {im["id"]: im for im in warped["images"]}

    limit = settings.get("limit")
    images = coco["images"][:limit] if limit else coco["images"]
    # 同じ大きさの画像を続けて処理する（データセット作成時と同じ並べ方）
    images = sorted(images, key=lambda im: (im["height"], im["width"], im["id"]))
    jobs = []
    for n, im in enumerate(images):
        if im["id"] not in warped_info:
            raise KeyError(f"変形後の annotations.json にない画像です: {im['file_name']}"
                           "（--ann がデータセット作成時と同じか確認してください）")
        jobs.append((im, anns_by_img[im["id"]], warped_info[im["id"]], warped_anns_by_img[im["id"]],
                     records.get(str(im["id"]), []), n < args.check_images))
    return jobs


def summarize(results, args, logger):
    """確認 1〜3 の結果をまとめてログに出し、dict で返す。"""
    done = [r for r in results if not r["skipped"]]
    summary = {"n_images": len(results), "n_computed": len(done),
               "n_skipped(保存済み)": len(results) - len(done),
               "n_identity(変形なし)": sum(r["identity"] for r in done)}

    # 1. 配置の一致
    bad = [r for r in done if not r["same_members"] or r["dst_diff"] > args.dst_tol]
    diffs = [r["dst_diff"] for r in done if r["same_members"]]
    summary["配置の不一致の画像数"] = len(bad)
    summary["配置のずれの最大値_px"] = float(max(diffs)) if diffs else 0.0
    if bad:
        logger.warning(f"transforms.json と配置が一致しない画像: "
                       f"{[r['image_id'] for r in bad][:20]}{' ...' if len(bad) > 20 else ''}")

    # 2. 画像の一致
    img_diffs = [r["img_diff"] for r in done if r["img_diff"] is not None]
    if img_diffs:
        summary["画像の差の最大値（画素値）"] = float(max(img_diffs))
        summary["画像を確かめた枚数"] = len(img_diffs)

    # 3. 正解の往復の IoU（サイズ区分ごと。手直しなし / あり）
    seams = sorted({s for r in done for s in r["roundtrip"]})
    for seam in seams:
        by_size = defaultdict(list)
        for r in done:
            for size, v in r["roundtrip"].get(seam, []):
                by_size[size].append(v)
        rt = {}
        for size in ("small", "medium", "large"):
            v = np.array(by_size[size])
            if len(v):
                rt[size] = {"n": int(len(v)), "IoU_median": float(np.median(v)), "IoU_min": float(v.min()),
                            "IoU>=0.95_%": float((v >= 0.95).mean() * 100),
                            "IoU>=0.75_%": float((v >= 0.75).mean() * 100),
                            "IoU<0.5_%": float((v < 0.5).mean() * 100)}
        summary[f"正解の往復IoU（{args.bbox_mode}, n_per_side={args.bbox_n_per_side}, "
                f"枠の外側の手直し={seam}px）"] = rt
    for k, v in summary.items():
        logger.info(f"{k}: {v}")
    return summary


def parse_args():
    """コマンドライン引数を読む（main が長くならないよう分けた）"""
    p = argparse.ArgumentParser(description="既存のオラクル拡大のデータセットに逆写像（メッシュ）を足す")
    p.add_argument("--split-dir", required=True,
                   help="データセットの split のフォルダ（settings.json, annotations.json, transforms.json がある所）")
    p.add_argument("--ann", default=None, help="元の正解 json（省略時は settings.json の ann）")
    p.add_argument("--img-dir", default=None, help="元画像のフォルダ（省略時は settings.json の img_dir。"
                                                   "--check-images のときだけ使う）")
    p.add_argument("--settings-base", default="projects/Oracle_exp",
                   help="settings.json に cwd がないとき、その中の相対パスの基準にする場所"
                        "（データセットを作ったときの実行場所）")
    p.add_argument("--workers", type=int, default=1,
                   help="並列プロセス数（データセット作成時と同じく、1プロセスあたり数GBのメモリを使う）")
    p.add_argument("--check-images", type=int, default=0,
                   help="先頭の何枚で、作り直した逆写像による画像と保存済みの PNG を比べるか")
    p.add_argument("--dst-tol", type=float, default=1e-2,
                   help="transforms.json との配置のずれ[px]がこれを超えたら不一致とする")
    p.add_argument("--edge-dir", default=DEFAULT_EDGE_DIR,
                   help="Edge_poisson_asap の場所（box_transform.inverse_bbox を使う）")
    p.add_argument("--bbox-mode", default="mean", help="正解の往復の確認に使うボックスの作り方")
    p.add_argument("--bbox-n-per-side", default=3,
                   help="正解の往復の確認に使う 1 辺の点の数（3 なら四隅＋辺の中点の 8 点）")
    p.add_argument("--seam-px", type=float, default=1.0,
                   help="正解の往復の確認で、枠の外側を何画素手直しした逆写像も測るか（0 なら手直しなしだけ。"
                        "oracle/warp_maps.py の paint_object_seams を参照。保存する npz は手直ししない）")
    p.add_argument("--overwrite", action="store_true", help="保存済みの npz も作り直す")
    return p.parse_args()


def main():
    args = parse_args()
    mesh_dir = os.path.join(args.split_dir, "meshes")
    os.makedirs(mesh_dir, exist_ok=True)
    logger = setup_logger(os.path.join(mesh_dir, "make_oracle_meshes.log"))
    logger.info(f"args={vars(args)}")

    with open(os.path.join(args.split_dir, "settings.json")) as f:
        settings = json.load(f)
    logger.info(f"データセット作成時の設定: {settings}")
    # make_oracle_dataset.py の build_one_ratio と同じ cfg を作る
    cfg = {"img_dir": args.img_dir or settings_path(settings["img_dir"], settings, args),
           "split_dir": args.split_dir, "mesh_dir": mesh_dir,
           "edge_scale": float(np.sqrt(settings["area_ratio"])), "small_thr": settings["small_thr"],
           "merge_gap": settings["merge_gap"], "margin": settings["margin"],
           "protect_cat_ids": set(settings["protect_cat_ids"]), "layout": settings["layout"],
           "warp": settings["warp"], "mesh_stride": settings["mesh_stride"],
           "mesh_solver": settings["mesh_solver"], "mesh_tol": settings["mesh_tol"],
           "edge_dir": os.path.abspath(args.edge_dir), "bbox_mode": args.bbox_mode,
           "bbox_n_per_side": args.bbox_n_per_side, "overwrite": args.overwrite, "seam_px": args.seam_px}
    import_inverse_bbox(cfg["edge_dir"])   # 読み込めるかを最初に確かめる

    jobs = build_jobs(args, settings)
    results, t0 = [], time.perf_counter()
    with Pool(args.workers, initializer=_init_worker, initargs=(cfg,)) as pool:
        for n, res in enumerate(pool.imap(process_one, jobs, chunksize=1), 1):
            results.append(res)
            if not res["skipped"] and (not res["same_members"] or res["dst_diff"] > args.dst_tol):
                logger.warning(f"配置が transforms.json と一致しません: image_id={res['image_id']} "
                               f"members一致={res['same_members']} ずれ={res['dst_diff']:.3g}px")
            if n % 50 == 0 or n == len(jobs):
                logger.info(f"{n}/{len(jobs)} 枚, 経過 {time.perf_counter() - t0:.0f}s")

    summary = summarize(results, args, logger)
    with open(os.path.join(mesh_dir, "mesh_check.json"), "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    logger.info(f"完了: {mesh_dir}")


if __name__ == "__main__":
    main()
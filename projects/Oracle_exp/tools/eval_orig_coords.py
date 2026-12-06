"""
tools/eval_orig_coords.py

オラクル実験の評価（元の画像の座標）。
変形後の画像での検出結果を元の画像の座標へ戻し、元の正解（元の座標・元のサイズ区分）で COCO 評価する。

戻し方（--methods で選ぶ。既定はすべて）:
  similarity : 最初の方式。検出枠の中心が入った物体の相似変換（拡大＋平行移動）の逆で戻す。
               どの物体の枠にも入らない検出（背景の上の検出）はそのままの座標にする
  mesh       : メッシュの方式。val の meshes/*.npz（逆写像）と 8 点の平均
               （Edge_poisson_asap の box_transform.inverse_bbox。ポアソン＋ASAP の評価と同じ関数）で戻す。
               --seam-px の値ごとに評価する（既定 0 と 1。名前は mesh_seam0, mesh_seam1）
                 seam 0: 保存した逆写像をそのまま使う
                 seam 1: 物体の枠の外側 1 画素にも物体の相似変換を書いてから戻す（oracle/warp_maps.py の
                         paint_object_seams。物体と背景の境目で逆写像の値がとぶことへの手直し）

入力（倍率ごと）:
  {work-root}/a{倍率}/results.bbox.json                 変形後の画像での検出結果（mmdet の test.py の出力）
  {data-root}/{prefix}_a{倍率}/val/transforms.json      物体ごとの相似変換の記録
  {data-root}/{prefix}_a{倍率}/val/meshes/*.npz         逆写像（mesh のとき）
出力:
  {work-root}/a{倍率}/orig_{方式}.bbox.json   元の座標に戻した検出結果
  {work-root}/a{倍率}/orig_{方式}.log         評価のログ（COCO の 12 項目）
  {work-root}/eval_orig_coords_summary.md      全倍率・全方式の表と、いちばん小さい倍率との差（引き算）
  {work-root}/eval_orig_coords_summary.csv     同じ表（CSV）
  {work-root}/eval_orig_coords.log             このツールのログ

実行場所: workspace（いちばん上）。PYTHONPATH の設定は不要
  （oracle パッケージはこのファイルの場所から、Edge_poisson_asap は --edge-dir から読み込む）
使い方の例:
  python projects/Oracle_exp/tools/eval_orig_coords.py \
      --work-root work_dirs/oracle_shift --data-root data_ann --prefix VisDrone_oracle_shift \
      --orig-ann data_ann/VisDrone/my_val.json --area-ratios 1 1.25 1.5 1.75 2

前回からの変更点: eval_oracle_mesh.py を作り直した（restore_oracle_results.py の代わり）。
  実行場所を workspace にし、出力の名前を orig_{方式} にした。差の表を加えた
"""
import argparse
import contextlib
import io
import json
import os
import sys
from collections import defaultdict

import numpy as np
from pycocotools.coco import COCO

# oracle パッケージ（このファイルの 1 つ上のフォルダ）を読み込めるようにする
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_DIR)
from oracle.coco_eval import evaluate_coco, load_records, setup_logger, write_summary   # noqa: E402
from oracle.transform import find_cluster_for_point, inverse_transform_box            # noqa: E402
from oracle.warp_maps import load_mesh, mesh_path, paint_object_seams                 # noqa: E402

# Edge_poisson_asap の既定の場所（projects/ の下で Oracle_exp と並んでいる）
DEFAULT_EDGE_DIR = os.path.join(os.path.dirname(PROJECT_DIR), "Edge_poisson_asap")


def import_inverse_bbox(edge_dir):
    """Edge_poisson_asap の inverse_bbox（辺に点を置いて逆写像で移し、辺ごとに平均する）を読み込む。"""
    if edge_dir not in sys.path:
        sys.path.insert(0, edge_dir)
    from edge_poisson_asap.box_transform import inverse_bbox
    return inverse_bbox


def restore_similarity(dets, clusters):
    """最初の方式: 検出枠の中心が入った物体の相似変換の逆で戻す。どの物体にも入らなければそのまま。"""
    restored = []
    for d in dets:
        x, y, w, h = d["bbox"]
        c = find_cluster_for_point(x + w / 2, y + h / 2, clusters.get(d["image_id"], []))
        new = dict(d)
        if c is not None:
            b = inverse_transform_box([x, y, x + w, y + h], c)
            new["bbox"] = [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])]
        restored.append(new)
    return restored


def restore_mesh(dets, mesh_dir, file_names, records, seam_px, inverse_bbox, mode, n_per_side):
    """
    メッシュの方式: 画像ごとの逆写像と 8 点の平均で戻す。
    file_names: 画像 id → ファイル名（npz を探すため）
    records   : transforms.json の画像 id（文字列）→ 記録（seam_px > 0 の手直しに使う）
    """
    by_img = defaultdict(list)                     # 画像 id → その画像の検出の番号
    for i, d in enumerate(dets):
        by_img[d["image_id"]].append(i)
    restored = [dict(d) for d in dets]
    for img_id, idx in by_img.items():
        map_x, map_y, identity = load_mesh(mesh_path(mesh_dir, file_names[img_id]))
        if identity:
            continue                               # 変形していない画像は、そのままが元の座標
        if seam_px > 0:
            map_x, map_y = map_x.copy(), map_y.copy()   # 保存した逆写像は変えない
            paint_object_seams(map_x, map_y, records.get(str(img_id), []), seam_px)
        boxes = np.array([dets[i]["bbox"] for i in idx], dtype=float)
        for i, b in zip(idx, inverse_bbox(boxes, map_x, map_y, mode, n_per_side)):
            restored[i]["bbox"] = [float(v) for v in b]
    return restored


def method_list(args):
    """評価する方式の (名前, 種類, 手直しの幅) の list。"""
    out = []
    if "similarity" in args.methods:
        out.append(("similarity", "similarity", None))
    if "mesh" in args.methods:
        out += [(f"mesh_seam{s:g}", "mesh", s) for s in args.seam_px]
    return out


def parse_args():
    """コマンドライン引数を読む。パスは workspace からの相対パス。"""
    p = argparse.ArgumentParser(description="オラクル実験の検出結果を元の座標へ戻して評価する")
    p.add_argument("--work-root", required=True, help="学習・テストの出力の場所（a{倍率}/results.bbox.json がある所）")
    p.add_argument("--data-root", required=True, help="データセットの親フォルダ（例: data_ann）")
    p.add_argument("--prefix", required=True, help="データセットのフォルダ名の先頭（例: VisDrone_oracle_shift）")
    p.add_argument("--orig-ann", required=True, help="元の座標の val の正解（例: data_ann/VisDrone/my_val.json）")
    p.add_argument("--area-ratios", type=float, nargs="+", required=True, help="評価する面積比（例: 1 1.25 1.5）")
    p.add_argument("--methods", nargs="+", default=["similarity", "mesh"], choices=["similarity", "mesh"],
                   help="戻し方（既定は両方）")
    p.add_argument("--seam-px", type=float, nargs="+", default=[0.0, 1.0],
                   help="mesh のときの、物体の枠の外側の手直しの幅[px]（値ごとに評価する）")
    p.add_argument("--edge-dir", default=DEFAULT_EDGE_DIR, help="Edge_poisson_asap の場所")
    p.add_argument("--bbox-mode", default="mean", help="mesh のときのボックスの作り方（mean = 辺ごとの平均）")
    p.add_argument("--bbox-n-per-side", default=3, help="mesh のときの 1 辺の点の数（3 なら四隅＋辺の中点の 8 点）")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.work_root, exist_ok=True)
    logger = setup_logger(os.path.join(args.work_root, "eval_orig_coords.log"))
    logger.info(f"args={vars(args)}")
    methods = method_list(args)
    inverse_bbox = import_inverse_bbox(os.path.abspath(args.edge_dir)) if "mesh" in args.methods else None

    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO(args.orig_ann)              # 元の正解は全倍率で共通
    file_names = {im["id"]: im["file_name"] for im in coco_gt.dataset["images"]}

    rows = []
    for ratio in args.area_ratios:
        tag = f"a{ratio:.2f}"
        work_dir = os.path.join(args.work_root, tag)
        val_dir = os.path.join(args.data_root, f"{args.prefix}_{tag}", "val")
        det_path = os.path.join(work_dir, "results.bbox.json")
        if not os.path.exists(det_path):
            logger.warning(f"{tag}: テスト結果がないので飛ばします（{det_path}）")
            continue
        with open(det_path) as f:
            dets = json.load(f)
        records, clusters = load_records(os.path.join(val_dir, "transforms.json"))

        for name, kind, seam in methods:
            if kind == "similarity":
                restored = restore_similarity(dets, clusters)
            else:
                restored = restore_mesh(dets, os.path.join(val_dir, "meshes"), file_names, records, seam,
                                        inverse_bbox, args.bbox_mode, args.bbox_n_per_side)
            with open(os.path.join(work_dir, f"orig_{name}.bbox.json"), "w") as f:
                json.dump(restored, f)
            stats, text = evaluate_coco(coco_gt, restored)
            with open(os.path.join(work_dir, f"orig_{name}.log"), "w", encoding="utf-8") as f:
                f.write(f"評価: 元の座標 / 倍率={ratio} / 方式={name} / 検出数={len(dets)}\n{text}")
                f.writelines(f"{k}: {v:.4f}\n" for k, v in stats.items())
            logger.info(f"{tag} {name}: mAP={stats['mAP']:.4f} mAP_75={stats['mAP_75']:.4f} "
                        f"mAP_s={stats['mAP_s']:.4f}")
            rows.append({"ratio": ratio, "method": name, **stats})

    write_summary(rows, os.path.join(args.work_root, "eval_orig_coords_summary.md"),
                  os.path.join(args.work_root, "eval_orig_coords_summary.csv"), logger,
                  "オラクル実験の評価（元の座標）")
    logger.info("完了")


if __name__ == "__main__":
    main()
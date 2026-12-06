"""
oracle/warp_maps.py

配置を決めて逆写像（メッシュ）を作る処理と、その保存・読み込み。画像そのものは使わない。
  - compute_layout_and_maps : 配置の方式（shift / fixed）と変形の方式（mesh / overwrite）にしたがって
                              配置を決め、cv2.remap 用の逆写像を作る。
                              make_oracle_dataset.py（データセット作成）と make_oracle_meshes.py
                              （既存のデータセットのメッシュの作り直し）が同じこの関数を使うので、
                              両者の計算は必ず同じになる
  - save_mesh / load_mesh   : 逆写像を {split}/meshes/{元の名前}.npz に保存する・読み込む
  - mesh_path               : 画像のファイル名から npz のパスを作る
  - paint_object_seams      : 評価用に、物体の枠のすぐ外側にも物体の相似変換を書き込む
                              （枠の辺の上の点を逆写像で戻すときのずれを防ぐ。説明は関数の中）

逆写像の約束（cv2.remap と同じ）:
  map_x[v, u], map_y[v, u] = 出力画素 (u, v) の中心が読む、元画像の位置（画素の中心 = 整数）。
  これは Edge_poisson_asap の box_transform.inverse_points / inverse_bbox が受け取る形と同じなので、
  ポアソン＋ASAP の評価と同じ関数（8点の平均）で検出結果を元の座標へ戻せる。

npz の中身:
  identity : True なら何も変形していない画像。map は保存せず、読み込むときに恒等写像を作る
             （面積比 1 や、小物体がない画像で容量を使わないため）
  size     : (高さ, 幅)
  map_x, map_y : 逆写像（float32）。identity が False のときだけ

前回からの変更点: 新規作成
"""

import os

import numpy as np

from oracle.layout import compute_oracle_layout
from oracle.mesh_warp import build_mesh_backward_map
from oracle.shift_layout import compute_shift_layout
from oracle.shift_warp import build_shift_backward_map
from oracle.transform import (build_backward_map, cluster_factors, identity_map,
                              inverse_transform_box, is_changed, paint_similarity)


def compute_layout_and_maps(img_h, img_w, target_boxes, protected_boxes, cfg):
    """
    設定された方式で配置を決め、逆写像を作る（画像は使わない）。
    cfg: make_oracle_dataset.py の cfg と同じキー
         （layout, warp, edge_scale, merge_gap, margin, mesh_stride, mesh_solver, mesh_tol）
    戻り値: (クラスタの list, メンバーの並びに保護対象を含むか, 変形の情報, map_x, map_y, 恒等か)
    """
    if cfg["layout"] == "shift":
        groups = compute_shift_layout(target_boxes, protected_boxes, img_w, img_h, cfg["edge_scale"])
        map_x, map_y, info, identity = build_shift_backward_map(
            img_h, img_w, groups, solver=cfg["mesh_solver"], tol=cfg["mesh_tol"])
        return groups, True, info, map_x, map_y, identity

    clusters = compute_oracle_layout(target_boxes, protected_boxes, img_w, img_h, cfg["edge_scale"],
                                     merge_gap=cfg["merge_gap"], margin=cfg["margin"])
    identity = not any(is_changed(c) for c in clusters)
    if cfg["warp"] == "mesh":
        map_x, map_y, n_fold = build_mesh_backward_map(img_h, img_w, clusters, protected_boxes,
                                                       stride=cfg["mesh_stride"],
                                                       solver=cfg["mesh_solver"], tol=cfg["mesh_tol"])
    else:
        (map_x, map_y), n_fold = build_backward_map(img_h, img_w, clusters), 0
    return clusters, False, {"n_fold": n_fold}, map_x, map_y, identity


def paint_object_seams(map_x, map_y, records, width=1.0):
    """
    評価用の逆写像の手直し（画像の変形には使わない）。
    物体の枠のすぐ外側 width 画素にも、その物体の相似変換を書き込む。

    なぜ要るか:
      オラクル拡大では、物体の中は相似変換、すぐ外の背景はメッシュで強く縮められるので、
      逆写像は物体の枠の位置でとびが出る（拡大した物体では 1 画素ぶん近く）。
      枠の辺の上に点を置いて逆写像を双線形補間すると（inverse_bbox）、その点はちょうどとびの位置にあり、
      物体側と背景側の値が混ざって、正しい枠でも外側へ広がって戻る。
      枠の外側 1 画素に物体の相似変換を書いておけば、辺の上の点は物体側の値だけで補間される。
      枠から width 画素より遠い検出（背景の上の誤検出など）は、これまでどおりメッシュで戻る。

    records: transforms.json の画像 1 枚ぶん（src, dst, scale, あれば parts）
    書く順番は shift_warp.paint_groups と同じ（倍率 1 → 拡大したもの、同じ中ではグループの大きい順）。
    まず全物体の外側の帯を書き、そのあと物体そのものを同じ順で書き直す（帯が隣の物体の上に乗らないように）。
    """
    items = []
    for r in records:
        src, dst = np.asarray(r["src"], float), np.asarray(r["dst"], float)
        kx, ky = cluster_factors({"src": src, "dst": dst})
        group_area = (src[2] - src[0]) * (src[3] - src[1])
        for part in r.get("parts", [r["dst"]]):
            part = np.asarray(part, float)
            part_src = inverse_transform_box(part, {"src": src, "dst": dst})   # その物体の元の枠
            items.append(((r["scale"] > 1, -group_area), part_src, part, kx, ky))
    items.sort(key=lambda it: it[0])   # sort は安定なので、同じグループの中の順は変わらない
    pad = np.array([-1.0, -1.0, 1.0, 1.0])
    for _, part_src, part, kx, ky in items:          # 1. 外側の帯（枠を広げて書く。倍率は同じ）
        src_pad = pad * np.array([width / kx, width / ky, width / kx, width / ky])
        paint_similarity(map_x, map_y, {"src": part_src + src_pad, "dst": part + pad * width})
    for _, part_src, part, _, _ in items:            # 2. 物体そのものを書き直す
        paint_similarity(map_x, map_y, {"src": part_src, "dst": part})


def mesh_path(mesh_dir, file_name):
    """画像のファイル名（拡張子は何でもよい）から、その画像の npz のパスを作る。"""
    return os.path.join(mesh_dir, os.path.splitext(os.path.basename(file_name))[0] + ".npz")


def save_mesh(path, map_x, map_y, identity):
    """逆写像を npz に保存する（恒等なら map は保存しない）。"""
    img_h, img_w = map_x.shape
    if identity:
        np.savez_compressed(path, identity=True, size=np.array([img_h, img_w]))
    else:
        np.savez_compressed(path, identity=False, size=np.array([img_h, img_w]),
                            map_x=map_x.astype(np.float32), map_y=map_y.astype(np.float32))


def load_mesh(path):
    """
    save_mesh で保存した逆写像を読む。
    戻り値: (map_x, map_y, 恒等か)。恒等のときは恒等写像を作って返す
    """
    with np.load(path) as d:
        identity = bool(d["identity"])
        img_h, img_w = (int(v) for v in d["size"])
        if identity:
            map_x, map_y = identity_map(img_h, img_w)
        else:
            map_x, map_y = d["map_x"], d["map_y"]
    return map_x, map_y, identity
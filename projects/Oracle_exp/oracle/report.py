"""
oracle/report.py

データセット作成の結果の集計（stats.json）と、小物体 1 個ずつの一覧（objects.csv）を作る。
集計する項目:
  - 小物体（拡大対象）の数
  - 目標倍率まで拡大できた数
  - 目標倍率に届かなかった数と、その状態（reduced: 倍率を下げた / blocked: 拡大なし）ごとの理由
  - 達成した面積比の平均と分布、メッシュの裏返り
  - ずらす方式のときは、さらに
      小物体と重なっていたために一緒に拡大された小物体以外の物体の数、
      移動後に重なった物体の組の数、画像の外へはみ出したグループの数、逆写像の誤差の最大値

前回からの変更点:
  - ずらす方式の集計項目（上の「さらに」の部分）を追加
  - objects.csv に n_nonsmall_in_group（グループ内の小物体以外の数）の列を追加
"""

import csv
from collections import Counter, defaultdict

import numpy as np


def summarize_objects(results, area_ratio):
    """小物体ごとの結果（目標倍率に届いたか、その理由、達成した面積比）をまとめる。"""
    objs = [o for res in results for o in res["objects"]]
    ratios = np.array([o["achieved_area_ratio"] for o in objs])
    failed = [o for o in objs if o["status"] != "full"]
    reason_by_status = defaultdict(Counter)
    for o in failed:
        reason_by_status[o["status"]][o["reason"]] += 1
    return {
        "area_ratio_target": area_ratio,
        "n_images": len(results),
        "n_small_objects(拡大対象)": len(objs),
        "n_reached_target(目標倍率まで拡大)": len(objs) - len(failed),
        "n_not_reached(目標倍率に届かず)": len(failed),
        "not_reached_by_status_and_reason": {k: dict(v) for k, v in reason_by_status.items()},
        "achieved_area_ratio_mean": float(ratios.mean()) if len(objs) else None,
        "achieved_area_ratio_quantiles(5,25,50,75,95)":
            [float(q) for q in np.percentile(ratios, [5, 25, 50, 75, 95])] if len(objs) else None,
        "images_with_not_reached": int(sum(any(o["status"] != "full" for o in res["objects"])
                                           for res in results)),
    }


def summarize_warp(results):
    """変形の結果（裏返り・重なり・はみ出し・逆写像の誤差・グループの大きさ）をまとめる。"""
    info = [res["warp_info"] for res in results]
    folds = np.array([i["n_fold"] for i in info])
    stats = {
        "images_with_foldover": int((folds > 0).sum()),
        "foldover_cells_total": int(folds.sum()),
        "max_cluster_members": int(max([res["max_cluster_members"] for res in results], default=0)),
        "mean_clusters_per_image": float(np.mean([res["n_clusters"] for res in results])) if results else 0.0,
    }
    if info and "n_overlap_pairs" in info[0]:   # ずらす方式のときだけある項目
        overlaps = np.array([i["n_overlap_pairs"] for i in info])
        stats.update({
            "n_nonsmall_enlarged(小物体と一緒に拡大した中・大物体など)":
                int(sum(res["n_nonsmall_enlarged"] for res in results)),
            "images_with_overlap": int((overlaps > 0).sum()),
            "overlap_pairs_total": int(overlaps.sum()),
            "groups_out_of_image_total": int(sum(i["n_out_of_image"] for i in info)),
            "inverse_residual_max_px": float(max(i["inv_residual"] for i in info)),
        })
    return stats


def summarize(results, area_ratio):
    """stats.json に書く集計の全体。"""
    return {**summarize_objects(results, area_ratio), **summarize_warp(results)}


def write_objects_csv(path, results):
    """小物体 1 個ずつの結果を csv に書く（できなかった物体を画像で確認するときに使う）。"""
    rows = sorted((o for res in results for o in res["objects"]), key=lambda o: o["ann_id"])
    fields = ["image_id", "ann_id", "category_id", "area", "achieved_area_ratio",
              "status", "reason", "cluster_size", "n_nonsmall_in_group"]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
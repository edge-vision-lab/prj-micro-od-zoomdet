"""
GT を使ったオラクル拡大のデータセットを事前に作るツール

やること（1枚ごと）
  1. 元画像を読み、正解を拡大対象（小物体）と保護対象に分ける（oracle/annotations.py）
  2. 配置を決めて画像を変形する。配置の方式（--layout）は 2 つ
       shift（既定）: 物体をずらして拡大する。重なっている物体は一緒に拡大し、位置は連立方程式で決める
                      （規則: oracle/shift_layout.py、変形: oracle/shift_warp.py）
       fixed        : 小物体以外は動かさずに、置ける場所・倍率を探す（oracle/layout.py）。
                      変形の方式（--warp）は mesh（oracle/mesh_warp.py）か overwrite（oracle/transform.py）
  3. 変形した画像を PNG で保存する
     （JPEG で保存し直すと圧縮の劣化が加わり、一様縮小と条件がずれるので可逆の PNG にする。
      make_deformed_dataset.py と同じ扱い）
  4. 正解を変形後の座標に直す（相似変換なので近似なし。area は元の値のまま）
最後に、面積比ごと・split ごとに次を保存する。
  {out-root}/{prefix}_a{面積比}/{split}/
      images/{元の名前}.png    変形後の画像（画像の大きさは元と同じ）
      annotations.json         変形後の座標の正解（area は元の値。評価のサイズ区分を元のサイズで決めるため）
      transforms.json          画像ごとのクラスタ（src, dst, 倍率）。検出結果を元の座標へ戻すのに使う
      objects.csv              小物体 1 個ずつの達成した面積比と、拡大できなかった理由
      stats.json               集計（小物体の数、目標倍率まで拡大できた数、できなかった数と理由など）
      settings.json            作成時の設定（引数すべて）
      make_oracle.log          ログ
      meshes/{元の名前}.npz     逆写像（--save-mesh のとき。中身は oracle/warp_maps.py を参照）

置き場所: projects/Oracle_exp/tools/make_oracle_dataset.py（部品は projects/Oracle_exp/oracle/）
実行場所: workspace（いちばん上）。PYTHONPATH の設定は不要（oracle パッケージはこのファイルの場所から読み込む）
使い方（VisDrone の例）:
  ignored regions を保護に使うため、visdrone2coco.py を --ignore-mode crowd で変換した json を入力にし、
  出力の正解からは --drop-ignored-in-output で消す（これまでと同じ、ignored regions のない正解にする）。
  val には --save-mesh を付ける（評価で検出結果をメッシュで元の座標へ戻すため。train には不要）。

  python projects/Oracle_exp/tools/make_oracle_dataset.py \
      --ann data_ann/VisDrone/my_train_crowd.json \
      --img-dir data/VisDrone/VisDrone2019-DET-train/images \
      --out-root data_ann --prefix VisDrone_oracle_shift --split train \
      --area-ratios 1 1.25 1.5 1.75 2 --drop-ignored-in-output --workers 12
  python projects/Oracle_exp/tools/make_oracle_dataset.py \
      --ann data_ann/VisDrone/my_val_crowd.json \
      --img-dir data/VisDrone/VisDrone2019-DET-val/images \
      --out-root data_ann --prefix VisDrone_oracle_shift --split val \
      --area-ratios 1 1.25 1.5 1.75 2 --drop-ignored-in-output --workers 12 --save-mesh

  shift と fixed の mesh は、画素ごとのメッシュをマルチグリッド法で解くため pyamg が必要（pip install pyamg）。
  まとめて生成・学習・評価するときは run_oracle_pipeline.py を使う（このツールを中で呼ぶ）。

前回からの変更点:
  - settings.json に実行した場所（cwd）を残すようにした（make_oracle_meshes.py が相対パスを解くため）
  - 実行場所の説明を workspace に合わせた

前々回からの変更点:
  - --save-mesh を追加。逆写像を meshes/ に保存する
  - 配置と逆写像の計算を oracle/warp_maps.py の compute_layout_and_maps にまとめ、
    ここでは remap だけを行うようにした（画像・正解・transforms.json の結果は前と同じ）

3 回前からの変更点:
  - 配置・変形・注釈・集計の処理を oracle/ の部品に分け、このファイルはデータセット作成だけにした
  - 画像の保存を JPEG から PNG に変更（--jpeg-quality は削除）。file_name の拡張子も .png に書き換える
  - settings.json の保存、--limit（先頭の何枚だけ処理）を追加
  - 同じ大きさの画像を続けて処理するよう並べ替え、結果は順番どおりに受け取る（imap）
  - --layout（shift / fixed）を追加し、既定を shift（物体をずらす方式）にした。--warp は fixed のときだけ使う
  - 中・大物体も動くので、保護対象の注釈も変換するようにした（classify_annotations の戻り値が 4 つに）
  - 集計に、ずらす方式の項目（一緒に拡大した中・大物体の数、重なり、はみ出し）を追加
"""
import argparse
import json
import logging
import math
import os
import sys
import time
from collections import defaultdict
from multiprocessing import Pool

import cv2

# tools/ から実行しても oracle パッケージを読み込めるよう、1つ上（プロジェクト）を探索先に加える
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from oracle.annotations import (classify_annotations, clusters_to_record,   # noqa: E402
                                count_nonsmall_enlarged, object_rows,
                                transform_annotations)
from oracle.report import summarize, write_objects_csv                      # noqa: E402
from oracle.warp_maps import compute_layout_and_maps, mesh_path, save_mesh   # noqa: E402

# 各ワーカー（並列処理のプロセス）が共有する設定。initializer で一度だけ入れる
_CFG = None


def _init_worker(cfg):
    global _CFG
    _CFG = cfg


def layout_and_warp(img, target_boxes, protected_boxes, cfg):
    """
    設定された方式で配置を決めて画像を変形する。
    配置と逆写像は oracle/warp_maps.py の compute_layout_and_maps で作る
    （make_oracle_meshes.py でメッシュを作り直すときも同じ関数を使うため）。
    戻り値: (変形後の画像, クラスタの list, メンバーの並びに保護対象を含むか, 変形の情報,
             (map_x, map_y, 恒等か))
    """
    h, w = img.shape[:2]
    clusters, with_protected, info, map_x, map_y, identity = compute_layout_and_maps(
        h, w, target_boxes, protected_boxes, cfg)
    if cfg["layout"] == "shift" and identity:
        warped = img.copy()   # 何も動かないときは前と同じく元画像をそのまま使う
    else:
        warped = cv2.remap(img, map_x, map_y, interpolation=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REPLICATE)
    return warped, clusters, with_protected, info, (map_x, map_y, identity)


def process_one(job):
    """
    1枚分の処理。job = (画像情報 dict, その画像の正解のリスト)
    Returns: 集計用の dict（新しい画像情報・正解・クラスタの記録・物体ごとの行など）
    """
    img_info, anns = job
    cfg = _CFG
    stem = os.path.splitext(img_info["file_name"])[0]   # 拡張子を除いた元画像の名前
    img = cv2.imread(os.path.join(cfg["img_dir"], img_info["file_name"]))   # BGR, uint8
    if img is None:
        raise FileNotFoundError(f"画像を読めません: {img_info['file_name']}")
    h, w = img.shape[:2]

    # 1〜2. 正解を振り分けて、配置を決め、変形する
    target_anns, target_boxes, protected_anns, protected_boxes = classify_annotations(
        anns, w, h, cfg["small_thr"], cfg["protect_cat_ids"])
    warped, clusters, with_protected, warp_info, (map_x, map_y, identity) = layout_and_warp(
        img, target_boxes, protected_boxes, cfg)
    # クラスタの members が指す注釈の並び（ずらす方式では保護対象も含む）
    member_anns = target_anns + protected_anns if with_protected else target_anns

    # 3. PNG で保存（倍率 1 でも同じ条件で保存し、保存の影響をそろえる）
    cv2.imwrite(os.path.join(cfg["out_dir"], "images", stem + ".png"), warped)
    # 評価で検出結果を元の座標へ戻すための逆写像（--save-mesh のとき。val だけでよい）
    if cfg["save_mesh"]:
        save_mesh(mesh_path(os.path.join(cfg["out_dir"], "meshes"), img_info["file_name"]),
                  map_x, map_y, identity)

    # 4. 正解を変形後の座標へ
    new_info = dict(img_info)
    new_info["file_name"] = stem + ".png"
    new_info["height"], new_info["width"] = h, w
    warn = None
    if (w, h) != (img_info.get("width", w), img_info.get("height", h)):
        warn = f"json と実画像のサイズが違う: {img_info['file_name']} 実際=({w},{h})"
    n_targets = len(target_anns)
    return {"image_id": img_info["id"], "info": new_info, "warn": warn,
            "anns": transform_annotations(anns, member_anns, clusters,
                                          cfg["drop_ignored"], cfg["protect_cat_ids"]),
            "record": clusters_to_record(clusters, member_anns),
            "objects": object_rows(img_info["id"], member_anns, clusters, n_targets),
            "n_nonsmall_enlarged": count_nonsmall_enlarged(clusters, n_targets) if with_protected else 0,
            "warp_info": warp_info, "n_clusters": len(clusters),
            "max_cluster_members": max([len(c["members"]) for c in clusters], default=0)}


def setup_logger(log_path):
    """コンソールと .log ファイルの両方に出すロガーを作る。"""
    logger = logging.getLogger(log_path)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for handler in (logging.FileHandler(log_path, encoding="utf-8"), logging.StreamHandler()):
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    return logger


def run_workers(jobs, cfg, n_workers, logger):
    """1枚ごとの処理を並列に回し、結果を順番どおりに集める。"""
    results, t0 = [], time.perf_counter()
    with Pool(n_workers, initializer=_init_worker, initargs=(cfg,)) as pool:
        for n, res in enumerate(pool.imap(process_one, jobs, chunksize=1), 1):
            if res["warn"]:
                logger.warning(res["warn"])
            wi = res["warp_info"]
            if wi["n_fold"] > 0:
                logger.warning(f"裏返りあり: image_id={res['image_id']} cells={wi['n_fold']}")
            if wi.get("n_overlap_pairs", 0) > 0 or wi.get("n_out_of_image", 0) > 0:
                logger.warning(f"重なり・はみ出しあり: image_id={res['image_id']} "
                               f"overlap_pairs={wi['n_overlap_pairs']} out_of_image={wi['n_out_of_image']}")
            results.append(res)
            if n % 100 == 0 or n == len(jobs):
                logger.info(f"{n}/{len(jobs)} 枚, 経過 {time.perf_counter() - t0:.0f}s")
    return results


def save_outputs(out_dir, coco, results, area_ratio, args, logger):
    """annotations.json・transforms.json・objects.csv・stats.json・settings.json を保存する。"""
    # 元の json の構成を保ち、images と annotations だけ差し替える
    out = dict(coco)
    out["images"] = sorted([r["info"] for r in results], key=lambda im: im["id"])
    out["annotations"] = sorted([a for r in results for a in r["anns"]], key=lambda a: a["id"])
    with open(os.path.join(out_dir, "annotations.json"), "w") as f:
        json.dump(out, f)

    # 検出結果を元の座標へ戻すための変換情報
    transforms = {"area_ratio": area_ratio, "edge_scale": math.sqrt(area_ratio),
                  "images": {str(r["image_id"]): r["record"] for r in results}}
    with open(os.path.join(out_dir, "transforms.json"), "w") as f:
        json.dump(transforms, f)

    write_objects_csv(os.path.join(out_dir, "objects.csv"), results)
    stats = summarize(results, area_ratio)
    with open(os.path.join(out_dir, "stats.json"), "w") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    # 引数をすべて残す（この面積比も入れる）
    with open(os.path.join(out_dir, "settings.json"), "w") as f:
        json.dump({**vars(args), "area_ratio": area_ratio, "cwd": os.getcwd()}, f, indent=2, ensure_ascii=False)
    for k, v in stats.items():
        logger.info(f"{k}: {v}")


def build_one_ratio(coco, jobs, args, area_ratio):
    """指定した面積比で split 1 つぶんのデータセットを作る。"""
    out_dir = os.path.join(args.out_root, f"{args.prefix}_a{area_ratio:.2f}", args.split)
    os.makedirs(os.path.join(out_dir, "images"), exist_ok=True)
    if args.save_mesh:
        os.makedirs(os.path.join(out_dir, "meshes"), exist_ok=True)
    logger = setup_logger(os.path.join(out_dir, "make_oracle.log"))
    logger.info(f"area_ratio={area_ratio} edge_scale={math.sqrt(area_ratio):.4f} args={vars(args)}")

    cfg = {"img_dir": args.img_dir, "out_dir": out_dir, "edge_scale": math.sqrt(area_ratio),
           "small_thr": args.small_thr, "merge_gap": args.merge_gap, "margin": args.margin,
           "protect_cat_ids": set(args.protect_cat_ids), "drop_ignored": args.drop_ignored_in_output,
           "layout": args.layout, "warp": args.warp, "mesh_stride": args.mesh_stride,
           "mesh_solver": args.mesh_solver, "mesh_tol": args.mesh_tol, "save_mesh": args.save_mesh}
    results = run_workers(jobs, cfg, args.workers, logger)
    save_outputs(out_dir, coco, results, area_ratio, args, logger)
    logger.info(f"完了: {out_dir}")


def parse_args():
    """コマンドライン引数を読む（main が長くならないよう分けた）"""
    p = argparse.ArgumentParser(description="GT を使ったオラクル拡大のデータセットを事前に作る")
    p.add_argument("--ann", required=True, help="元の COCO 形式の json")
    p.add_argument("--img-dir", required=True, help="元画像のフォルダ")
    p.add_argument("--out-root", required=True, help="保存先の親フォルダ（元データとは別の書き込める場所）")
    p.add_argument("--prefix", required=True, help="保存先のフォルダ名の先頭（例: VisDrone_oracle_mesh）")
    p.add_argument("--split", required=True, help="split 名（train / val など。保存先のパスに使う）")
    p.add_argument("--area-ratios", type=float, nargs="+", default=[1.0, 1.25, 1.5, 1.75, 2.0],
                   help="物体の面積比（辺の倍率はこの平方根）")
    p.add_argument("--layout", choices=["shift", "fixed"], default="shift",
                   help="shift: 物体をずらして必ず目標倍率で拡大する / fixed: 小物体以外を動かさない")
    p.add_argument("--warp", choices=["mesh", "overwrite"], default="mesh",
                   help="fixed のときの変形。mesh: 背景をなめらかに縮める / overwrite: 背景を上書きする")
    p.add_argument("--mesh-stride", type=int, default=1,
                   help="fixed の mesh のノード間隔[px]。1 なら画素ごと（shift は常に画素ごと）")
    p.add_argument("--mesh-solver", choices=["auto", "direct", "amg"], default="auto",
                   help="連立方程式の解き方。auto は未知数が多いときマルチグリッド法（pyamg）")
    p.add_argument("--mesh-tol", type=float, default=1e-8, help="マルチグリッド法の収束判定（相対残差）")
    p.add_argument("--small-thr", type=float, default=32.0,
                   help="小物体の閾値[px]。area <= small_thr^2 を拡大対象にする")
    p.add_argument("--merge-gap", type=float, default=-1.0,
                   help="fixed のとき、最初にまとめる距離[px]。負なら拡大後に重なるものだけまとめる")
    p.add_argument("--margin", type=float, default=1.0,
                   help="fixed のとき、拡大後の領域と他の領域の間に空けるすき間[px]")
    p.add_argument("--protect-cat-ids", type=int, nargs="*", default=[],
                   help="拡大せず保護するカテゴリ id（ignored 領域をカテゴリで表している場合）")
    p.add_argument("--drop-ignored-in-output", action="store_true",
                   help="ignored 領域は保護に使うが、出力の annotations.json には残さない")
    p.add_argument("--workers", type=int, default=1,
                   help="並列プロセス数。shift と mesh は1プロセスあたり数GBのメモリを使う")
    p.add_argument("--limit", type=int, default=None, help="試しに先頭の何枚だけ処理する")
    p.add_argument("--save-mesh", action="store_true",
                   help="逆写像を {split}/meshes/{元の名前}.npz に保存する（評価で検出結果を元の座標へ"
                        "戻すときに使う。val だけでよい）")
    return p.parse_args()


def main():
    args = parse_args()
    with open(args.ann) as f:
        coco = json.load(f)
    anns_by_img = defaultdict(list)                # 画像 id -> その画像の正解
    for a in coco["annotations"]:
        anns_by_img[a["image_id"]].append(a)
    images = coco["images"][:args.limit] if args.limit else coco["images"]
    # 同じ大きさの画像を続けて処理する（make_deformed_dataset.py と同じ並べ方）
    images = sorted(images, key=lambda im: (im["height"], im["width"], im["id"]))
    jobs = [(im, anns_by_img[im["id"]]) for im in images]

    for ratio in args.area_ratios:
        build_one_ratio(coco, jobs, args, ratio)


if __name__ == "__main__":
    main()
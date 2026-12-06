"""
oracle/coco_eval.py

評価コード（tools/eval_orig_coords.py, tools/eval_warped_coords.py）が共通に使う部品。
  - setup_logger      : コンソールと .log ファイルの両方に出すロガー
  - load_records      : transforms.json を読み、画像 id → クラスタの list にする（相似変換で使う形）
  - evaluate_coco     : pycocotools で COCO 評価し、12 項目を返す（検出の面積を差し替えることもできる）
  - write_summary     : 全倍率・全方式の結果を表（Markdown と CSV）にする。
                        最初の倍率との差（引き算）の表も付ける

前回からの変更点: 新規作成（評価コードで重なっていた部分をまとめた）
"""
import contextlib
import csv
import io
import json
import logging

import numpy as np
from pycocotools.cocoeval import COCOeval

# COCO の 12 項目の名前（COCOeval.stats の順。maxDets は pycocotools の既定 1 / 10 / 100）
STAT_NAMES = ["mAP", "mAP_50", "mAP_75", "mAP_s", "mAP_m", "mAP_l",
              "AR_1", "AR_10", "AR_100", "AR_s", "AR_m", "AR_l"]


def setup_logger(log_path, name=None):
    """コンソールと .log ファイルの両方に出すロガーを作る。"""
    logger = logging.getLogger(name or log_path)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for handler in (logging.FileHandler(log_path, encoding="utf-8"), logging.StreamHandler()):
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    return logger


def load_records(path):
    """
    transforms.json を読む。
    戻り値: (画像 id（文字列）→ 記録の list（json のまま）,
             画像 id（int）→ クラスタの list（oracle.transform の関数がそのまま使える形）)
    """
    with open(path) as f:
        records = json.load(f)["images"]
    clusters = {int(k): [{"src": np.array(r["src"]), "dst": np.array(r["dst"]), "scale": r["scale"],
                          **({"parts": r["parts"]} if "parts" in r else {})} for r in recs]
                for k, recs in records.items()}
    return records, clusters


def evaluate_coco(coco_gt, dets, dt_areas=None):
    """
    COCO 評価をする。
    coco_gt : 正解の COCO オブジェクト
    dets    : 検出結果の list（[x, y, w, h], score, category_id, image_id）
    dt_areas: None でなければ、検出ごとの面積（dets と同じ順）。サイズ区分ごとの評価で、
              どの正解とも一致しなかった検出（誤検出）をどの区分に数えるかは検出の面積で決まるので、
              その面積を差し替えるときに使う（変形後の座標での評価用）
    戻り値: (12 項目の dict, pycocotools が表示した文字列)
    """
    dets = [dict(d) for d in dets]                 # loadRes は渡した dict を書き換えるので写しを使う
    with contextlib.redirect_stdout(io.StringIO()):
        coco_dt = coco_gt.loadRes(dets)
    if dt_areas is not None:
        # loadRes は検出に 1 から順に id を振り、area = w * h を入れる。それを差し替える
        for i, area in enumerate(dt_areas, 1):
            coco_dt.anns[i]["area"] = float(area)
    ev = COCOeval(coco_gt, coco_dt, "bbox")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    return dict(zip(STAT_NAMES, [float(v) for v in ev.stats])), buf.getvalue()


def write_summary(rows, md_path, csv_path, logger, title):
    """
    全倍率・全方式の結果を表にして保存する。
    rows: {"ratio", "method", 12 項目} の list
    表 1: 値そのもの（小数 4 桁）
    表 2: 方式ごとに、いちばん小さい倍率との差（表 1 の 4 桁の値どうしの引き算）
    """
    keys = ["ratio", "method"] + STAT_NAMES
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)

    head = "| 倍率 | 方式 | " + " | ".join(STAT_NAMES) + " |"
    sep = "| --- | --- | " + " | ".join(["---"] * len(STAT_NAMES)) + " |"
    lines = [f"# {title}", "", "## 値", "", head, sep]
    for r in rows:
        lines.append(f"| {r['ratio']} | {r['method']} | " + " | ".join(f"{r[k]:.4f}" for k in STAT_NAMES) + " |")

    # 差は、表に出した 4 桁の値どうしで引く（丸めてから引くので、表の数で確かめられる）
    lines += ["", "## いちばん小さい倍率との差（引き算）", "", head, sep]
    base = {}
    for r in sorted(rows, key=lambda r: r["ratio"]):
        base.setdefault(r["method"], r)
    for r in rows:
        b = base[r["method"]]
        diffs = [round(r[k], 4) - round(b[k], 4) for k in STAT_NAMES]
        lines.append(f"| {r['ratio']} | {r['method']} | " + " | ".join(f"{d:+.4f}" for d in diffs) + " |")
    text = "\n".join(lines)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    logger.info("表:\n" + text)
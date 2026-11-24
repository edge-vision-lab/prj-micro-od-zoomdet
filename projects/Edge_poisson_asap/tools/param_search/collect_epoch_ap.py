"""
全試行・全評価エポックの AP（mAP / mAP_s など）と AR を集めて CSV に保存するスクリプト。
ログは各試行フォルダの train_console.log を読む（読み方は trial_log_parser.py を参照）。
Optuna から書き出した試行一覧の CSV を渡すと、状態（COMPLETE / PRUNED）とパラメータも付ける。

出力（--out_dir に保存）:
  epoch_ap_long.csv        : 1 行 = 1 試行の 1 エポック（trial, epoch, mAP..., score, state, パラメータ）
  epoch_ap_at_<E>.csv      : 指定エポック E での値を試行ごとに 1 行にした表（同じエポックで全試行を比べる用）
  collect_epoch_ap.log     : 実行中に表示した内容（警告を含む）

使い方の例:
  python projects/Edge_poisson_asap/tools/param_search/collect_epoch_ap.py \
    --study_dir /home/saito-rina/workspace/work_dirs/optuna_poisson_asap \
    --trials_csv work_dirs/optuna_poisson_asap/trials.csv --epoch 20 \
    --out_dir ./work_dirs/optuna_result/epoch_ap
"""
import argparse
import csv
import logging
from pathlib import Path

from trial_log_parser import collect_study

# 試行一覧 CSV から付け足す列（Optuna の trials_dataframe() を書き出した列名）
#   n_fold は一覧 CSV の列ではなく、train と val の折り返し枚数を足して作る列（load_trial_info を参照）
TRIAL_INFO_COLUMNS = ["state", "n_fold", "params_asap_ratio", "params_scale_expand", "params_scale_shrink"]
# 折り返し枚数を足し合わせる元の列（一覧 CSV の列名）
FOLD_COLUMNS = ["user_attrs_n_fold_train", "user_attrs_n_fold_val"]
# 出力 CSV の指標の列の並び（AR は train_console.log から読めたときだけ値が入る）
METRIC_COLUMNS = ["mAP", "mAP_50", "mAP_75", "mAP_s", "mAP_m", "mAP_l", "score",
                  "AR_100", "AR_300", "AR_1000", "AR_s", "AR_m", "AR_l"]


def setup_logger(out_dir):
    """画面とファイル（collect_epoch_ap.log）の両方に出力するロガーを作る"""
    logger = logging.getLogger("collect_epoch_ap")
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for handler in (logging.StreamHandler(),
                    logging.FileHandler(Path(out_dir) / "collect_epoch_ap.log", encoding="utf-8")):
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    return logger


def count_folds(r):
    """
    一覧 CSV の 1 行から、折り返しが起きた画像の枚数（train と val の合計）を返す。
    どちらかが空欄（まだ生成が終わっていない試行など）のときは空欄を返す。
    CSV では "104" や "104.0" のどちらの形でも書かれうるので、float を通して整数にする。
    """
    values = [r.get(c, "") for c in FOLD_COLUMNS]
    if any(v in ("", "nan", "NaN") for v in values):
        return ""
    return sum(int(float(v)) for v in values)


def load_trial_info(trials_csv):
    """試行一覧 CSV を読み、{試行番号: {state, n_fold, params_...}} を返す（CSV がなければ空の辞書）"""
    if trials_csv is None:
        return {}
    info = {}
    with open(trials_csv, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            row_info = {c: r.get(c, "") for c in TRIAL_INFO_COLUMNS}
            row_info["n_fold"] = count_folds(r)  # train + val の折り返し枚数
            info[int(r["number"])] = row_info
    return info


def attach_trial_info(rows, info):
    """各行に試行の状態とパラメータを付け足す（一覧 CSV にない試行は空欄）"""
    for row in rows:
        row.update(info.get(row["trial"], {c: "" for c in TRIAL_INFO_COLUMNS}))
    return rows


def pick_epoch(rows, epoch, logger):
    """
    指定エポックの行だけを取り出す。
    そのエポックの値がない試行（ログが途中まで・未実行など）は警告に名前を出して除く。
    """
    picked = [r for r in rows if r["epoch"] == epoch]
    found = {r["trial"] for r in picked}
    missing = sorted({r["trial"] for r in rows} - found)
    if missing:
        logger.warning("epoch %d の値がない試行: %s", epoch, missing)
    return picked


def write_csv(path, rows, columns):
    """行リストを指定した列順で CSV に書き出す（数値は小数 4 桁に丸める）"""
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow({c: (round(v, 4) if isinstance(v, float) else v) for c, v in r.items()})


def parse_args():
    """コマンドライン引数を読む"""
    p = argparse.ArgumentParser(description="全試行・全エポックの mAP / mAP_s をログから集める")
    p.add_argument("--study_dir", required=True, help="trial_XXX フォルダが並んでいる study のフォルダ")
    p.add_argument("--trials_csv", default=None, help="Optuna の試行一覧 CSV（状態とパラメータを付けたいとき）")
    p.add_argument("--epoch", type=int, default=20, help="試行どうしを比べるエポック（既定 20）")
    p.add_argument("--out_dir", default="./epoch_ap", help="出力先フォルダ")
    return p.parse_args()


def main():
    """ログを集め、long 形式と指定エポックの 2 種類の CSV を保存する"""
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(out_dir)

    # ログの読み取りと、試行一覧の状態・パラメータの付け足し
    rows = collect_study(args.study_dir)
    rows = attach_trial_info(rows, load_trial_info(args.trials_csv))
    n_trials = len({r["trial"] for r in rows})
    logger.info("%d 試行・%d 行を読み取りました（%s）", n_trials, len(rows), args.study_dir)

    columns = ["trial", "epoch"] + METRIC_COLUMNS + TRIAL_INFO_COLUMNS

    # 全試行・全エポック
    long_path = out_dir / "epoch_ap_long.csv"
    write_csv(long_path, rows, columns)
    logger.info("保存: %s", long_path)

    # 指定エポックだけを score の高い順に並べたもの
    picked = sorted(pick_epoch(rows, args.epoch, logger), key=lambda r: -r["score"])
    at_path = out_dir / f"epoch_ap_at_{args.epoch}.csv"
    write_csv(at_path, picked, columns)
    logger.info("保存: %s（%d 試行）", at_path, len(picked))
    for r in picked[:5]:
        logger.info("  上位: trial %d  score %.4f  mAP %.3f  mAP_s %.3f  %s",
                    r["trial"], r["score"], r["mAP"], r["mAP_s"], r.get("state", ""))


if __name__ == "__main__":
    main()
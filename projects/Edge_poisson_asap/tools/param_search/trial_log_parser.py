"""
Optuna 各試行の学習ログから、評価エポックごとの AP（mAP / mAP_s など）と AR を読み取るモジュール。

読み取るログ:
  <study_dir>/trial_XXX/train_console.log を優先して読む（AR まで書かれているため）。
  ない場合だけ、MMEngine の <タイムスタンプ>/<タイムスタンプ>.log を読む（こちらは AR が書かれていない）。

1 回の評価は、ログ上で次の順に並んでいる:
  1. COCOeval の表示（"Average Precision (AP) @[...] = ..." と "Average Recall (AR) @[...] = ..." の行）
  2. クラス別の表と bbox_mAP_copypaste の行
  3. "Epoch(val) [20][69/69] ... coco/bbox_mAP: 0.1820 ... coco/bbox_mAP_s: 0.1090 ..." の行
  そこで、1 の AR を一時的に覚えておき、3 の行が来たらそのエポックの値としてまとめる。
"""
import re
from pathlib import Path

# 探索の設定ファイル（同じフォルダにある）。スコアの基準値 AP_BASE / APS_BASE をここから使う
import optuna_settings as S

# AR まで書かれているコンソールログのファイル名
CONSOLE_LOG_NAME = "train_console.log"

# val 結果の行からエポック番号を取り出す正規表現（"Epoch(val) [20][69/69]" の 20 の部分）
VAL_EPOCH_RE = re.compile(r"Epoch\(val\)\s*\[(\d+)\]")
# 同じ行から各 AP を取り出す正規表現（"coco/bbox_mAP: 0.1820" の形）
METRIC_RE = {
    "mAP": re.compile(r"coco/bbox_mAP:\s*([0-9.]+)"),
    "mAP_50": re.compile(r"coco/bbox_mAP_50:\s*([0-9.]+)"),
    "mAP_75": re.compile(r"coco/bbox_mAP_75:\s*([0-9.]+)"),
    "mAP_s": re.compile(r"coco/bbox_mAP_s:\s*([0-9.]+)"),
    "mAP_m": re.compile(r"coco/bbox_mAP_m:\s*([0-9.]+)"),
    "mAP_l": re.compile(r"coco/bbox_mAP_l:\s*([0-9.]+)"),
}
# COCOeval の AR の行（例 "Average Recall (AR) @[ IoU=0.50:0.95 | area= small | maxDets=1000 ] = 0.19708"）
AR_RE = re.compile(
    r"Average Recall\s+\(AR\)\s*@\[\s*IoU=0\.50:0\.95\s*\|\s*area=\s*(\w+)\s*\|\s*maxDets=\s*(\d+)\s*\]\s*=\s*([0-9.]+)")
# AR の行の (area, maxDets) と、出力する列名の対応
AR_COLUMN_NAMES = {
    ("all", 100): "AR_100",
    ("all", 300): "AR_300",
    ("all", 1000): "AR_1000",
    ("small", 1000): "AR_s",
    ("medium", 1000): "AR_m",
    ("large", 1000): "AR_l",
}
# 試行フォルダ名（trial_000 など）から試行番号を取り出す正規表現
TRIAL_DIR_RE = re.compile(r"trial_(\d+)$")


def trial_score(ap, ap_s):
    """全体 AP と小物体 AP を、一様縮小を基準とした相対値にして同じ重みで平均したスコア（1.0 で一様縮小と同等）"""
    return 0.5 * ap / S.AP_BASE + 0.5 * ap_s / S.APS_BASE


def parse_ar_line(line):
    """1 行が COCOeval の AR の行なら (列名, 値) を返し、そうでなければ None を返す"""
    m = AR_RE.search(line)
    if m is None:
        return None
    name = AR_COLUMN_NAMES.get((m.group(1), int(m.group(2))))
    if name is None:
        return None
    return name, float(m.group(3))


def parse_val_line(line):
    """
    1 行が val 結果の行なら (epoch, AP の辞書) を返し、そうでなければ None を返す。
    mAP と mAP_s の両方が見つからない行は使わない（途中で切れた行などを除くため）。
    """
    m_epoch = VAL_EPOCH_RE.search(line)
    if m_epoch is None:
        return None
    metrics = {}
    for name, pattern in METRIC_RE.items():
        m = pattern.search(line)
        if m is not None:
            metrics[name] = float(m.group(1))
    if "mAP" not in metrics or "mAP_s" not in metrics:
        return None
    return int(m_epoch.group(1)), metrics


def parse_log_file(log_path):
    """
    1 つのログファイルを読み、{epoch: 指標の辞書} を返す。
    AR の行は直後の val 結果の行と同じエポックの値としてまとめる。
    """
    results = {}
    pending_ar = {}  # まだエポックが決まっていない AR（次の val 結果の行で使う）
    with open(log_path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            ar = parse_ar_line(line)
            if ar is not None:
                pending_ar[ar[0]] = ar[1]
                continue
            parsed = parse_val_line(line)
            if parsed is not None:
                epoch, metrics = parsed
                metrics.update(pending_ar)
                results[epoch] = metrics  # 同じエポックが 2 回出たら後の値を使う
                pending_ar = {}
    return results


def find_log_files(trial_dir):
    """
    試行フォルダの中で読むログを古い順に返す。
    train_console.log があればそれだけを使う（AR まで書かれているため）。
    ない場合は MMEngine のログ（<タイムスタンプ>/<タイムスタンプ>.log）を使う。
    タイムスタンプのフォルダ名（例 20261120_193512）は名前順に並べると時刻順になる。
    """
    trial_dir = Path(trial_dir)
    console_log = trial_dir / CONSOLE_LOG_NAME
    if console_log.exists():
        return [console_log]
    logs = [p for p in trial_dir.glob("*/*.log") if p.stem == p.parent.name]
    return sorted(logs)


def parse_trial_dir(trial_dir):
    """試行フォルダ内のログを古い順に読み、{epoch: 指標の辞書} にまとめて返す"""
    results = {}
    for log_path in find_log_files(trial_dir):
        results.update(parse_log_file(log_path))  # 新しいログの値で上書き
    return results


def collect_study(study_dir):
    """
    study フォルダ以下の trial_XXX を全部読み、
    [{trial, epoch, mAP, ..., AR_..., score}, ...] の行リスト（試行番号・エポック順）を返す。
    """
    rows = []
    trial_dirs = []
    for d in Path(study_dir).iterdir():
        m = TRIAL_DIR_RE.search(d.name)
        if d.is_dir() and m:
            trial_dirs.append((int(m.group(1)), d))
    for trial_no, d in sorted(trial_dirs):
        for epoch, metrics in sorted(parse_trial_dir(d).items()):
            row = {"trial": trial_no, "epoch": epoch, **metrics}
            row["score"] = trial_score(metrics["mAP"], metrics["mAP_s"])
            rows.append(row)
    return rows


if __name__ == "__main__":
    # 動作確認: 貼り付けてもらったログ（trial 5, epoch 20）の一部を一時ファイルにして読み取れるか確かめる
    import tempfile

    sample = """\
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.29566
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=300 ] = 0.29783
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=1000 ] = 0.29789
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=1000 ] = 0.19708
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=1000 ] = 0.43529
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=1000 ] = 0.51976
11/20 21:35:44 - mmengine - INFO - Epoch(val) [20][69/69]    coco/bbox_mAP: 0.1820  coco/bbox_mAP_50: 0.3490  coco/bbox_mAP_75: 0.1740  coco/bbox_mAP_s: 0.1090  coco/bbox_mAP_m: 0.2730  coco/bbox_mAP_l: 0.3930  data_time: 0.0045  time: 0.0362
11/21 13:06:04 - mmengine - INFO - Epoch(train) [21][ 50/809]  base_lr: 5.7063e-03  loss: 3.6135
"""
    with tempfile.NamedTemporaryFile("w", suffix=".log", delete=False, encoding="utf-8") as f:
        f.write(sample)
    result = parse_log_file(f.name)
    print("読み取り結果:", result)
    # Optuna の記録値 0.97957 と一致すれば OK
    print("score:", round(trial_score(result[20]["mAP"], result[20]["mAP_s"]), 5))
    Path(f.name).unlink()
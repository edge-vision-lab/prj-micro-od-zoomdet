"""
Optuna の1試行分の処理をまとめたファイル。
  画像生成 → 学習（途中の val を見て枝刈り）→ スコア計算 → 後片付け

試行ごとのフォルダに残るログ（すべて .log）:
  generate_train.log, generate_val.log : 画像生成の画面出力（先頭に実行したコマンド）
  train_console.log                    : 学習の画面出力
  <日時>/<日時>.log                     : mmengine 自身が書く学習ログ

設定（パス・コマンド・範囲）は optuna_settings.py、探索の本体は optuna_search.py。

動作確認（__main__）:
  既存の学習結果のフォルダを渡すと、val の記録を読んでスコアを表示する。
  探索を始める前に、キー名（coco/bbox_mAP など）や scalars.json の場所が合っているかを確かめるのに使う。
    python projects/Edge_poisson_asap/tools/param_search/optuna_trial.py work_dirs/yolox_tiny_visdrone_uniform_e50
"""
import fcntl
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import optuna_settings as S


# ===========================================================================
# 小さな部品
# ===========================================================================
def fill_template(template, **values):
    """コマンドの雛形（文字列のリスト）の {名前} を、試行ごとの値で埋めたリストを返す"""
    return [part.format(**values) for part in template]


def make_env():
    """自作の評価クラス（edge_poisson_asap）を読み込めるよう、PYTHONPATH にプロジェクトを加えた環境変数を返す"""
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{S.PROJECT_DIR}:{env.get('PYTHONPATH', '')}"
    return env


def trial_score(ap, ap_s):
    """全体 AP と小物体 AP を、一様縮小を基準とした相対値にして同じ重みで平均したスコア（1.0 で一様縮小と同等）"""
    return 0.5 * ap / S.AP_BASE + 0.5 * ap_s / S.APS_BASE


@contextmanager
def file_lock(lock_path):
    """
    ロックファイルを使って、ある処理を同時に1つのプロセスだけが行えるようにする。
    使い方: with file_lock(S.GPU_LOCK_PATH): 学習 …
    2つのプロセスで探索するとき、一方が学習している間、もう一方は画像生成までは進めて、学習の前で待つ。
    """
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)          # 空くまで待つ
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)      # 学習が終わったら（失敗・打ち切りでも）手放す


# ===========================================================================
# val の記録の読み取り
# ===========================================================================
def read_val_history(work_dir):
    """
    学習フォルダの scalars.json（mmengine が書き出す記録）から val の結果を読み、
    [(エポック, mAP, mAP_s), ...] をエポック順に返す。まだ val がなければ空のリストを返す。
    scalars.json は work_dir/<日時>/vis_data/scalars.json にあり、1行が1回分の記録（JSON）。
    """
    history = {}
    for path in sorted(Path(work_dir).glob("*/vis_data/scalars.json")):
        for line in path.read_text().splitlines():
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue  # 書き込み途中の行は飛ばす
            if S.METRIC_AP_KEY in record and S.METRIC_APS_KEY in record:
                # val の行では step がエポック番号
                history[int(record["step"])] = (record[S.METRIC_AP_KEY], record[S.METRIC_APS_KEY])
    return [(epoch, ap, ap_s) for epoch, (ap, ap_s) in sorted(history.items())]


def best_of_history(history):
    """val の記録のうち、スコアが最も高かった回を (スコア, エポック, mAP, mAP_s) で返す"""
    epoch, ap, ap_s = max(history, key=lambda h: trial_score(h[1], h[2]))
    return trial_score(ap, ap_s), epoch, ap, ap_s


# ===========================================================================
# 画像生成・学習・後片付け
# ===========================================================================
def build_generate_cmd(split, params, data_dir):
    """
    make_deformed_dataset.py で1つの分割（train または val）を作るコマンドを組み立てる。
    split: optuna_settings.GEN_SPLITS の1要素。出力先は {data_dir}/{split名}
    """
    cmd = ["python", S.GEN_SCRIPT,
           "--ann", split["ann"],
           "--img-dir", split["img_dir"],
           "--out-dir", str(data_dir / split["name"]),
           "--scale-expand", str(params["scale_expand"]),
           "--scale-shrink", str(params["scale_shrink"]),
           "--w-target", str(params["w_target"]),
           "--w-asap", str(params["w_asap"]),
           *S.BBOX_ARGS,
           "--workers", str(S.GEN_WORKERS)]
    if split["save_mesh"]:
        cmd.append("--save-mesh")   # 評価で元の座標に戻すため（val だけ）
    return cmd


def count_folds(log_text):
    """生成ログの「裏返りのあった画像: N 枚」から N を取り出す。見つからなければ None"""
    match = re.search(r"裏返りのあった画像: (\d+) 枚", log_text)
    return int(match.group(1)) if match else None


def generate_dataset(params, data_dir, log_dir):
    """
    変形後のデータセット（train と val）を生成し、分割ごとの裏返りのあった画像の枚数を返す。
    - 画面出力は分割ごとに log_dir/generate_{分割名}.log に保存する（先頭に実行したコマンドも残す）
    - CPU の処理なので GPU のロックの外で行う（もう一方のプロセスの学習中に進められる）
    - 生成どうしは同時に1つだけにする（メモリ使用量を抑えるため）
    - 生成スクリプトは別プロセスで動かすので、行列の分解のキャッシュは試行ごとに解放される
    Returns: {"train": 枚数, "val": 枚数}（ログから読めなければ None）
    """
    n_folds = {}
    with file_lock(S.GEN_LOCK_PATH):
        for split in S.GEN_SPLITS:
            cmd = build_generate_cmd(split, params, data_dir)
            log_path = log_dir / f"generate_{split['name']}.log"
            with open(log_path, "w") as log:
                log.write("$ " + subprocess.list2cmdline(cmd) + "\n")   # 後で条件を確認できるよう、コマンドも残す
                log.flush()
                subprocess.run(cmd, cwd=S.WORKSPACE, env=make_env(),
                               stdout=log, stderr=subprocess.STDOUT, check=True)
            n_folds[split["name"]] = count_folds(log_path.read_text())
    return n_folds


def build_train_cmd(data_dir, work_dir):
    """学習コマンドを組み立てる（データの場所と val の間隔だけを --cfg-options で上書きする）"""
    cfg_options = fill_template(S.TRAIN_CFG_OPTIONS, data_dir=data_dir)
    return ["python", "tools/train.py", S.TRAIN_CFG, "--auto-scale-lr",
            "--work-dir", str(work_dir), "--cfg-options", *cfg_options]


def stop_process(proc):
    """学習を打ち切る。データ読み込みの子プロセスも残らないよう、プロセスグループごと止める"""
    os.killpg(proc.pid, signal.SIGTERM)
    try:
        proc.wait(timeout=60)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)   # 止まらなければ強制終了
        proc.wait()


def train_with_pruning(trial, data_dir, work_dir, should_prune_fn):
    """
    学習を動かしながら val の記録を定期的に読み、途中のスコアを Optuna に知らせる。
    見込みが低いと判定されたら学習を止めて optuna.TrialPruned を投げる。
    should_prune_fn: 報告後に打ち切るかを判定する関数（optuna を使わない動作確認のために引数にしている）
    Returns: val の記録 [(エポック, mAP, mAP_s), ...]
    """
    import optuna

    work_dir.mkdir(parents=True, exist_ok=True)
    cmd = build_train_cmd(data_dir, work_dir)
    reported = set()   # Optuna にすでに知らせたエポック

    with open(work_dir / "train_console.log", "w") as log:
        # start_new_session=True で新しいプロセスグループにし、打ち切り時にまとめて止められるようにする
        proc = subprocess.Popen(cmd, cwd=S.WORKSPACE, env=make_env(),
                                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while True:
                finished = proc.poll() is not None   # 先に終了を確認してから記録を読む（最後の val を取りこぼさないため）
                for epoch, ap, ap_s in read_val_history(work_dir):
                    if epoch in reported:
                        continue
                    trial.report(trial_score(ap, ap_s), step=epoch)
                    reported.add(epoch)
                    if not finished and should_prune_fn():
                        stop_process(proc)
                        raise optuna.TrialPruned(f"epoch {epoch} で打ち切り")
                if finished:
                    break
                time.sleep(S.POLL_SECONDS)
        except BaseException:
            # Ctrl+C などで探索ごと止めたときも、学習を残さない
            if proc.poll() is None:
                stop_process(proc)
            raise

    if proc.returncode != 0:
        raise RuntimeError(f"学習が失敗しました（{work_dir / 'train_console.log'} を確認）")
    history = read_val_history(work_dir)
    if not history:
        raise RuntimeError(f"val の記録が見つかりません（キー名 {S.METRIC_AP_KEY} を確認）")
    return history


def cleanup(data_dir, work_dir):
    """
    容量を空けるための後片付け。
    - 生成したデータセットは丸ごと消す（最良のパラメータは後で生成し直せる）
    - 重みは best_*.pth だけ残し、epoch_*.pth は消す
    - ログ・scalars.json・設定のコピーなど結果の記録は残す
    """
    shutil.rmtree(data_dir, ignore_errors=True)
    for ckpt in Path(work_dir).glob("epoch_*.pth"):
        ckpt.unlink()


# ===========================================================================
# 動作確認：既存の学習結果から val の記録とスコアを表示する
# ===========================================================================
if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("使い方: python optuna_trial.py <既存の学習フォルダ（work_dirs/...）>")
        sys.exit(1)
    history = read_val_history(sys.argv[1])
    if not history:
        print(f"val の記録が見つかりません。scalars.json の場所かキー名（{S.METRIC_AP_KEY}）を確認してください")
        sys.exit(1)
    print(f"{'epoch':>5} {'mAP':>7} {'mAP_s':>7} {'score':>7}")
    for epoch, ap, ap_s in history:
        print(f"{epoch:5d} {ap:7.4f} {ap_s:7.4f} {trial_score(ap, ap_s):7.4f}")
    score, epoch, ap, ap_s = best_of_history(history)
    print(f"最高: epoch {epoch}  mAP {ap:.4f}  mAP_s {ap_s:.4f}  score {score:.4f}")
"""
Optuna によるポアソン＋ASAP変形のパラメータ探索（本体）。

探索するパラメータ（3つ）:
  scale_expand : 拡大する辺の倍率
  scale_shrink : 縮小する辺の倍率
  asap_ratio   : 重みの比 w_asap / w_target（w_target は 1 に固定し、w_asap = asap_ratio とする）
評価: 学習中の val のうち最も良かった回の  0.5*mAP/一様縮小mAP + 0.5*mAP_s/一様縮小mAP_s

使い方（mmdet の作業場所で、tmux の中で実行する）:
  pip install optuna                    # 未インストールなら
  # 1つ目のプロセス
  python projects/Edge_poisson_asap/tools/param_search/optuna_search.py --timeout-hours 96 --worker-id 0
  # 2つ目のプロセス（別の tmux ウィンドウで。生成と学習を並行させたいとき。--worker-id を変える）
  python projects/Edge_poisson_asap/tools/param_search/optuna_search.py --timeout-hours 96 --worker-id 1
  # 途中結果の確認（学習を始めず、これまでの結果を表示するだけ）
  python projects/Edge_poisson_asap/tools/param_search/optuna_search.py --show
  # コマンドの確認（実行せず、既定値の試行で使うコマンドを表示するだけ）
  python projects/Edge_poisson_asap/tools/param_search/optuna_search.py --dry-run

止めても記録（optuna_journal.log）が残るので、同じコマンドで再開できる。

残るログ（すべて .log。work_dirs/optuna_poisson_asap/ の中）:
  search_worker{番号}.log : 探索の画面出力（Optuna の試行の開始・終了・打ち切りなど）
  results.log            : --show や探索終了時に表示した結果一覧（表示のたびに上書き）
  trial_XXX/ の中         : 生成・学習のログ（optuna_trial.py の説明を参照）
  optuna_journal.log     : Optuna の探索記録そのもの（再開に使う。消さないこと）
"""
import argparse
import logging
import subprocess

import optuna

import optuna_settings as S
from optuna_trial import (best_of_history, build_generate_cmd, build_train_cmd, cleanup,
                          file_lock, generate_dataset, train_with_pruning)


# ===========================================================================
# ログの準備
# ===========================================================================
def setup_search_log(worker_id):
    """
    Optuna の画面出力（試行の開始・終了・打ち切り、エラー）を、画面に加えて .log ファイルにも残す。
    プロセスごとに別のファイル（search_worker0.log など）にする。追記なので、再開しても前の分は消えない
    """
    S.OPTUNA_ROOT.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(S.OPTUNA_ROOT / S.SEARCH_LOG_TEMPLATE.format(worker_id=worker_id),
                                  encoding="utf-8")
    handler.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s %(message)s"))
    optuna.logging.get_logger("optuna").addHandler(handler)


# ===========================================================================
# study（探索全体の記録）の準備
# ===========================================================================
def create_storage():
    """複数のプロセスから同時に書き込める記録ファイル（JournalStorage）を作る。Optuna 3.x と 4.x の両方に対応"""
    S.STORAGE_PATH.parent.mkdir(parents=True, exist_ok=True)
    try:
        from optuna.storages.journal import JournalFileBackend          # Optuna 4.x
        backend = JournalFileBackend(str(S.STORAGE_PATH))
    except ImportError:
        backend = optuna.storages.JournalFileStorage(str(S.STORAGE_PATH))  # Optuna 3.x
    return optuna.storages.JournalStorage(backend)


def create_study(worker_id=0):
    """
    study を作る（すでにあれば読み込んで続きから）。
    - TPE の multivariate=True: パラメータ同士の関係（例: 拡大率と比の組み合わせ）も考えて次の値を選ぶ
    - TPE の constant_liar=True: 2プロセスで並行したとき、結果待ちの試行と似た値ばかり選ばないようにする
    - MedianPruner: 同じエポックの中央値より悪い試行を打ち切る
    worker_id: プロセスごとに乱数の種をずらすための番号（同じ種だと2プロセスが同じ値を選んでしまう）
    """
    sampler = optuna.samplers.TPESampler(seed=S.SEED + worker_id, multivariate=True, constant_liar=True)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=S.PRUNE_STARTUP_TRIALS,
                                         n_warmup_steps=S.PRUNE_WARMUP_EPOCHS)
    study = optuna.create_study(study_name=S.STUDY_NAME, storage=create_storage(),
                                direction="maximize", sampler=sampler, pruner=pruner,
                                load_if_exists=True)
    # 既定値を最初に必ず試す（すでに入っていれば追加しない）
    study.enqueue_trial(S.DEFAULT_PARAMS, skip_if_exists=True)
    return study


# ===========================================================================
# 1試行分の処理
# ===========================================================================
def suggest_params(trial):
    """探索範囲からパラメータを選び、生成スクリプトに渡す形（w_target, w_asap）にして返す"""
    scale_expand = trial.suggest_float("scale_expand", *S.SCALE_EXPAND_RANGE)
    scale_shrink = trial.suggest_float("scale_shrink", *S.SCALE_SHRINK_RANGE)
    asap_ratio = trial.suggest_float("asap_ratio", *S.ASAP_RATIO_RANGE, log=True)
    return {"scale_expand": scale_expand, "scale_shrink": scale_shrink,
            "w_target": S.W_TARGET, "w_asap": S.W_TARGET * asap_ratio}


def objective(trial):
    """1試行: パラメータを選ぶ → 画像生成 → 学習（枝刈りあり）→ 最も良かった val のスコアを返す"""
    params = suggest_params(trial)
    name = f"trial_{trial.number:03d}"
    data_dir = S.DATA_ROOT / name          # この試行のデータセット（学習後に消す）
    work_dir = S.OPTUNA_ROOT / name        # この試行の学習結果（残す）
    work_dir.mkdir(parents=True, exist_ok=True)
    trial.set_user_attr("work_dir", str(work_dir))

    try:
        # 画像生成は CPU なので、もう一方のプロセスが学習している間に進めておける（生成どうしは1つずつ）
        n_folds = generate_dataset(params, data_dir, work_dir)
        # 裏返りの枚数は、打ち切られた試行でも一覧で見られるよう、学習の前に記録する
        trial.set_user_attr("n_fold_train", n_folds["train"])
        trial.set_user_attr("n_fold_val", n_folds["val"])
        # 学習は GPU を使うので、同時に1つだけ
        with file_lock(S.GPU_LOCK_PATH):
            history = train_with_pruning(trial, data_dir, work_dir, trial.should_prune)
    finally:
        # 成功・失敗・打ち切りのどれでも、生成データと途中の重みは消す
        cleanup(data_dir, work_dir)

    score, epoch, ap, ap_s = best_of_history(history)
    # 後で表にできるよう、最良の回の値を記録しておく
    trial.set_user_attr("best_epoch", epoch)
    trial.set_user_attr("mAP", ap)
    trial.set_user_attr("mAP_s", ap_s)
    return score


# ===========================================================================
# 結果の表示・コマンドの確認
# ===========================================================================
def show_results(study):
    """
    これまでの試行を一覧にし、最良の試行を表示する。
    表示した内容は results.log にも保存し（表示のたびに上書き）、表計算用に trials.csv にも書き出す
    """
    df = study.trials_dataframe(attrs=("number", "value", "params", "user_attrs", "state", "duration"))
    lines = [df.to_string()]
    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if completed:
        best = study.best_trial
        lines.append(f"最良: trial {best.number}  score {best.value:.4f}  params {best.params}  "
                     f"mAP {best.user_attrs.get('mAP')}  mAP_s {best.user_attrs.get('mAP_s')}  "
                     f"裏返り train {best.user_attrs.get('n_fold_train')} / val {best.user_attrs.get('n_fold_val')}")
    text = "\n".join(lines)
    print(text)
    S.RESULTS_LOG_PATH.write_text(text + "\n", encoding="utf-8")
    csv_path = S.OPTUNA_ROOT / "trials.csv"
    df.to_csv(csv_path, index=False)
    print(f"\n一覧を {S.RESULTS_LOG_PATH} と {csv_path} に保存しました")


def dry_run():
    """既定値の試行で実際に使うコマンドを表示する（何も実行しない）。設定の書き換え漏れの確認用"""
    params = {"scale_expand": S.DEFAULT_PARAMS["scale_expand"],
              "scale_shrink": S.DEFAULT_PARAMS["scale_shrink"],
              "w_target": S.W_TARGET, "w_asap": S.W_TARGET * S.DEFAULT_PARAMS["asap_ratio"]}
    data_dir = S.DATA_ROOT / "trial_dryrun"
    work_dir = S.OPTUNA_ROOT / "trial_dryrun"
    for split in S.GEN_SPLITS:
        print(f"生成（{split['name']}）:", subprocess.list2cmdline(build_generate_cmd(split, params, data_dir)))
    print("学習:", subprocess.list2cmdline(build_train_cmd(data_dir, work_dir)))


# ===========================================================================
# 実行
# ===========================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ポアソン＋ASAP変形のパラメータ探索")
    parser.add_argument("--timeout-hours", type=float, default=96.0,
                        help="このプロセスで新しい試行を始めるのをやめるまでの時間（実行中の試行は最後まで続く）")
    parser.add_argument("--n-trials", type=int, default=None, help="このプロセスで行う試行数の上限")
    parser.add_argument("--worker-id", type=int, default=0,
                        help="プロセスの番号。2つ目のプロセスでは 1 にする（乱数の種をずらすため）")
    parser.add_argument("--show", action="store_true", help="これまでの結果を表示するだけ")
    parser.add_argument("--dry-run", action="store_true", help="使うコマンドを表示するだけ")
    args = parser.parse_args()

    if args.dry_run:
        dry_run()
    else:
        if not args.show:
            setup_search_log(args.worker_id)
        study = create_study(args.worker_id)
        if not args.show:
            study.optimize(objective, n_trials=args.n_trials, timeout=args.timeout_hours * 3600,
                           # 1試行が失敗しても探索全体は止めず、次の試行へ進む
                           catch=(subprocess.CalledProcessError, RuntimeError))
        show_results(study)
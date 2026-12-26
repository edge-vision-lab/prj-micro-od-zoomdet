"""
重み付きポアソン変形 + 追い越し禁止・4隅外積の制約（ASAP を使わない新しい solver）

ポアソン＋ASAP（edge_poisson_asap/poisson_asap_solver.py）とは別の方式なので、このフォルダに分けた。
外からは solver.py の deform_mesh_weighted だけを使えばよい
（poisson_asap_warp.build_forward_map(..., solver="weighted") から呼ばれる）。

ファイルの役割（上から順に、下のファイルが上のファイルを使う）
  mesh.py        : メッシュの部品。辺の列挙、辺ごとの目標倍率と重み、連立方程式、
                   裏返り（4隅の外積）と追い越しの判定
  constraints.py : 窓1つ分の最適化問題。追い越し禁止（一次式）と4隅の外積（非線形）の制約を作り、
                   逐次二次計画法（Clarabel）か trust-constr（作成者のコード B と同じ）で解く
  solver.py      : 1枚分の変形。制約なしで全体を解き、制約を破っている所のまわりの窓だけを
                   解き直す（SquareMeshDeformer。名前は B のまま）。入口の deform_mesh_weighted と
                   動作確認（__main__）もここ

処理の流れ（deform_mesh_weighted）
  1. 辺ごとの目標倍率と重みを決め、重み付きポアソンの連立方程式を作る        … mesh.py
  2. 制約なしで全体を解く（x と y で同じ行列を1回分解）                         … solver.py
  3. 制約を破っているセルを探し、そのまわりに窓を作る                           … solver.py
  4. 窓ごとに制約付きの問題を解き、全体を確かめ直す（最大4回）                  … constraints.py, solver.py

動作確認: projects/Edge_poisson_asap/ で
    python -m edge_poisson_asap.weighted.solver
"""
"""
重み付きポアソン変形 + 追い越し禁止・4隅外積の制約（全体の手順5 を置き換える新しい solver）
置き場所: projects/Edge_poisson_asap/edge_poisson_asap/weighted/solver.py（旧 poisson_weighted_solver.py）

ベースにした元コード: 作成者のコード B（SquareMeshDeformer）。メソッド名は B のまま使う。
  - solve_unconstrained                  : 制約なしの重み付きポアソン（B と同じ式）
  - solve_with_cross_product_constraints : 制約付き（B と同じ目的関数・同じ外積の制約）
今のコード（poisson_asap_solver.py）との違い
  - ASAP 項はない。辺ごとの重み（拡大 w_expand・縮小 w_shrink・種類違い w_mix）で、
    目標を満たせない分のずれをどこで吸収するかを決める
  - x と y が独立し、係数行列（重み付きラプラシアン）が x, y で共通になる。
    そのため「2N 元の系」ではなく「N 元の系1つを右辺2本で解く」形になり、
    重みが画像ごとに変わって毎回分解し直しても、800x600 で数秒で済む
B からの変更点
  - 縦 N x 横 M・y 下向きに対応（今のコードの座標の約束に合わせた）
  - 制約付きの問題をメッシュ全体ではなく「窓」ごとに解く（下の【窓ごとに解く理由】）
  - 追い越し禁止（A の方法1 と同じ不等式）を追加し、constraint で
    "none" / "order" / "cross" / "both" を選べるようにした
  - 最適化の結果を確かめ、制約を満たせなかった窓の数を info に残す（B は確かめていなかった）

【窓ごとに解く理由と手順】
  B のようにメッシュ全体に外積の制約を課すと、800x600 では制約が約190万本になり、
  trust-constr では現実的な時間で解けない。そこで:
    1. まず制約なしで全体を解く（ほとんどの場所はこれで制約を満たす）
    2. 制約を満たさないセルを探し、それを含む区画（tile x tile セル）に余白 margin を足した窓を作る
    3. 窓の中のノードだけを動かし、窓の縁と外は今の位置で固定して、B と同じ問題を解く
    4. 全体をもう一度確かめ、まだ満たさない所があれば余白を広げて繰り返す（max_rounds 回まで）
  注意: 窓の外を固定するので、メッシュ全体で解いた場合と完全には同じ解にならない（近似）。
        tile=None にすると、B と同じくメッシュ全体を1つの窓として解く（小さいメッシュ用）。

動作確認: projects/Edge_poisson_asap/ で
    python -m edge_poisson_asap.weighted.solver
"""
import time

import numpy as np
import scipy.sparse.linalg as spla

from .mesh import (FIXED, EXPAND, SHRINK, initial_coords, _build_edges,
                                    _build_corner_triplets, edge_kinds, edge_scales_weights,
                                    build_weighted_system, _build_reduced_system,
                                    corner_cross, check_flipped_cells, order_violations,
                                    edges_to_cells)
from .constraints import (WindowProblem, build_order_matrix,
                                           CrossConstraint, solve_window)

# 制約の種類
CONSTRAINTS = ("none", "order", "cross", "both")
# 「まだ制約を満たしていない」と判定するときの余裕（下限の 90% 未満を違反とみなす）。
# trust-constr の解は下限ちょうどに張り付くことが多く、丸め誤差で何度も窓を作り直さないため
DETECT_SLACK = 0.9


class SquareMeshDeformer:
    """
    1枚分（ノード種別が決まったメッシュ）の重み付きポアソン変形。
    名前は B のまま（B は正方形だけだったが、ここでは縦 N x 横 M に対応）。
    使い方:
        dfm = SquareMeshDeformer(node_types)              # node_types: (N, M)。外周は FIXED
        dfm.set_targets(2.0, 0.5, w_expand=10.0, w_shrink=1.0)
        V, info = dfm.solve_with_cross_product_constraints(constraint="both")
    """

    def __init__(self, node_types):
        node_types = np.asarray(node_types)
        self.N, self.M = node_types.shape
        if self.N < 3 or self.M < 3:
            raise ValueError("メッシュは縦横とも 3 ノード以上必要です")
        self.node_types = node_types
        self.V0 = initial_coords(self.N, self.M)                       # 変形前の位置
        self.edge_i, self.edge_j, self.is_h = _build_edges(self.N, self.M)
        # 辺の始点の (行, 列)。窓の中の辺を選ぶときに使う（始点は終点より左か上にある）
        self.edge_r, self.edge_c = np.divmod(self.edge_i, self.M)
        self.triplets = _build_corner_triplets(self.N, self.M)
        self.kind = edge_kinds(node_types, self.edge_i, self.edge_j)
        self.fixed = (node_types.ravel() == FIXED)                     # 外周（常に固定）
        self.L = self.rhs = None

    def set_targets(self, s_expand, s_shrink, w_expand=1.0, w_shrink=1.0, w_mix=None):
        """辺ごとの目標倍率と重みを決め、全体の連立方程式 L V = rhs を作る"""
        scale, weight = edge_scales_weights(self.kind, s_expand, s_shrink,
                                            w_expand, w_shrink, w_mix)
        self.L, self.rhs = build_weighted_system(self.edge_i, self.edge_j, scale, weight, self.V0)

    # ------------------------------------------------------------------
    # 制約なし（B の solve_unconstrained）
    # ------------------------------------------------------------------
    def solve_unconstrained(self):
        """
        制約なしの重み付きポアソンを解く（B と同じ式）。外周以外の全ノードを自由にする。
        x と y は同じ行列なので、LU 分解は1回で右辺2本を解く。
        """
        L_uu, b_u, free_idx = _build_reduced_system(self.L, self.rhs, ~self.fixed, self.V0)
        V = self.V0.copy()
        V[free_idx] = spla.splu(L_uu, permc_spec="MMD_AT_PLUS_A").solve(b_u)
        return V

    # ------------------------------------------------------------------
    # 制約付き（B の solve_with_cross_product_constraints を窓ごとに解く形にしたもの）
    # ------------------------------------------------------------------
    def solve_with_cross_product_constraints(self, constraint="both", min_area_ratio=0.05,
                                             min_edge_ratio=0.1, tile=16, margin=6,
                                             max_rounds=4, maxiter=30, optimizer="sqp"):
        """
        constraint    : "none"（制約なし） / "order"（追い越し禁止） / "cross"（4隅外積） / "both"
        min_area_ratio: 4隅の外積の下限（B と同じ。変形前は 1）
        min_edge_ratio: 追い越し禁止で、隣どうしの最小の間隔（A の方法1 と同じ。変形前は 1）
        tile, margin  : 窓の大きさ（セル数）と余白。tile=None ならメッシュ全体を1つの窓にする
                        （ダミーのマップでは 16+6 の方が 32+8 より速かった: 約21秒 対 約46秒）
        max_rounds    : 確かめ直し・解き直しの最大回数（回ごとに余白を2倍にする）
        maxiter       : 窓1つあたりの繰り返しの上限（sqp では近似の作り直しの回数）
        optimizer     : "sqp"（既定。Clarabel を使う）か "trust-constr"（B と同じ。小さいメッシュ用）
        Returns: V (N*M, 2), info（窓の数や、最後まで制約を満たせなかったセルの数など）
        """
        if constraint not in CONSTRAINTS:
            raise ValueError(f"constraint は {CONSTRAINTS} のどれかです（指定: {constraint}）")
        self.use_order = constraint in ("order", "both")
        self.use_cross = constraint in ("cross", "both")
        self.eps_area, self.eps_order = min_area_ratio, min_edge_ratio
        self.optimizer, self.maxiter = optimizer, maxiter

        t0 = time.perf_counter()
        V = self.solve_unconstrained()
        info = {"time_unconstrained": time.perf_counter() - t0, "n_windows": 0,
                "n_window_failed": 0, "rounds": 0}
        info["n_bad_before"] = int(self.find_bad_cells(V).sum())
        t1 = time.perf_counter()
        if constraint != "none":
            for rnd in range(max_rounds):
                bad = self.find_bad_cells(V)
                if not bad.any():
                    break
                info["rounds"] = rnd + 1
                for box in self.make_windows(bad, tile, margin * (2 ** rnd)):
                    V, ok = self.solve_one_window(V, box)
                    info["n_windows"] += 1
                    info["n_window_failed"] += int(not ok)
        info["time_constrained"] = time.perf_counter() - t1
        info["n_bad_after"] = int(self.find_bad_cells(V).sum())
        info["n_flipped_cells"] = int(check_flipped_cells(V, self.N, self.M, self.triplets).sum())
        return V, info

    def find_bad_cells(self, V):
        """
        制約を満たしていないセル (N-1, M-1) を探す（窓を作る場所）。
        何も制約を使わない設定では、裏返り（外積 <= 0）のセルを返す（記録用）。
        """
        use_order = getattr(self, "use_order", False)
        use_cross = getattr(self, "use_cross", False)
        if not (use_order or use_cross):
            return check_flipped_cells(V, self.N, self.M, self.triplets)
        bad = np.zeros((self.N - 1, self.M - 1), bool)
        if use_cross:
            bad |= check_flipped_cells(V, self.N, self.M, self.triplets,
                                       eps=self.eps_area * DETECT_SLACK)
        if use_order:
            bad_edge = order_violations(V, self.edge_i, self.edge_j, self.is_h,
                                        self.eps_order * DETECT_SLACK)
            bad |= edges_to_cells(bad_edge, self.edge_i, self.edge_j, self.N, self.M)
        return bad

    def make_windows(self, bad, tile, margin):
        """
        制約を満たさないセルを含む区画ごとに、余白を足した窓を作る。
        区画はメッシュを tile x tile セルに区切ったもの。窓はノードの範囲 (r0, r1, c0, c1)（両端を含む）。
        tile=None なら、メッシュ全体を1つの窓にする（B と同じ解き方）。
        """
        N, M = self.N, self.M
        if tile is None:
            return [(0, N - 1, 0, M - 1)]
        boxes = []
        for tr in range(0, N - 1, tile):
            for tc in range(0, M - 1, tile):
                if not bad[tr:tr + tile, tc:tc + tile].any():
                    continue
                # 区画のセル範囲に余白を足し、ノードの範囲にする（セル r..r+t-1 はノード r..r+t）
                r0, c0 = max(tr - margin, 0), max(tc - margin, 0)
                r1 = min(tr + tile + margin, N - 1)
                c1 = min(tc + tile + margin, M - 1)
                boxes.append((r0, r1, c0, c1))
        return boxes

    def solve_one_window(self, V, box):
        """
        窓 box = (r0, r1, c0, c1) の内側のノードだけを動かして、B と同じ問題を解く。
        窓の縁のノードと窓の外は今の位置 V のまま固定する。
        解いた結果、窓の中の違反セルがかえって増えた場合は採用せず、元の V を返す。
        Returns: (新しい V, 窓の中の制約をすべて満たせたか)
        """
        r0, r1, c0, c1 = box
        N, M = self.N, self.M
        inside = np.zeros((N, M), bool)
        inside[r0 + 1:r1, c0 + 1:c1] = True                  # 窓の縁は固定（境界条件）
        free_mask = inside.ravel() & ~self.fixed
        if not free_mask.any():
            return V, True
        L_uu, b_u, free_idx = _build_reduced_system(self.L, self.rhs, free_mask, V)
        prob = WindowProblem(free_idx, V, L_uu, b_u)
        order, cross = self._window_constraints(prob, free_mask, box)
        u, _ = solve_window(prob, order, cross, self.eps_area, self.optimizer, self.maxiter)
        V_new = V.copy()
        V_new[free_idx, 0], V_new[free_idx, 1] = u[:prob.n_free], u[prob.n_free:]
        n_before, n_after = self._window_violations(V, box), self._window_violations(V_new, box)
        if n_after > n_before:
            return V, False
        return V_new, n_after == 0

    def _window_cells(self, box):
        """窓の中のセルの番号（セル (r, c) の番号は r * (M-1) + c）"""
        r0, r1, c0, c1 = box
        rr, cc = np.meshgrid(np.arange(r0, r1), np.arange(c0, c1), indexing="ij")
        return (rr * (self.M - 1) + cc).ravel()

    def _window_constraints(self, prob, free_mask, box):
        """窓の中の制約を作る（使わない種類は None）。Returns: (order, cross)"""
        order = cross = None
        if self.use_order:
            # 少なくとも一端が自由ノードの辺だけ（両端とも固定の辺は動かせないので入れない）
            sel = free_mask[self.edge_i] | free_mask[self.edge_j]
            order = build_order_matrix(prob, self.edge_i[sel], self.edge_j[sel],
                                       self.is_h[sel], self.eps_order)
        if self.use_cross:
            cells = self._window_cells(box)
            rows = (4 * cells[:, None] + np.arange(4)).ravel()   # 各セルの4隅の3点組の行
            cross = CrossConstraint(prob, self.triplets[rows])
        return order, cross

    def _window_violations(self, V, box):
        """
        窓の中で、まだ制約を満たさない箇所の数（外積は4隅の数、追い越し禁止は辺の数）。
        メッシュ全体を数え直すと窓1つごとに約0.1秒かかるので、窓の中の3点組と辺だけを見る。
        """
        r0, r1, c0, c1 = box
        n_bad = 0
        if self.use_cross:
            cells = self._window_cells(box)
            rows = (4 * cells[:, None] + np.arange(4)).ravel()
            n_bad += int((corner_cross(V, self.triplets[rows]) < self.eps_area * DETECT_SLACK).sum())
        if self.use_order:
            # 両端とも窓の中（縁を含む）にある辺だけを選ぶ（終点は始点の右か下に1つずれた所）
            er, ec = self.edge_r, self.edge_c
            sel = ((er >= r0) & (er + ~self.is_h <= r1) & (ec >= c0) & (ec + self.is_h <= c1))
            n_bad += int(order_violations(V, self.edge_i[sel], self.edge_j[sel], self.is_h[sel],
                                          self.eps_order * DETECT_SLACK).sum())
        return n_bad


# ===========================================================================
# 今のコード（poisson_asap_warp.build_forward_map）から呼ぶ入口
# ===========================================================================
def deform_mesh_weighted(grid_shape, node_types, scale_expand=2.0, scale_shrink=0.5,
                         w_expand=1.0, w_shrink=1.0, w_mix=None, constraint="both",
                         min_area_ratio=0.05, min_edge_ratio=0.1, tile=16, margin=6,
                         max_rounds=4, maxiter=30, optimizer="sqp"):
    """
    poisson_asap_solver.deform_mesh と同じ形の入口（戻り値に info を1つ足した）。
    grid_shape: (N, M)、node_types: (N, M) の 0:固定, 1:拡大, 2:縮小（外周は固定）
    Returns: (orig_mesh, out_mesh, info)  orig_mesh, out_mesh は (N, M, 2)
    """
    N, M = grid_shape
    node_types = np.asarray(node_types)
    if node_types.shape != (N, M):
        raise ValueError(f"node_types の形 {node_types.shape} がメッシュ {(N, M)} と違います")
    dfm = SquareMeshDeformer(node_types)
    dfm.set_targets(scale_expand, scale_shrink, w_expand, w_shrink, w_mix)
    V, info = dfm.solve_with_cross_product_constraints(
        constraint, min_area_ratio, min_edge_ratio, tile, margin, max_rounds, maxiter, optimizer)
    return dfm.V0.reshape(N, M, 2), V.reshape(N, M, 2), info


# ===========================================================================
# 動作確認（B の main と同じ条件 + 実サイズでの時間）
# ===========================================================================
def _types_with_region(N, M, rects):
    """外周を固定、rects の範囲を拡大、残りを縮小にしたノード種別を作る"""
    t = np.full((N, M), SHRINK, dtype=np.int8)
    for rs, cs in rects:
        t[rs, cs] = EXPAND
    t[0, :] = t[-1, :] = t[:, 0] = t[:, -1] = FIXED
    return t


def _print_info(tag, V, info, N, M):
    """結果を1行で表示する（裏返りセルは B と同じ4隅の判定）"""
    flipped = int(check_flipped_cells(V, N, M).sum())
    print(f"  {tag:30s} 裏返りセル={flipped:4d}  違反セル {info['n_bad_before']}->{info['n_bad_after']}  "
          f"窓={info['n_windows']} (失敗 {info['n_window_failed']})  "
          f"時間 制約なし {info['time_unconstrained']:.2f}s + 制約 {info['time_constrained']:.2f}s")


def run_and_visualize():
    # 1. B の main と同じ厳しい条件（15x15、右端の近くに拡大領域、倍率2.6、重み比1000）
    #    全体を1つの窓にして、B と同じ trust-constr と、速い sqp の結果を比べる
    print("=== 1. B の main と同じ条件（15x15）===")
    types = _types_with_region(15, 15, [(slice(4, 11), slice(8, 13))])
    params = dict(scale_expand=2.6, scale_shrink=0.5, w_expand=1000.0, w_shrink=1.0)
    results = {}
    for c in CONSTRAINTS:
        for optim in (("sqp",) if c == "none" else ("sqp", "trust-constr")):
            _, V, info = deform_mesh_weighted((15, 15), types, constraint=c, tile=None,
                                              optimizer=optim, **params)
            results[(c, optim)] = V
            _print_info(f"{c} / {optim}（全体を1窓）", V.reshape(-1, 2), info, 15, 15)
    diff = np.abs(results[("both", "sqp")] - results[("both", "trust-constr")]).max()
    print(f"  both の sqp と trust-constr の位置の差: 最大 {diff:.4f} 画素")
    _, V, info = deform_mesh_weighted((15, 15), types, constraint="both", tile=4, margin=2, **params)
    _print_info("both / sqp（窓 4+余白2）", V.reshape(-1, 2), info, 15, 15)
    diff = np.abs(V - results[("both", "sqp")]).max()
    print(f"  窓ごとに解いた場合と全体で解いた場合の位置の差: 最大 {diff:.4f} 画素")

    # 2. 実サイズ（800x600）: 正方形の拡大領域をランダムに置いたダミーのマップ
    print("=== 2. 実サイズ 800x600（ダミーのマップ、拡大2.0/縮小0.5）===")
    rng = np.random.default_rng(0)
    rects = []
    for _ in range(40):
        y, x = rng.integers(1, 600 - 30), rng.integers(1, 800 - 30)
        rects.append((slice(y, y + 29), slice(x, x + 29)))
    types = _types_with_region(600, 800, rects)
    for w_e in (1.0, 10.0):
        for c in ("none", "order", "both"):
            _, V, info = deform_mesh_weighted((600, 800), types, 2.0, 0.5, w_expand=w_e, constraint=c)
            _print_info(f"w_expand={w_e:g}, {c}", V.reshape(-1, 2), info, 600, 800)


if __name__ == "__main__":
    run_and_visualize()
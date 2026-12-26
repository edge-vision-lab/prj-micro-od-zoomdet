"""
重み付きポアソン変形の制約（窓1つ分の最適化問題を作って解く部品）
置き場所: projects/Edge_poisson_asap/edge_poisson_asap/weighted/constraints.py（旧 poisson_weighted_constraints.py）

ベースにした元コード: 作成者のコード B の solve_with_cross_product_constraints。
B ではメッシュ全体を1つの問題として解いていたが、800x600（約48万ノード）では
制約が約190万本になり解けないため、ここでは「窓（メッシュの一部の長方形）」の中だけを
1つの問題にする。窓の外のノードは今の位置のまま固定する（weighted/solver.py を参照）。

作る制約は2種類（どちらを使うかは選べる）
  1. 追い越し禁止（order）: 作成者のコード A の方法1 と同じ一次式の不等式
       水平エッジ: x_右 - x_左 >= eps_order,  垂直エッジ: y_下 - y_上 >= eps_order
     行の中で左右の順番、列の中で上下の順番が入れ替わらないようにする。
  2. 4隅の外積（cross）: B と同じ非線形の不等式
       各セルの4隅で (B-A) x (C-B) >= eps_area
     セルが凸で裏返っていないことを保証する（追い越し禁止だけでは、せん断による裏返りは防げない）。

解き方（optimizer で選ぶ）
  - "sqp"（既定）: 逐次二次計画法。外積の制約をいまの位置のまわりで一次式に近似し、
      「二次式の目的関数 + 一次式の制約」の問題（二次計画問題）を Clarabel で解く、を繰り返す。
      近似がずれすぎないよう、1回に動ける量を trust 画素までに制限する（信頼領域）。
      B の trust-constr より速い（B の main の条件で約 8 秒 -> 約 0.5 秒）。pip install clarabel が必要。
  - "trust-constr": B と同じ方法（scipy）。小さいメッシュでの確認用。

変数の並び（B と同じ）: u = [窓内の自由ノードの x ..., 窓内の自由ノードの y ...]
"""
import numpy as np
import scipy.sparse as sp
import scipy.optimize as opt

# 変更: Clarabel が使うスレッドの数。既定（0 = 自動）では PC の全コアぶんのスレッドを立てるため、
# make_deformed_dataset.py で複数のプロセスを並列に動かすと、スレッドがコアを奪い合って
# 1枚あたりが10倍以上遅くなった（研究室PC、12並列）。並列はプロセスの数で行うので、1本に固定する
CLARABEL_MAX_THREADS = 1


class WindowProblem:
    """
    窓1つ分の最適化問題（目的関数と変数の対応）をまとめたもの。
      free_idx : 窓内で動かすノードの番号（全体の番号）
      V_work   : 全ノードの今の位置 (n, 2)。窓の外と窓の縁はこの値のまま固定される
      L_uu, b_u: 自由ノードの連立方程式（mesh.py の _build_reduced_system の出力）
    目的関数は B と同じ 0.5 u^T H u - b^T u（H は x, y で同じ L_uu を並べたブロック対角）。
    """

    def __init__(self, free_idx, V_work, L_uu, b_u):
        self.free_idx = free_idx
        self.n_free = free_idx.size
        self.V_work = V_work.copy()     # 制約の値を計算するときに、固定ノードの位置をここから読む
        self.H = sp.block_diag((L_uu, L_uu), format="csc")
        self.b = np.concatenate([b_u[:, 0], b_u[:, 1]])
        # 全ノード番号 -> 変数の位置（-1 は固定ノード）。B の node_to_free と同じ
        self.node_to_free = np.full(V_work.shape[0], -1, dtype=np.int64)
        self.node_to_free[free_idx] = np.arange(self.n_free)

    # --- 目的関数（B と同じ）---
    def objective(self, u):
        return 0.5 * float(u @ (self.H @ u)) - float(self.b @ u)

    def gradient(self, u):
        return self.H @ u - self.b

    def hessian(self, u):
        return self.H

    def pack(self, V):
        """全ノードの位置 V から変数 u を取り出す"""
        return np.concatenate([V[self.free_idx, 0], V[self.free_idx, 1]])

    def unpack(self, u):
        """変数 u を V_work に書き戻して、全ノードの位置として返す（B の unpack_u）"""
        self.V_work[self.free_idx, 0] = u[:self.n_free]
        self.V_work[self.free_idx, 1] = u[self.n_free:]
        return self.V_work

    def var(self, nodes, dim):
        """ノード番号 -> 変数の列番号（dim=0 が x、1 が y）。固定ノードは -1"""
        f = self.node_to_free[nodes]
        return np.where(f >= 0, f + dim * self.n_free, -1)


# ===========================================================================
# 追い越し禁止（一次式）
# ===========================================================================
def build_order_matrix(prob, edge_i, edge_j, is_h, eps_order):
    """
    追い越し禁止の一次式の制約 A u >= lb（A の方法1 の build_1d_constraint を x, y まとめて作るもの）。
    edge_i, edge_j, is_h: 窓の中で、少なくとも一端が自由ノードの辺
    行 k: (j 側の座標) - (i 側の座標) >= eps_order。固定ノードの座標は右辺 lb へ移す。
    Returns: (A, lb)。対象の辺がなければ None
    """
    if edge_i.size == 0:
        return None
    dim = np.where(is_h, 0, 1)                  # 水平は x、垂直は y を見る
    cj, ci = prob.var(edge_j, dim), prob.var(edge_i, dim)
    k = np.arange(edge_i.size)
    rows = np.concatenate([k[cj >= 0], k[ci >= 0]])
    cols = np.concatenate([cj[cj >= 0], ci[ci >= 0]])
    vals = np.concatenate([np.ones((cj >= 0).sum()), -np.ones((ci >= 0).sum())])
    A = sp.csr_matrix((vals, (rows, cols)), shape=(edge_i.size, 2 * prob.n_free))
    Vf = prob.V_work
    fixed_part = np.where(cj < 0, Vf[edge_j, dim], 0.0) - np.where(ci < 0, Vf[edge_i, dim], 0.0)
    return A, eps_order - fixed_part


# ===========================================================================
# 4隅の外積（非線形。値・ヤコビアン・ヘッセ行列は B と同じ式）
# ===========================================================================
class CrossConstraint:
    """
    4隅の外積 c(u) = (B-A) x (C-B) の値と微分（B の constraint_fun / jac / hess と同じ式）。
    triplets: 窓の中のセルの4隅の3点組（_build_corner_triplets の該当行）
    """

    def __init__(self, prob, triplets):
        self.prob = prob
        self.A_idx, self.B_idx, self.C_idx = triplets[:, 0], triplets[:, 1], triplets[:, 2]
        self.m = triplets.shape[0]
        # 各制約の (xA, xB, xC, yA, yB, yC) の変数の列番号（固定ノードは -1）
        self.var_cols = np.column_stack([
            prob.var(self.A_idx, 0), prob.var(self.B_idx, 0), prob.var(self.C_idx, 0),
            prob.var(self.A_idx, 1), prob.var(self.B_idx, 1), prob.var(self.C_idx, 1)])
        self.jac_rows = np.repeat(np.arange(self.m), 6)
        self.jac_cols = self.var_cols.ravel()
        self.valid = self.jac_cols >= 0

    def fun(self, u):
        V = self.prob.unpack(u)
        e1 = V[self.B_idx] - V[self.A_idx]
        e2 = V[self.C_idx] - V[self.B_idx]
        return e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]

    def jac(self, u):
        V = self.prob.unpack(u)
        xA, yA = V[self.A_idx, 0], V[self.A_idx, 1]
        xB, yB = V[self.B_idx, 0], V[self.B_idx, 1]
        xC, yC = V[self.C_idx, 0], V[self.C_idx, 1]
        # 外積を各座標で偏微分したもの（B と同じ6つ）
        vals = np.column_stack([yB - yC, yC - yA, yA - yB, xC - xB, xA - xC, xB - xA]).ravel()
        return sp.csr_matrix((vals[self.valid], (self.jac_rows[self.valid], self.jac_cols[self.valid])),
                             shape=(self.m, 2 * self.prob.n_free))

    def hess(self, u, v):
        """ラグランジュ乗数 v で重み付けしたヘッセ行列（B と同じ12組。trust-constr 用）"""
        xA, xB, xC, yA, yB, yC = (self.var_cols[:, i] for i in range(6))
        pairs = [(xA, yB, 1.0), (yB, xA, 1.0), (xA, yC, -1.0), (yC, xA, -1.0),
                 (xB, yC, 1.0), (yC, xB, 1.0), (xB, yA, -1.0), (yA, xB, -1.0),
                 (xC, yA, 1.0), (yA, xC, 1.0), (xC, yB, -1.0), (yB, xC, -1.0)]
        rows, cols, vals = [], [], []
        for r, c, s in pairs:
            ok = (r >= 0) & (c >= 0)
            rows.append(r[ok]); cols.append(c[ok]); vals.append(s * v[ok])
        n = 2 * self.prob.n_free
        return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                             shape=(n, n))


# ===========================================================================
# 窓1つ分を解く
# ===========================================================================
def solve_window(prob, order, cross, eps_area, optimizer="sqp", maxiter=30, trust=1.0):
    """
    order : build_order_matrix の (A, lb) か None
    cross : CrossConstraint か None
    Returns: (u, 制約をすべて満たせたか)
    """
    u0 = prob.pack(prob.V_work)
    if optimizer == "trust-constr":
        return _solve_trust_constr(prob, order, cross, eps_area, u0)
    if optimizer == "sqp":
        return _solve_sqp(prob, order, cross, eps_area, u0, maxiter, trust)
    raise ValueError(f'optimizer は "sqp" か "trust-constr" です（指定: {optimizer}）')


def _solve_trust_constr(prob, order, cross, eps_area, u0, maxiter=300):
    """B と同じ trust-constr で解く（小さいメッシュでの確認用。大きいと非常に遅い）"""
    cons = []
    if order is not None:
        cons.append(opt.LinearConstraint(order[0], order[1], np.inf))
    if cross is not None:
        cons.append(opt.NonlinearConstraint(cross.fun, eps_area, np.inf, jac=cross.jac, hess=cross.hess))
    res = opt.minimize(prob.objective, u0, method="trust-constr", jac=prob.gradient,
                       hess=prob.hessian, constraints=cons,
                       options={"gtol": 1e-7, "xtol": 1e-7, "maxiter": maxiter})
    return res.x, _feasible(res.x, order, cross, eps_area)


def _feasible(u, order, cross, eps_area, slack=0.9):
    """制約を（下限の slack 倍まで）満たしているか"""
    ok = True
    if order is not None:
        ok &= bool((order[0] @ u >= order[1] - (1 - slack) * np.abs(order[1]) - 1e-6).all())
    if cross is not None:
        ok &= bool((cross.fun(u) >= slack * eps_area).all())
    return ok


def _violation(u, order, cross, eps_area):
    """制約を破っている量の合計（追い越し禁止・外積とも、下限に足りない分を足す）"""
    v = 0.0
    if order is not None:
        v += float(np.maximum(order[1] - order[0] @ u, 0.0).sum())
    if cross is not None:
        v += float(np.maximum(eps_area - cross.fun(u), 0.0).sum())
    return v


def _linear_rows(u, order, cross, eps_area):
    """
    いまの位置 u のまわりで制約を一次式 C u >= d にする（追い越し禁止はそのまま、外積は近似）。
      外積: c(u) ≈ c(u_k) + J (u - u_k) >= eps_area  ->  J u >= eps_area - c(u_k) + J u_k
    """
    C_list, d_list = [], []
    if order is not None:
        C_list.append(order[0]); d_list.append(order[1])
    if cross is not None:
        J = cross.jac(u)
        C_list.append(J); d_list.append(eps_area - cross.fun(u) + J @ u)
    return sp.vstack(C_list, format="csr"), np.concatenate(d_list)


def _qp_step(prob, u, C, d, rho, trust):
    """
    制約を「破ってもよいが、破った量 s に罰金 rho をかける」形にした二次計画問題を Clarabel で解く:
      最小化  0.5 u^T H u - b^T u + rho * sum(s)
      条件    C u + s >= d,  s >= 0,  u_k - trust <= u <= u_k + trust
    s があるので、近似した制約が満たせない場合でも必ず解がある（弾性化）。
    Clarabel（内点法）は OSQP より、重みの比が大きい問題で速く正確だった（15x15 で 3〜6 倍）。
    Returns: 新しい u（解けなかったら None）
    """
    import clarabel   # 使うときだけ読み込む（制約なしで使う場合は不要）

    n, m = u.size, d.size
    # 重み（例 1000）が大きいと数値的に解きにくくなるので、目的関数を係数の最大値 h で割って
    # 大きさをそろえる（全体を正の数で割っても最適な u は変わらない。rho も同じ h で割る）
    h = float(prob.H.diagonal().max())
    P = sp.block_diag((sp.triu(prob.H) / h, sp.csc_matrix((m, m))), format="csc")
    q = np.concatenate([-prob.b / h, np.full(m, rho / h)])
    I_m = sp.identity(m, format="csr")
    Z_mn, Z_nm, I_n = sp.csr_matrix((m, n)), sp.csr_matrix((n, m)), sp.identity(n, format="csr")
    # Clarabel の形「A x + 余り = b、余り >= 0」（つまり A x <= b）にするため、>= の式は符号を反転する
    A = sp.vstack([-sp.hstack([C, I_m]),          # C u + s >= d       -> -(C u + s) <= -d
                   -sp.hstack([Z_mn, I_m]),       # s >= 0             -> -s <= 0
                   sp.hstack([I_n, Z_nm]),        # u <= u_k + trust（信頼領域の上側）
                   -sp.hstack([I_n, Z_nm])],      # u >= u_k - trust（信頼領域の下側）
                  format="csc")
    b = np.concatenate([-d, np.zeros(m), u + trust, -(u - trust)])
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.max_threads = CLARABEL_MAX_THREADS   # 変更: スレッドの奪い合いを防ぐ（上の説明を参照）
    sol = clarabel.DefaultSolver(P, q, A, b, [clarabel.NonnegativeConeT(b.size)], settings).solve()
    x = np.asarray(sol.x)
    if x.size != n + m or not np.all(np.isfinite(x)):
        return None
    return x[:n]


def _solve_sqp(prob, order, cross, eps_area, u, maxiter, trust, trust_max=4.0):
    """
    逐次二次計画法（制約を弾性化し、信頼領域の大きさを調整する形）。
      1. いまの位置のまわりで制約を一次式にし、_qp_step で1歩ぶん動く先を求める
      2. 「目的関数 + rho x 制約を破っている量」（merit）が減ったら採用して信頼領域を広げ、
         減らなかったら採用せずに信頼領域を半分にする（外積の近似がずれすぎたため）
      3. 制約を満たし、動きが十分小さくなったら終わり
    追い越し禁止だけなら近似がないので、信頼領域を大きくして1回で解く。
    rho は目的関数の係数（重み）の最大値に比例させ、制約を破るより目的関数を悪くする方が
    得になるようにしている。
    """
    rho = 100.0 * float(prob.H.diagonal().max())
    merit = lambda x: prob.objective(x) + rho * _violation(x, order, cross, eps_area)
    if cross is None:
        trust = 1e6                                   # 追い越し禁止だけ: 一次式なので制限不要
    phi = phi_prev = merit(u)
    for it in range(maxiter):
        C, d = _linear_rows(u, order, cross, eps_area)
        u_new = _qp_step(prob, u, C, d, rho, trust)
        if u_new is None:
            trust *= 0.5
            continue
        phi_new = merit(u_new)
        step = np.abs(u_new - u).max()
        if phi_new < phi - 1e-9 * abs(phi) or cross is None:
            u, phi = u_new, phi_new                   # 採用
            trust = min(2.0 * trust, trust_max) if cross is not None else trust
        else:
            trust *= 0.5                              # 不採用: 動ける量を減らしてやり直す
        if cross is None:
            break
        # 終わる条件: 制約を満たしていて、動きが小さい（0.01 画素未満）か merit がほぼ減らなくなった
        if _feasible(u, order, cross, eps_area) and (step < 1e-2 or abs(phi_prev - phi) < 1e-6 * abs(phi)):
            break
        if trust < 1e-4:
            break
        phi_prev = phi
    return u, _feasible(u, order, cross, eps_area)
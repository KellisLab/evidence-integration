"""Logistic-regression tools for the robustness analyses of the adoption fits.

  * ml_trace       the Newton fit of analysis/cross_domain_fit._logit (at most
                   60 iterations, ridge 1e-8, no step control), with diagnostics
                   for convergence and the size of the last step;
  * ml_long        the unpenalized fit run much longer, which shows divergence
                   under separation;
  * firth          Firth-penalized logistic regression (Jeffreys-prior penalty
                   0.5 log|X'WX|) by Newton-Raphson with step capping and
                   step-halving on the penalized log-likelihood;
  * separation     linear-programming detection of complete and quasi-complete
                   separation (Konis 2007) and of the coefficients that are
                   infinite under maximum likelihood;
  * mnl            baseline-category multinomial logit by Newton, small ridge.

The functions ending in `_w` are the same estimators on frequency-weighted
unique rows, for cluster bootstraps. Every function takes a dense design X
(n x p, intercept column included) and a 0/1 outcome y.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import linprog


def _expit(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


# ------------------------------------------------- ML as in the cross-domain fit
def ml_trace(X, y, ridge=1e-8, iters=60, tol=1e-8):
    """The fit of analysis/cross_domain_fit._logit (same clipping, ridge,
    iteration cap and stopping rule), with diagnostics: iterations used,
    whether the stopping rule was met, the last step, the final score and
    the largest absolute linear predictor."""
    b = np.zeros(X.shape[1])
    it, conv, step = 0, False, np.zeros_like(b)
    for it in range(1, iters + 1):
        p = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))
        W = np.clip(p * (1 - p), 1e-9, None)
        H = X.T @ (X * W[:, None]) + ridge * np.eye(X.shape[1])
        step = np.linalg.solve(H, X.T @ (y - p))
        b += step
        if np.max(np.abs(step)) < tol:
            conv = True
            break
    p = _expit(X @ b)
    return b, {"iters": it, "converged": conv, "max_last_step": float(np.max(np.abs(step))),
               "max_score": float(np.max(np.abs(X.T @ (y - p)))),
               "max_abs_eta": float(np.max(np.abs(X @ b)))}


def ml_long(X, y, iters=400, tol=1e-10):
    """Unpenalized ML by Newton with step capping (|step| <= 5) and no ridge
    beyond 1e-12, run up to `iters` iterations. Under separation the
    coefficients along the separating direction keep growing."""
    b = np.zeros(X.shape[1])
    conv = False
    for _ in range(iters):
        eta = np.clip(X @ b, -500, 500)
        p = _expit(eta)
        W = np.clip(p * (1 - p), 1e-300, None)
        H = X.T @ (X * W[:, None]) + 1e-12 * np.eye(X.shape[1])
        try:
            step = np.linalg.solve(H, X.T @ (y - p))
        except np.linalg.LinAlgError:
            break
        big = np.max(np.abs(step))
        if big > 5:
            step *= 5 / big
        b += step
        if big < tol:
            conv = True
            break
    return b, conv


# ------------------------------------------------------------------------ Firth
def _pen_ll(X, y, b):
    eta = X @ b
    p = _expit(eta)
    W = p * (1 - p)
    I = X.T @ (X * W[:, None])
    sign, logdet = np.linalg.slogdet(I)
    ll = float(np.sum(y * eta - np.logaddexp(0.0, eta)))
    return (ll + 0.5 * logdet if sign > 0 else -np.inf), p, W, I


def firth(X, y, maxit=200, maxstep=5.0, maxhs=30, xtol=1e-8, gtol=1e-6, b0=None):
    """Firth-penalized logistic regression. Returns (beta, info) with info
    holding convergence, iterations, the penalized log-likelihood and the
    Wald standard errors from the inverse of X'WX at the solution."""
    n, p = X.shape
    b = np.zeros(p) if b0 is None else np.array(b0, float)
    pl, pr, W, I = _pen_ll(X, y, b)
    conv, it = False, 0
    for it in range(1, maxit + 1):
        try:
            c = cho_factor(I, lower=True)
        except np.linalg.LinAlgError:
            c = cho_factor(I + 1e-10 * np.eye(p), lower=True)
        A = solve_triangular(c[0], X.T, lower=True)          # p x n: L^{-1} X'
        h = W * np.einsum("ij,ij->j", A, A)                   # hat diagonal
        U = X.T @ (y - pr + h * (0.5 - pr))
        step = cho_solve(c, U)
        big = np.max(np.abs(step))
        if big > maxstep:
            step *= maxstep / big
        for _ in range(maxhs):
            pln, prn, Wn, In = _pen_ll(X, y, b + step)
            if pln >= pl - 1e-10 * max(1.0, abs(pl)):
                break
            step = step / 2
        b = b + step
        pl, pr, W, I = pln, prn, Wn, In
        if np.max(np.abs(step)) < xtol and np.max(np.abs(U)) < gtol * max(1.0, n / 1000):
            conv = True
            break
        if np.max(np.abs(step)) < 1e-12:
            conv = bool(np.max(np.abs(U)) < 1e-3)
            break
    try:
        cov = np.linalg.inv(I)
        se = np.sqrt(np.clip(np.diag(cov), 0, None))
    except np.linalg.LinAlgError:
        se = np.full(p, np.nan)
    return b, {"converged": conv, "iters": it, "pen_loglik": pl, "se": se}


# ------------------------------------------------------------------- separation
def _lp(c, S, bounds, A_extra=None):
    A_ub = -S
    b_ub = np.zeros(len(S))
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    return res


def separation(X, y, names, tol=1e-6, coords=None):
    """Complete or quasi-complete separation by linear programming (Konis 2007).

    With S = diag(2y - 1) X and X of full column rank, the ML estimate fails
    to exist iff some b != 0 has S b >= 0. The LP maximizes 1'S b over
    S b >= 0, |b|_inf <= 1; a positive optimum whose solution is feasible to
    1e-8 relative means separation. Complete separation requires S b >= t
    for some t > 0. For each coefficient j, the LPs max +-b_j over the same
    cone tell whether some separating direction moves it; those coefficients
    are infinite under ML and are returned in `infinite` with the sign of the
    divergence. `coords` restricts that per-coefficient test to some columns.
    """
    y = np.asarray(y, float)
    n, p0 = X.shape
    rank = int(np.linalg.matrix_rank(X))
    collinear = []
    if rank < p0:
        # A null direction (X b = 0) satisfies S b >= 0 trivially, so the cone
        # test runs on a maximal independent column subset with later
        # collinear columns dropped. The dropped columns are not identified.
        keep = independent_cols(X)
        collinear = [names[j] for j in range(p0) if j not in set(keep.tolist())]
        X = X[:, keep]
        names = [names[j] for j in keep]
        if coords is not None:
            pos = {int(j): k for k, j in enumerate(keep)}
            coords = [pos[j] for j in coords if j in pos]
    n, p = X.shape
    S = (2 * y - 1)[:, None] * X
    scale = np.max(np.abs(S), 0)
    scale[scale == 0] = 1.0
    Ss = S / scale                       # column scaling leaves the cone unchanged
    box = [(-1, 1)] * p
    out = {"rank": rank, "p": p0, "n": n, "separation": "none", "infinite": {},
           "rank_deficient": rank < p0, "collinear": collinear}
    res = _lp(-Ss.sum(0), Ss, box)
    if res.status != 0:
        out["lp_status"] = int(res.status)
        return out
    bs = res.x
    m = Ss @ bs
    feas = m.min() >= -1e-8 * max(1.0, np.abs(m).max())
    if not (feas and -res.fun > tol and (m > 1e-7).sum() >= 1):
        return out
    out["separation"] = "quasi-complete"
    out["n_rows_separated"] = int((m > 1e-7).sum())
    # Complete separation: max t s.t. Ss b >= t, |b| <= 1, t <= 1.
    c = np.zeros(p + 1)
    c[-1] = -1.0
    A = np.hstack([-Ss, np.ones((n, 1))])
    r2 = linprog(c, A_ub=A, b_ub=np.zeros(n), bounds=box + [(None, 1)], method="highs")
    if r2.status == 0 and r2.x[-1] > tol:
        out["separation"] = "complete"
    for j in (range(p) if coords is None else coords):
        for sgn in (+1, -1):
            cj = np.zeros(p)
            cj[j] = -sgn
            rj = _lp(cj, Ss, box)
            if rj.status != 0:
                continue
            mj = Ss @ rj.x
            if (-rj.fun > tol and mj.min() >= -1e-8 * max(1.0, np.abs(mj).max())):
                out["infinite"].setdefault(names[j], []).append("+" if sgn > 0 else "-")
    out["infinite"] = {k: "".join(v) for k, v in out["infinite"].items()}
    return out


def cell_saturation(X, y, names):
    """Binary design columns whose 1-cell or 0-cell has a constant outcome,
    the simplest case of quasi-complete separation, keyed `name=level`."""
    out = {}
    for j, nm in enumerate(names):
        col = X[:, j]
        if nm == "const" or not np.all(np.isin(col, (0.0, 1.0))):
            continue
        for lv in (1.0, 0.0):
            sel = col == lv
            if sel.sum() and (y[sel].min() == y[sel].max()):
                out[f"{nm}={int(lv)}"] = {"n": int(sel.sum()), "y": int(y[sel][0])}
    return out


# ------------------------------------------------------------------ multinomial
def mnl(X, Y, ridge=1e-6, iters=100, tol=1e-8):
    """Baseline-category multinomial logit. Y is n x K one-hot with column 0
    the baseline; returns B (p x (K-1)) and info. A small ridge on every
    non-intercept coefficient keeps separated categories finite; the caller
    flags them."""
    n, p = X.shape
    K = Y.shape[1]
    B = np.zeros((p, K - 1))
    pen = np.full(p, ridge)
    pen[0] = 0.0
    P = np.kron(np.eye(K - 1), np.diag(pen))
    conv = False
    for it in range(iters):
        eta = np.clip(X @ B, -30, 30)
        e = np.exp(eta)
        den = 1 + e.sum(1, keepdims=True)
        Pr = e / den                                         # n x K-1
        G = X.T @ (Y[:, 1:] - Pr) - pen[:, None] * B          # p x K-1
        H = np.zeros(((K - 1) * p, (K - 1) * p))
        for a in range(K - 1):
            for c in range(K - 1):
                w = Pr[:, a] * ((a == c) - Pr[:, c])
                H[a * p:(a + 1) * p, c * p:(c + 1) * p] = X.T @ (X * w[:, None])
        H += P
        step = np.linalg.solve(H, G.T.reshape(-1)).reshape(K - 1, p).T
        big = np.max(np.abs(step))
        if big > 5:
            step *= 5 / big
        B += step
        if big < tol:
            conv = True
            break
    return B, {"converged": conv, "iters": it + 1}


# ------------------------------------------- frequency-weighted equivalents --
# A cluster bootstrap duplicates rows; with w_i copies of unique row i every
# sum over trials is a w-weighted sum over unique rows. These are the same
# estimators as above on the duplicated data, computed on the unique rows.
def ml_paper_w(X, y, w, ridge=1e-8, iters=60, tol=1e-8):
    """ml_trace on the data with w_i copies of row i."""
    b = np.zeros(X.shape[1])
    it, conv, step = 0, False, np.zeros_like(b)
    for it in range(1, iters + 1):
        p = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))
        W = np.clip(p * (1 - p), 1e-9, None) * w
        H = X.T @ (X * W[:, None]) + ridge * np.eye(X.shape[1])
        step = np.linalg.solve(H, X.T @ (w * (y - p)))
        b += step
        if np.max(np.abs(step)) < tol:
            conv = True
            break
    p = _expit(X @ b)
    return b, {"iters": it, "converged": conv, "max_last_step": float(np.max(np.abs(step))),
               "max_score": float(np.max(np.abs(X.T @ (w * (y - p))))),
               "max_abs_eta": float(np.max(np.abs(X @ b)))}


def ml_long_w(X, y, w, iters=400, tol=1e-10):
    """ml_long on the data with w_i copies of row i."""
    b =np.zeros(X.shape[1])
    conv = False
    for _ in range(iters):
        p = _expit(np.clip(X @ b, -500, 500))
        W = np.clip(p * (1 - p), 1e-300, None) * w
        H = X.T @ (X * W[:, None]) + 1e-12 * np.eye(X.shape[1])
        try:
            step = np.linalg.solve(H, X.T @ (w * (y - p)))
        except np.linalg.LinAlgError:
            break
        big = np.max(np.abs(step))
        if big > 5:
            step *= 5 / big
        b += step
        if big < tol:
            conv = True
            break
    return b, conv


def _pen_ll_w(X, y, w, b):
    eta = X @ b
    p = _expit(eta)
    W = p * (1 - p)
    I = X.T @ (X * (w * W)[:, None])
    sign, logdet = np.linalg.slogdet(I)
    ll = float(np.sum(w * (y * eta - np.logaddexp(0.0, eta))))
    return (ll + 0.5 * logdet if sign > 0 else -np.inf), p, W, I


def independent_cols(X, tol=1e-9):
    """Indices of a maximal independent column subset, chosen left to right:
    column j is kept when it is not in the span of the kept columns before
    it, so of two collinear columns the later one is dropped."""
    keep, Q = [], np.zeros((X.shape[0], 0))
    for j in range(X.shape[1]):
        v = X[:, j].astype(float)
        nv = np.linalg.norm(v)
        if nv == 0:
            continue
        r = v - Q @ (Q.T @ v)
        r = r - Q @ (Q.T @ r)
        if np.linalg.norm(r) > tol * nv * max(1.0, np.sqrt(X.shape[0])) * 1e-3 and np.linalg.norm(r) > 1e-8 * nv:
            keep.append(j)
            Q = np.column_stack([Q, r / np.linalg.norm(r)])
    return np.array(keep, int)


def firth_w(X, y, w, maxit=200, maxstep=5.0, maxhs=30, xtol=1e-8, gtol=1e-6, b0=None):
    """firth_w_full on the linearly independent columns of X; coefficients
    of the dropped (collinear) columns are nan."""
    p = X.shape[1]
    keep = independent_cols(X)
    b = np.full(p, np.nan)
    se = np.full(p, np.nan)
    try:
        bk, info = firth_w_full(X[:, keep], y, w, maxit, maxstep, maxhs, xtol, gtol,
                                None if b0 is None else np.asarray(b0)[keep])
    except np.linalg.LinAlgError:
        return b, {"converged": False, "iters": 0, "pen_loglik": np.nan, "se": se,
                   "dropped": [int(j) for j in range(p) if j not in keep]}
    b[keep] = bk
    se[keep] = info["se"]
    info["se"] = se
    info["dropped"] = [int(j) for j in range(p) if j not in keep]
    return b, info


def firth_w_full(X, y, w, maxit=200, maxstep=5.0, maxhs=30, xtol=1e-8, gtol=1e-6, b0=None):
    """firth() on the data with w_i copies of row i: I = X' diag(w W) X, the
    per-copy hat value h_i = W_i x_i' I^-1 x_i, score sum w_i x_i (y_i - p_i +
    h_i (1/2 - p_i)), penalized log-likelihood sum w_i l_i + log|I| / 2."""
    n, p = X.shape
    N = float(w.sum())
    b = np.zeros(p) if b0 is None else np.array(b0, float)
    pl, pr, W, I = _pen_ll_w(X, y, w, b)
    conv, it = False, 0
    for it in range(1, maxit + 1):
        try:
            c = cho_factor(I, lower=True)
        except np.linalg.LinAlgError:
            c = cho_factor(I + 1e-10 * np.eye(p), lower=True)
        A = solve_triangular(c[0], X.T, lower=True)
        h = W * np.einsum("ij,ij->j", A, A)
        U = X.T @ (w * (y - pr + h * (0.5 - pr)))
        step = cho_solve(c, U)
        big = np.max(np.abs(step))
        if big > maxstep:
            step *= maxstep / big
        for _ in range(maxhs):
            pln, prn, Wn, In = _pen_ll_w(X, y, w, b + step)
            if pln >= pl - 1e-10 * max(1.0, abs(pl)):
                break
            step = step / 2
        b = b + step
        pl, pr, W, I = pln, prn, Wn, In
        if np.max(np.abs(step)) < xtol and np.max(np.abs(U)) < gtol * max(1.0, N / 1000):
            conv = True
            break
        if np.max(np.abs(step)) < 1e-12:
            conv = bool(np.max(np.abs(U)) < 1e-3)
            break
    try:
        se = np.sqrt(np.clip(np.diag(np.linalg.inv(I)), 0, None))
    except np.linalg.LinAlgError:
        se = np.full(p, np.nan)
    return b, {"converged": conv, "iters": it, "pen_loglik": pl, "se": se}


def mnl_w(X, Y, w, ridge=1e-6, iters=100, tol=1e-8):
    """mnl() with w_i copies of row i."""
    n, p = X.shape
    K = Y.shape[1]
    B = np.zeros((p, K - 1))
    pen = np.full(p, ridge)
    pen[0] = 0.0
    P = np.kron(np.eye(K - 1), np.diag(pen))
    conv = False
    for it in range(iters):
        e = np.exp(np.clip(X @ B, -30, 30))
        Pr = e / (1 + e.sum(1, keepdims=True))
        G = X.T @ (w[:, None] * (Y[:, 1:] - Pr)) - pen[:, None] * B
        H = np.zeros(((K - 1) * p, (K - 1) * p))
        for a in range(K - 1):
            for c in range(K - 1):
                ww = w * Pr[:, a] * ((a == c) - Pr[:, c])
                H[a * p:(a + 1) * p, c * p:(c + 1) * p] = X.T @ (X * ww[:, None])
        H += P
        step = np.linalg.solve(H, G.T.reshape(-1)).reshape(K - 1, p).T
        big = np.max(np.abs(step))
        if big > 5:
            step *= 5 / big
        B += step
        if big < tol:
            conv = True
            break
    return B, {"converged": conv, "iters": it + 1}


def unique_rows(X, y):
    """Unique (x, y) rows, the inverse map and the counts."""
    Z = np.column_stack([X, y])
    U, inv, cnt = np.unique(Z, axis=0, return_inverse=True, return_counts=True)
    return U[:, :-1], U[:, -1], inv.reshape(-1), cnt.astype(float)


def term_infinite(X, y, j, sign, tol=1e-6):
    """Whether coefficient j is infinite under ML in direction `sign` (+1 or
    -1): some b with S b >= 0, |b|_inf <= 1 and sign * b_j > 0, on a maximal
    independent column subset. None when column j is collinear in this data."""
    keep = independent_cols(X)
    if j not in set(keep.tolist()):
        return None
    jj = int(np.flatnonzero(keep == j)[0])
    Xk = X[:, keep]
    S = (2 * np.asarray(y, float) - 1)[:, None] * Xk
    scale = np.max(np.abs(S), 0)
    scale[scale == 0] = 1.0
    Ss = S / scale
    p = Ss.shape[1]
    c = np.zeros(p)
    c[jj] = -float(sign)
    r = linprog(c, A_ub=-Ss, b_ub=np.zeros(len(Ss)), bounds=[(-1, 1)] * p, method="highs")
    if r.status != 0:
        return None
    m = Ss @ r.x
    return bool(-r.fun > tol and m.min() >= -1e-8 * max(1.0, np.abs(m).max()))

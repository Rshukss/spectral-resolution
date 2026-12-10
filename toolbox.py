"""
Functions of the paper, by stage.

Stage 0   parcel time series -> network correlations, Fisher z (Section 2)
Stage 1   reference spectrum and recovery losses A, F, DK (Sections 3.1-3.2, Eqs. 1-2, App. B)
Stage 2   spectral resolution K_axis, K_boundary, K_block, hard and soft (Eq. 3, Section 3.3, App. B-C)
Stage 3A  clinical contrast on the reference spectrum (Section 3.4, Eq. 4)

A loss matrix Q is p x p: Q[a-1, b-1] = q_G(N) for the block of ranks G = [a, b].
"""
import csv
import warnings
from pathlib import Path

import numpy as np

YEO7 = ['Vis', 'SomMot', 'DorsAttn', 'SalVentAttn', 'Limbic', 'Cont', 'Default']
YEO17 = ['VisCent', 'VisPeri', 'SomMotA', 'SomMotB', 'DorsAttnA', 'DorsAttnB', 'SalVentAttnA', 'SalVentAttnB',
         'LimbicA', 'LimbicB', 'ContA', 'ContB', 'ContC', 'DefaultA', 'DefaultB', 'DefaultC', 'TempPar']
SIZES = [30, 40, 50, 60, 80, 100, 125, 150, 200, 250, 300, 400, 500, 600]


# Files

def read_csv(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, header, rows):
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def read_timeseries(path):
    """time x parcels from .npy, .csv, .tsv or .txt."""
    path = str(path)
    if path.endswith('.npy'):
        return np.asarray(np.load(path), float)
    return np.loadtxt(path, delimiter={'.csv': ',', '.tsv': '\t'}.get(Path(path).suffix), ndmin=2)


def read_labels(path, keep_column=None):
    """Network of each parcel column (a `network` column, or Schaefer names) and the kept parcels."""
    rows = read_csv(path)
    if 'network' in rows[0]:
        labels = [r['network'] for r in rows]
    else:
        col = 'name' if 'name' in rows[0] else 'ROI Name'
        labels = [r[col].split('_')[2] for r in rows]
    keep = None
    if keep_column:
        keep = np.array([r[keep_column].strip().lower() in ('true', '1', 'yes') for r in rows])
    return labels, keep


def read_features(path, participants=None, group=None, column='group'):
    """(ids, X, feature names) from features.csv; with `group`, only those rows of participants.csv."""
    rows = read_csv(path)
    names = [h for h in rows[0] if h != 'participant']
    if group is not None:
        chosen = {r['participant'] for r in read_csv(participants) if r.get(column) == group}
        rows = [r for r in rows if r['participant'] in chosen]
    if not rows:
        raise ValueError('no participant selected from %s' % path)
    return [r['participant'] for r in rows], np.array([[float(r[n]) for n in names] for r in rows]), names


def read_losses(folder):
    """{N: {'A', 'F', 'DK': loss matrix}} from stage1_losses.csv."""
    rows = read_csv(Path(folder) / 'stage1_losses.csv')
    p = max(int(r['b']) for r in rows)
    out = {}
    for r in rows:
        q = out.setdefault(int(r['N']), {m: np.full((p, p), np.nan) for m in ('A', 'F', 'DK')})
        for m in q:
            q[m][int(r['a']) - 1, int(r['b']) - 1] = float(r['q_' + m])
    return out


def reference_sizes(M, given=None):
    """N values: those given (comma-separated), or the paper's grid below M and M itself."""
    return [int(n) for n in given.split(',')] if given else sorted({n for n in SIZES if n < M} | {M})


# Stage 0

def first_minutes(x, tr, minutes=6.0, min_minutes=5.5):
    """The first `minutes` of a run (time x parcels); None if the run is shorter than `min_minutes`."""
    if len(x) * tr < min_minutes * 60:
        return None
    n = len(x) if minutes * 60 >= (len(x) - 1) * tr else int(round(minutes * 60 / tr))
    return x[:n]


def has_signal(x):
    return np.isfinite(x).any(0)


def common_parcels(runs, limit=0.5):
    """Parcels without signal in at most a share `limit` of the runs."""
    return np.array([~has_signal(x) for x in runs]).mean(0) <= limit


def network_groups(labels, networks=YEO7, keep=None):
    """Column indices of the kept parcels of each network."""
    groups = [[j for j, n in enumerate(labels) if n == net and (keep is None or keep[j])] for net in networks]
    empty = [net for net, g in zip(networks, groups) if not g]
    if empty:
        raise ValueError('no parcel in %s' % ', '.join(empty))
    return groups


def network_signals(x, groups):
    """Mean of the z-scored parcels of each network (time x networks); NaN for a network without signal."""
    out = np.full((len(x), len(groups)), np.nan)
    with np.errstate(invalid='ignore', divide='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        for k, g in enumerate(groups):
            p = x[:, g]
            sd = np.nanstd(p, 0)
            ok = np.isfinite(sd) & (sd > 0)
            if ok.any():
                out[:, k] = np.nanmean((p[:, ok] - np.nanmean(p[:, ok], 0)) / sd[ok], 1)
    return out


def correlate(x):
    """Pearson correlations over the complete volumes; NaN for missing or flat columns."""
    usable = np.isfinite(x).any(0)
    rows = np.isfinite(x[:, usable]).all(1)
    cols = np.flatnonzero(usable)
    cols = cols[x[rows][:, cols].std(0) > 0]
    c = np.full((x.shape[1], x.shape[1]), np.nan)
    c[np.ix_(cols, cols)] = np.corrcoef(x[rows][:, cols], rowvar=False)
    return c


def fisher_z_upper(c):
    """Fisher z above the diagonal, row by row: (1,2), (1,3), ..., (n-1,n)."""
    i, j = np.triu_indices(len(c), k=1)
    return np.arctanh(np.clip(c[i, j], -0.999999, 0.999999))


def features(x, groups):
    """The p = n(n-1)/2 features of one run."""
    return fisher_z_upper(correlate(network_signals(x, groups)))


def feature_names(networks=YEO7):
    i, j = np.triu_indices(len(networks), k=1)
    return ['%s-%s' % (networks[a], networks[b]) for a, b in zip(i, j)]


# Stage 1

def sign_convention(U):
    """Each eigenvector with its largest-magnitude entry positive."""
    U = np.array(U, float)
    s = np.sign(U[np.argmax(np.abs(U), 0), np.arange(U.shape[1])])
    s[s == 0] = 1.0
    return U * s


def reference(X):
    """Sigma = U Lambda U^T of the controls (M x p), and m_kl = mean of y_k^2 y_l^2 over the scores."""
    X = np.asarray(X, float)
    M = len(X)
    mu = X.mean(0)
    R = X - mu
    lam, U = np.linalg.eigh(R.T @ R / M)
    order = np.argsort(lam)[::-1]
    lam, U = lam[order], sign_convention(U[:, order])
    Y2 = (R @ U) ** 2
    return dict(lam=lam, U=U, m=Y2.T @ Y2 / M, mu=mu, M=M)


def blocks(p):
    return [(a, b) for a in range(1, p + 1) for b in range(a, p + 1)]


def coefficients(ref):
    """D_G = sum lam_k lam_l / (lam_k - lam_l)^2 and F_G = sum m_kl / (lam_k - lam_l)^2, k in G, l not in G."""
    lam, m = ref['lam'], ref['m']
    p = len(lam)
    D, F = np.full((p, p), np.nan), np.full((p, p), np.nan)
    with np.errstate(divide='ignore'):
        for a, b in blocks(p):
            G = np.arange(a - 1, b)
            out = np.setdiff1d(np.arange(p), G)
            gap2 = (lam[G][:, None] - lam[out][None, :]) ** 2
            D[a - 1, b - 1] = np.sum(np.outer(lam[G], lam[out]) / gap2)
            F[a - 1, b - 1] = np.sum(m[np.ix_(G, out)] / gap2)
    return D, F


def frobenius_error(ref, N):
    """E||S_N - Sigma||_F^2 for N controls drawn with replacement."""
    lam, m = ref['lam'], ref['m']
    off = m / N + np.outer(lam, lam) / (N * (N - 1))
    np.fill_diagonal(off, 0.0)
    return float(off.sum() + np.sum((np.diag(m) - lam ** 2 * (N - 3) / (N - 1)) / N))


def gaps(lam):
    """delta_G: the smallest eigenvalue gap between [a, b] and ranks a-1, b+1."""
    p = len(lam)
    d = np.full((p, p), np.nan)
    step = lam[:-1] - lam[1:]
    for a, b in blocks(p):
        g = ([step[a - 2]] if a > 1 else []) + ([step[b - 1]] if b < p else [])
        d[a - 1, b - 1] = min(g) if g else np.nan
    return d


def f_loss(D, F, N):
    """q^F(N) = F/N + D/(N(N-1))."""
    Q = F / N + D / (N * (N - 1))
    Q[0, -1] = 0.0
    return Q


def losses(ref, N, coef=None):
    """Predicted losses at N: A = D/(N-1), F, and the bound DK = 4 E||S_N - Sigma||^2 / delta^2."""
    D, F = coefficients(ref) if coef is None else coef
    with np.errstate(divide='ignore'):
        DK = 4 * frobenius_error(ref, N) / gaps(ref['lam']) ** 2
    q = dict(A=D / (N - 1), F=f_loss(D, F, N), DK=DK)
    q['A'][0, -1] = q['DK'][0, -1] = 0.0
    return q


def empirical_loss(X, N, B=1000, seed=2026):
    """Mean and standard error of q_G = |G| - tr(P_hat_G P_G) over B draws of N controls (Eq. 1)."""
    rng = np.random.default_rng([seed, N])
    X = np.asarray(X, float)
    U = reference(X)['U']
    p = X.shape[1]
    a, b = np.triu_indices(p)
    q = np.empty((B, len(a)))
    C = np.zeros((p + 1, p + 1))
    for r in range(B):
        w, V = np.linalg.eigh(np.cov(X[rng.integers(0, len(X), N)], rowvar=False, ddof=1))
        V = V[:, np.argsort(w)[::-1]]
        C[1:, 1:] = ((U.T @ V) ** 2).cumsum(0).cumsum(1)
        q[r] = (b - a + 1) - (C[b + 1, b + 1] - C[a, b + 1] - C[b + 1, a] + C[a, a])
    mc, se = np.full((p, p), np.nan), np.full((p, p), np.nan)
    mc[a, b], se[a, b] = q.mean(0), q.std(0, ddof=1) / np.sqrt(B)
    return mc, se


# Stage 2

def axis_count(Q, t=0.25):
    return int(np.sum(np.diag(Q) <= t))


def boundary_count(Q, t=0.125):
    """1 + boundaries j | j+1 with q_[1,j] <= t (the paper uses t = tau/2)."""
    return 1 + int(np.sum(Q[0, :-1] <= t))


def resolution(Q, t=0.25):
    """(K_block, partition): the most blocks covering ranks 1..p with every q_G <= t (Eq. 3).
    Ties go to the last block with the smaller loss."""
    p = len(Q)
    L = np.full(p + 1, -1)
    L[0] = 0
    start = np.zeros(p + 1, int)
    for b in range(1, p + 1):
        q = Q[:b, b - 1]
        with np.errstate(invalid='ignore'):
            ok = (L[:b] >= 0) & np.isfinite(q) & (q <= t)
        if ok.any():
            cand = np.where(ok, L[:b] + 1, -1)
            tie = np.flatnonzero(cand == cand.max())
            a0 = tie[np.argmin(q[tie])]
            L[b], start[b] = cand[a0], a0 + 1
    if L[p] < 0:
        return 0, []
    part, b = [], p
    while b > 0:
        part.append((int(start[b]), b))
        b = int(start[b]) - 1
    return int(L[p]), part[::-1]


def soft_count(Q, t=0.25, kind='block'):
    """(1/t) times the integral of the hard count over tolerances in [t/2, 3t/2], computed exactly."""
    count = {'block': lambda s: resolution(Q, s)[0],
             'axis': lambda s: axis_count(Q, s),
             'boundary': lambda s: boundary_count(Q, s / 2)}[kind]
    vals = {'block': Q[np.triu_indices(len(Q))], 'axis': np.diag(Q), 'boundary': 2 * Q[0, :-1]}[kind]
    lo, hi = t / 2, 3 * t / 2
    vals = vals[np.isfinite(vals)]
    cuts = np.unique(np.concatenate([[lo, hi], vals[(vals > lo) & (vals < hi)]]))
    return float(sum((v - u) * count((u + v) / 2) for u, v in zip(cuts[:-1], cuts[1:])) / t)


def counts(Q, t=0.25):
    K, part = resolution(Q, t)
    return dict(K_axis=axis_count(Q, t), K_boundary=boundary_count(Q, t / 2), K_block=K,
                soft_axis=soft_count(Q, t, 'axis'), soft_boundary=soft_count(Q, t, 'boundary'),
                soft_block=soft_count(Q, t, 'block'), partition=part)


def partition_text(part):
    return ' '.join('%d' % a if a == b else '%d-%d' % (a, b) for a, b in part)


def input_bootstrap(X, sizes, B=1000, t=0.25, seed=2026):
    """F count over B resamples of the controls (App. C); how often the full-reference partition is
    selected again, and how often all its blocks still pass."""
    rng = np.random.default_rng(seed)
    X = np.asarray(X, float)
    D, F = coefficients(reference(X))
    part = {N: resolution(f_loss(D, F, N), t)[1] for N in sizes}
    K = {N: np.empty(B, int) for N in sizes}
    same, keep = dict.fromkeys(sizes, 0), dict.fromkeys(sizes, 0)
    for r in range(B):
        Db, Fb = coefficients(reference(X[rng.integers(0, len(X), len(X))]))
        for N in sizes:
            Q = f_loss(Db, Fb, N)
            K[N][r], pb = resolution(Q, t)
            same[N] += pb == part[N]
            keep[N] += all(np.isfinite(Q[a - 1, b - 1]) and Q[a - 1, b - 1] <= t for a, b in part[N])
    return {N: dict(partition=part[N], K=K[N], reselected=same[N] / B, all_pass=keep[N] / B) for N in sizes}


# Stage 3A

def covariate_matrix(rows, names):
    """Covariates as numbers; a column with two values is coded 0/1 in sorted order."""
    Z = []
    for n in names:
        v = [r[n].strip() for r in rows]
        try:
            Z.append([float(x) for x in v])
        except ValueError:
            levels = sorted(set(v))
            if len(levels) != 2:
                raise ValueError('covariate %s is neither numeric nor two-valued' % n)
            Z.append([float(x == levels[1]) for x in v])
    return np.array(Z).T


def adjusted_contrast(Xp, Xc, Zp, Zc):
    """d = xbar_p - xbar_c - Gamma (zbar_p - zbar_c), Gamma fitted in the controls with an intercept."""
    coef = np.linalg.lstsq(np.column_stack([np.ones(len(Zc)), Zc]), Xc, rcond=None)[0]
    return Xp.mean(0) - Xc.mean(0) - coef[1:].T @ (Zp.mean(0) - Zc.mean(0))


def contrast_covariance(Xp, Xc, Zp, Zc, B=1000, seed=2026):
    """V_d over B bootstrap samples within each group, Gamma refitted each time."""
    rng = np.random.default_rng(seed)
    D = np.empty((B, Xp.shape[1]))
    for b in range(B):
        ip, ic = rng.integers(0, len(Xp), len(Xp)), rng.integers(0, len(Xc), len(Xc))
        D[b] = adjusted_contrast(Xp[ip], Xc[ic], Zp[ip], Zc[ic])
    return np.cov(D, rowvar=False, ddof=1)


def energy(lam, U, d, Vd):
    """alpha_k = u_k^T d, e_k = alpha_k^2 / lam_k, f_k = e_k / sum e, nu_k = u_k^T V_d u_k / lam_k."""
    alpha = U.T @ d
    e = alpha ** 2 / lam
    return dict(alpha=alpha, e=e, f=e / e.sum(), nu=np.einsum('ik,ij,jk->k', U, Vd, U) / lam)

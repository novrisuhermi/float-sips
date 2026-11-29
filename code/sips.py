"""SIPS -- SARIMA-Implied pi-weight Screening of functional lags.

Pipeline (per series):
  1. aggregate the daily curves to a scalar daily series  y_d = <w, X_d>  (w = 1/m: daily mean),
  2. fit a regression-SARIMA(p,d,q)(P,D,Q)_7 model (calendar dummies as regressors) with a
     Hyndman-Khandakar style stepwise search on AICc,
  3. expand the fitted model into its AR(infinity) form  y_d = sum_j pi_j y_{d-j} + e_d,
  4. test H0: pi_j = 0 with delta-method standard errors and BH-FDR control,
  5. keep the significant lags that carry a non-negligible share of the pi-mass.
The selected lags index the *daily curves* fed to the functional network.
"""
import warnings, itertools, time
import numpy as np
from numpy.polynomial import polynomial as P
from scipy import stats
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import kpss, pacf
from statsmodels.tsa.seasonal import STL

warnings.filterwarnings('ignore')


# ---------------------------------------------------------------- pi weights
def pi_from_poly(ar, ma, sar, sma, d, D, s, J):
    """ar=[phi1..], ma=[theta1..], sar=[Phi1..], sma=[Theta1..] (statsmodels sign conventions:
    phi(B)=1-sum phi_i B^i, theta(B)=1+sum theta_i B^i). Returns pi_1..pi_J."""
    a = np.r_[1.0, -np.asarray(ar, float)]
    sa = np.zeros(s * len(sar) + 1); sa[0] = 1.0
    for i, v in enumerate(sar):
        sa[s * (i + 1)] = -v
    b = np.r_[1.0, np.asarray(ma, float)]
    sb = np.zeros(s * len(sma) + 1); sb[0] = 1.0
    for i, v in enumerate(sma):
        sb[s * (i + 1)] = v
    A = P.polymul(a, sa)
    A = P.polymul(A, P.polypow([1.0, -1.0], d)) if d else A
    if D:
        ds = np.zeros(s + 1); ds[0] = 1; ds[s] = -1
        A = P.polymul(A, P.polypow(ds, D))
    Bm = P.polymul(b, sb)
    A = np.r_[A, np.zeros(max(0, J + 1 - len(A)))]
    Bm = np.r_[Bm, np.zeros(max(0, J + 1 - len(Bm)))]
    c = np.zeros(J + 1); c[0] = 1.0
    for j in range(1, J + 1):
        c[j] = A[j] - np.dot(Bm[1:j + 1], c[j - 1::-1][:j])
    return -c[1:]


def _split_params(res, order, sorder):
    names = res.model.param_names
    p = res.params
    get = lambda pref: np.array([p[i] for i, n in enumerate(names) if n.startswith(pref)])
    idx = lambda pref: [i for i, n in enumerate(names) if n.startswith(pref)]
    groups = dict(ar=idx('ar.L'), ma=idx('ma.L'), sar=idx('ar.S.L'), sma=idx('ma.S.L'))
    return groups, p


def pi_with_se(res, order, sorder, s, J, h=1e-5):
    groups, p = _split_params(res, order, sorder)
    keys = ['ar', 'ma', 'sar', 'sma']
    ids = sum([groups[k] for k in keys], [])
    theta = np.asarray(p)[ids]

    def f(th):
        parts, k0 = {}, 0
        for k in keys:
            n = len(groups[k]); parts[k] = th[k0:k0 + n]; k0 += n
        return pi_from_poly(parts['ar'], parts['ma'], parts['sar'], parts['sma'], order[1], sorder[1], s, J)

    pi = f(theta)
    if len(ids) == 0:
        return pi, np.zeros(J)
    Jac = np.zeros((J, len(ids)))
    for i in range(len(ids)):
        e = np.zeros(len(ids)); e[i] = h
        Jac[:, i] = (f(theta + e) - f(theta - e)) / (2 * h)
    try:
        V = np.asarray(res.cov_params())[np.ix_(ids, ids)]
        se = np.sqrt(np.maximum(np.einsum('ij,jk,ik->i', Jac, V, Jac), 0))
    except Exception:
        se = np.full(J, np.nan)
    return pi, se


# ---------------------------------------------------------------- auto SARIMA
def _fit(y, X, order, sorder, s, trend):
    try:
        m = SARIMAX(y, exog=X, order=order, seasonal_order=sorder + (s,), trend=trend,
                    enforce_stationarity=True, enforce_invertibility=True)
        r = m.fit(disp=False, method='lbfgs', maxiter=80)
        k = len(r.params); n = r.nobs
        aicc = r.aic + 2 * k * (k + 1) / max(n - k - 1, 1)
        return r, aicc
    except Exception:
        return None, np.inf


def choose_diff(y, s=7, X=None):
    """Seasonal differencing by STL seasonal strength (>0.64, as in forecast::auto.arima) and non-seasonal
    differencing by KPSS (5%), both computed on the calendar-adjusted series (OLS residual on X)."""
    if X is not None:
        Xc = np.c_[np.ones(len(y)), X]
        y = y - Xc @ np.linalg.lstsq(Xc, y, rcond=None)[0]
    stl = STL(y, period=s, robust=True).fit()
    Fs = max(0.0, 1 - np.var(stl.resid) / np.var(stl.resid + stl.seasonal))
    D = int(Fs > 0.64)
    z = y[s:] - y[:-s] if D else y
    try:
        pv = kpss(z, regression='c', nlags='auto')[1]
    except Exception:
        pv = 1.0
    return int(pv < 0.05), D, Fs


def auto_sarima(y, X=None, s=7, maxp=3, maxq=2, maxP=1, maxQ=1, verbose=False):
    d, D, Fs = choose_diff(y, s, X)
    trend = 'c' if d + D == 0 else None
    cache = {}

    def get(o, so):
        if (o, so) not in cache:
            cache[(o, so)] = _fit(y, X, (o[0], d, o[1]), (so[0], D, so[1]), s, trend)
        return cache[(o, so)][1]

    starts = [((2, 2), (1, 1)), ((0, 0), (0, 0)), ((1, 0), (1, 0)), ((0, 1), (0, 1))]
    best = min(starts, key=lambda z: get(*z))
    improved = True
    while improved:
        improved = False
        (p, q), (Pp, Q) = best
        cand = []
        for dp, dq in [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1)]:
            cand.append(((p + dp, q + dq), (Pp, Q)))
        for dP, dQ in [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1)]:
            cand.append(((p, q), (Pp + dP, Q + dQ)))
        cand = [c for c in cand if 0 <= c[0][0] <= maxp and 0 <= c[0][1] <= maxq
                and 0 <= c[1][0] <= maxP and 0 <= c[1][1] <= maxQ]
        for c in cand:
            if get(*c) < get(*best) - 1e-6:
                best = c; improved = True
    o, so = best
    res = cache[(o, so)][0]
    fits = [((k[0][0], d, k[0][1]), (k[1][0], D, k[1][1]), v[0], v[1]) for k, v in cache.items() if np.isfinite(v[1])]
    return res, (o[0], d, o[1]), (so[0], D, so[1]), dict(Fs=Fs, n_models=len(cache), aicc=cache[(o, so)][1], fits=fits)


# ---------------------------------------------------------------- screening
def bh(p, q=0.05):
    p = np.asarray(p); n = len(p); o = np.argsort(p)
    thr = q * (np.arange(1, n + 1)) / n
    ok = p[o] <= thr
    k = np.max(np.where(ok)[0]) + 1 if ok.any() else 0
    sel = np.zeros(n, bool); sel[o[:k]] = True
    return sel


def screen(y, X=None, s=7, J=14, q=0.05, mass=0.95, kmax=8, verbose=False):
    """Returns dict(lags, weights, pi, se, order, sorder, ...) for scalar daily series y."""
    t0 = time.time()
    res, order, sorder, info = auto_sarima(y, X, s=s)
    # Akaike-weighted model averaging of the implied lag profile over all visited models
    # (Buckland et al., 1997): robust to near-equivalent SARIMA specifications.
    fits = info['fits']; a = np.array([f[3] for f in fits]); w = np.exp(-0.5 * (a - a.min())); w /= w.sum()
    keep_m = w > 1e-3
    PI, SE = [], []
    for f, wm in zip(fits, w):
        if wm > 1e-3:
            p_, s_ = pi_with_se(f[2], f[0], f[1], s, J); PI.append(p_); SE.append(np.nan_to_num(s_, nan=1e3))
    w = w[keep_m] / w[keep_m].sum(); PI = np.array(PI); SE = np.array(SE)
    pi = w @ PI
    se = w @ np.sqrt(SE ** 2 + (PI - pi) ** 2)
    with np.errstate(divide='ignore', invalid='ignore'):
        z = np.where(se > 0, np.abs(pi) / se, np.where(np.abs(pi) > 1e-8, np.inf, 0.0))
    pv = 2 * stats.norm.sf(z)
    sig = bh(pv, q)
    cand = np.where(sig)[0]
    if len(cand) == 0:
        cand = np.array([int(np.argmax(np.abs(pi)))])
    o = cand[np.argsort(-np.abs(pi[cand]))]
    cm = np.cumsum(np.abs(pi[o])) / np.abs(pi[o]).sum()
    k = int(np.searchsorted(cm, mass) + 1)
    keep = np.sort(o[:min(k, kmax)])
    lags = keep + 1
    w = np.abs(pi[keep]) / np.abs(pi[keep]).sum()
    return dict(lags=lags.tolist(), weights=w.tolist(), pi=pi.tolist(), se=se.tolist(), pval=pv.tolist(),
                order=order, sorder=sorder, Fs=info['Fs'], n_models=info['n_models'], n_avg=int(len(w)),
                time=time.time() - t0)


def pacf_screen(y, X=None, J=14, alpha=0.05):
    """Classical baseline: significant sample PACF lags of the calendar-adjusted daily series."""
    if X is not None:
        Xc = np.c_[np.ones(len(y)), X]
        y = y - Xc @ np.linalg.lstsq(Xc, y, rcond=None)[0]
    pa = pacf(y, nlags=J, method='ywm')[1:]
    thr = stats.norm.ppf(1 - alpha / 2) / np.sqrt(len(y))
    lags = (np.where(np.abs(pa) > thr)[0] + 1).tolist()
    return dict(lags=lags or [1], pacf=pa.tolist())


def fpc_scores(curves, K=3):
    """Leading functional principal component score series of daily curves (n_days, m)."""
    Xc = curves - curves.mean(0)
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    return Xc @ Vt[:K].T, Vt[:K], S[:K] ** 2 / (S ** 2).sum()


def screen_multi(curves, X=None, K=3, **kw):
    """SIPS-K: screen the daily mean and the first K-1 FPC score series; union of lag sets."""
    out = [screen(curves.mean(1), X, **kw)]
    sc, _, ve = fpc_scores(curves - curves.mean(1, keepdims=True), K - 1)
    for k in range(K - 1):
        out.append(screen(sc[:, k], X, **kw))
    lags = sorted(set(sum([o['lags'] for o in out], [])))
    pim = np.zeros(kw.get('J', 14))
    for o in out:
        pim = np.maximum(pim, np.abs(np.array(o['pi'])))
    w = pim[np.array(lags) - 1]; w = w / w.sum()
    return dict(lags=lags, weights=w.tolist(), parts=out, ve=ve.tolist())

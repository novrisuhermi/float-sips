"""Monte Carlo study.

Daily curves X_d(t) = mu(t) + w_dow(t) + sum_k c_{d,k} phi_k(t) on m = 48 points, phi_0 = 1 and
phi_{2j-1}, phi_{2j} = sqrt(2) sin/cos(2 pi j t), j = 1..4 (orthonormal).  c_d follows a functional AR
in the score space.  Level row of every operator = (a_l, 0, ..., 0)  <=>  Psi_l^* 1 = a_l 1.

S1  linear, level-closed, L = {1, 7, 8}:          (I - A1 B)(I - A7 B^7) c_d = e_d
S2  nonlinear, L = {1, 7}: smooth-transition reliance on lag 1 vs lag 7 driven by the lag-1 level,
    plus special days (5%) that shift and reshape the curve (known in the calendar)
S3  S1 + a lag-14 operator acting on the shape only (level-invisible lag), L = {1, 7, 8, 14}
"""
import sys, json, time, argparse, os
import numpy as np, torch
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import sips
from float_model import FLOAT, n_params, bspline_basis

m, NB = 48, 9
t = (np.arange(m) + 0.5) / m
PHI = np.stack([np.ones(m)] + sum([[np.sqrt(2) * np.sin(2 * np.pi * j * t), np.sqrt(2) * np.cos(2 * np.pi * j * t)]
                                   for j in range(1, 5)], []), 1)  # (m, 9)
TRUE = dict(S1=[1, 7, 8], S2=[1, 7], S3=[1, 7, 8, 14])


def _ops(rng):
    Q, _ = np.linalg.qr(rng.normal(size=(NB - 1, NB - 1)))
    A1 = np.zeros((NB, NB)); A1[0, 0] = 0.55; A1[1:, 1:] = 0.5 * Q; A1[1:, 0] = 0.25 * rng.normal(size=NB - 1) / np.sqrt(NB)
    A7 = np.zeros((NB, NB)); A7[0, 0] = 0.40; A7[1:, 1:] = 0.35 * np.eye(NB - 1)
    return A1, A7


def simulate(scen, N=1000, burn=300, seed=0):
    rng = np.random.default_rng(seed)
    A1, A7 = _ops(rng)
    A8 = -A1 @ A7
    A14 = np.zeros((NB, NB)); A14[1:, 1:] = 0.30 * np.eye(NB - 1)
    ops = {1: A1, 7: A7, 8: A8, 14: A14} if scen == 'S3' else {1: A1, 7: A7, 8: A8}
    while scen == 'S3' and radius(ops) > 0.97:
        A14 *= 0.9; ops[14] = A14
    sig = np.r_[0.6, 0.45 / np.arange(1, NB) ** 0.5]
    T = N + burn
    dow = (np.arange(T) + 3) % 7
    hol = (rng.random(T) < 0.05).astype(int) if scen == 'S2' else np.zeros(T, int)
    delta = np.zeros(NB); delta[0] = -2.0; delta[2] = -0.8; delta[3] = 0.5    # special-day effect
    c = np.zeros((T, NB)); mean = np.zeros((T, NB))
    for d in range(14, T):
        if scen == 'S2':
            r1, r7 = c[d - 1] - hol[d - 1] * delta, c[d - 7] - hol[d - 7] * delta   # regular-regime states
            g = 1 / (1 + np.exp(-3.0 * r1[0]))
            mu_d = g * (A1 @ r1) * 1.3 + (1 - g) * (A7 @ r7) * 1.6 + hol[d] * delta
        else:
            mu_d = A1 @ c[d - 1] + A7 @ c[d - 7] + A8 @ c[d - 8]
            if scen == 'S3':
                mu_d = mu_d + A14 @ c[d - 14]
        mean[d] = mu_d
        c[d] = mu_d + sig * rng.normal(size=NB)
    base = 10 + 1.2 * np.sin(2 * np.pi * (t - 0.3)) + 0.9 * np.exp(-(t - 0.78) ** 2 / (2 * 0.06 ** 2))
    wk = np.where(dow[:, None] >= 5, -0.9 * (1 + 0.4 * np.sin(np.pi * t))[None], 0.0)
    X = base[None] + wk + c @ PHI.T
    Xb = base[None] + wk + mean @ PHI.T          # Bayes (conditional-mean) predictor
    sl = slice(burn, T)
    cal = dict(dow=dow[sl], hol=hol[sl], spec=np.zeros(N, int), ram=np.zeros(N, int), doy=((np.arange(N) % 365) / 365.25))
    return X[sl].astype(np.float32), Xb[sl].astype(np.float32), cal


SPLIT = (700, 100, 200)


def radius(ops):
    p = max(ops); C = np.zeros((NB * p, NB * p))
    for l, A in ops.items():
        C[:NB, (l - 1) * NB:l * NB] = A
    C[NB:, :-NB] = np.eye(NB * (p - 1))
    return float(np.max(np.abs(np.linalg.eigvals(C))))


def screening(scen, rep, J=21, multi=False):
    X, _, cal = simulate(scen, seed=1000 + rep)
    tr = SPLIT[0]
    Xc = np.c_[cal['hol'][:tr], np.eye(7)[cal['dow'][:tr]][:, 1:]].astype(float) if scen == 'S2' else np.eye(7)[cal['dow'][:tr]][:, 1:].astype(float)
    out = {}
    t0 = time.time(); r = sips.screen(X[:tr].mean(1), Xc, J=J); out['SIPS'] = r['lags']; out['t_SIPS'] = time.time() - t0
    out['order'] = [r['order'], r['sorder']]
    out['PACF'] = sips.pacf_screen(X[:tr].mean(1), Xc, J=J)['lags']
    if multi:
        t0 = time.time(); rm = sips.screen_multi(X[:tr], Xc, K=3, J=J); out['SIPS-K'] = rm['lags']; out['t_SIPS-K'] = time.time() - t0
    return out


def lag_metrics(sel, true, J):
    sel, true = set(sel), set(true)
    tp = len(sel & true); fp = len(sel - true)
    return dict(tpr=tp / len(true), fpr=fp / (J - len(true)), exact=float(sel == true), size=len(sel))


# ---------------------------------------------------------------- forecasting
def fit_float(X, cal, lags, prior_w, steps=1000, seed=0, c=24, use_cal=True):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    tr, va, te = SPLIT
    mu, sd = X[:tr].mean(), X[:tr].std()
    Z = torch.tensor((X - mu) / sd)
    calT = {k: torch.tensor(v, dtype=torch.float32 if k == 'doy' else torch.long) for k, v in cal.items()}
    L = torch.tensor(lags); pr = torch.tensor(np.log(np.asarray(prior_w) / np.sum(prior_w)), dtype=torch.float32)
    model = FLOAT(m, c=c, heads=4, use_cal=use_cal)
    opt = torch.optim.Adam(model.parameters(), 1e-3)

    def fwd(dd):
        dd = torch.as_tensor(dd); di = dd[:, None] - L[None]
        return model(Z[di], L[None].expand(len(dd), -1), pr[None].expand(len(dd), -1),
                     {k: v[di] for k, v in calT.items()}, {k: v[dd] for k, v in calT.items()}), Z[dd]
    trd = np.arange(14, tr); vad = np.arange(tr, tr + va); ted = np.arange(tr + va, tr + va + te)
    t0 = time.time()
    xl, _, _ = None, None, None
    with torch.no_grad():
        tr_idx = torch.as_tensor(trd); di = tr_idx[:, None] - L[None]
        model.far_init(Z[di], Z[tr_idx], lags, Z[torch.as_tensor(vad)[:, None] - L[None]], Z[torch.as_tensor(vad)])
        model.eval(); p, y = fwd(vad); best = float(((p - y) ** 2).mean())
    state, bad = {k: v.clone() for k, v in model.state_dict().items()}, 0
    for s in range(1, steps + 1):
        model.train(); p, y = fwd(rng.choice(trd, 64)); loss = ((p - y) ** 2).mean()
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if s % 100 == 0:
            model.eval()
            with torch.no_grad():
                p, y = fwd(vad); vl = float(((p - y) ** 2).mean())
            if vl < best - 1e-5:
                best, bad, state = vl, 0, {k: v.clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
            if bad >= 5: break
    model.load_state_dict(state); model.eval()
    with torch.no_grad():
        p, _ = fwd(ted)
    return p.numpy() * sd + mu, time.time() - t0, n_params(model)


def fit_far(X, lags, lam_grid=(1e-3, 1e-2, 1e-1, 1, 10)):
    tr, va, te = SPLIT
    B = bspline_basis(m, 12)
    F = lambda dd: np.concatenate([X[dd - l] @ B / m for l in lags] + [np.ones((len(dd), 1))], 1)
    trd = np.arange(14, tr); vad = np.arange(tr, tr + va); ted = np.arange(tr + va, tr + va + te)
    G = F(trd).T @ F(trd); R = F(trd).T @ X[trd]
    best = min(((((F(vad) @ np.linalg.solve(G + l * np.eye(len(G)), R) - X[vad]) ** 2).mean(), l) for l in lam_grid))
    W = np.linalg.solve(G + best[1] * np.eye(len(G)), R)
    return F(ted) @ W


def forecasting(scen, rep, steps=1000):
    X, Xb, cal = simulate(scen, seed=1000 + rep)
    tr, va, te = SPLIT
    ted = np.arange(tr + va, tr + va + te)
    Xc = np.c_[cal['hol'][:tr], np.eye(7)[cal['dow'][:tr]][:, 1:]].astype(float) if scen == 'S2' else np.eye(7)[cal['dow'][:tr]][:, 1:].astype(float)
    r = sips.screen(X[:tr].mean(1), Xc, J=14)
    sets = {'SIPS': (r['lags'], r['weights']),
            'Full-14': (list(range(1, 15)), np.maximum(np.abs(r['pi']), 1e-3))}
    if scen == 'S3':
        rm = sips.screen_multi(X[:tr], Xc, K=3, J=14); sets['SIPS-K'] = (rm['lags'], rm['weights'])
    bayes = np.sqrt(((Xb[ted] - X[ted]) ** 2).mean())
    out = dict(bayes_rmse=float(bayes), lags={k: list(map(int, v[0])) for k, v in sets.items()})
    for k, (lg, w) in sets.items():
        p, tt, npar = fit_float(X, cal, lg, w, steps=steps, seed=rep)
        out[f'FLOAT[{k}]'] = dict(rmse=float(np.sqrt(((p - X[ted]) ** 2).mean())), time=tt, params=npar)
    sets['Oracle'] = (TRUE[scen], None)
    for k in ['SIPS', 'Full-14', 'Oracle']:
        p = fit_far(X, sets[k][0])
        out[f'FAR[{k}]'] = dict(rmse=float(np.sqrt(((p - X[ted]) ** 2).mean())))
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', default='screen'); ap.add_argument('--scen', default='S1')
    ap.add_argument('--reps', default='0-49'); ap.add_argument('--multi', action='store_true')
    a = ap.parse_args()
    r0, r1 = map(int, a.reps.split('-'))
    fn = f'{RES}/sim_{a.mode}_{a.scen}.jsonl'
    for rep in range(r0, r1 + 1):
        res = screening(a.scen, rep, multi=a.multi) if a.mode == 'screen' else forecasting(a.scen, rep)
        res['rep'] = rep
        with open(fn, 'a') as f:
            f.write(json.dumps(res, default=lambda o: o.item() if isinstance(o, np.generic) else str(o)) + '\n')
        print(a.mode, a.scen, rep, {k: v for k, v in res.items() if k in ('SIPS', 'SIPS-K', 'PACF')}, flush=True)

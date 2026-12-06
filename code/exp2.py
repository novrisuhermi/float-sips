"""Phase-1 experiments: fair calendar information, refit on training + validation data, calendar-aware baselines.

python exp2.py --data EJ --model <name> [--seed 0]
  FLOAT   : FLOAT with the FAR path (as in the first version)
  FLOATX  : FLOAT with a calendar-aware FAR path (FARX warm start)
  FAR / FARX / FARX14 : ridge functional AR on the SIPS lags (FARX: + target-day calendar), FARX14: all 14 lags
  LGBM    : LightGBM on lagged values at the same half-hour, neighbours, daily means and the calendar
  Persistence / SeasonalNaive
  any TSLib / official baseline name : the baseline plus a calendar head for the target day
Learned models: the number of updates (boosting rounds, ridge penalty) is selected on the validation year, then the
model is refitted on training + validation data and forecasts the test year one to seven days ahead (recursively).
"""
import sys, os, json, time, argparse, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as Fn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp import Task, Seq, fit
from float_model import FLOAT, n_params, bspline_basis
torch.set_num_threads(1)
RES = os.environ.get('FLOAT_RES', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results'))
NCF = 28


def calx(c):
    a = 2 * np.pi * c['doy']
    return torch.cat([Fn.one_hot(c['dow'], 7).float(), c['hol'].float()[:, None], Fn.one_hot(c['spec'], 16).float()[:, 1:],
                      c['ram'].float()[:, None], torch.stack([torch.sin(a), torch.cos(a), torch.sin(2 * a), torch.cos(2 * a)], -1)], -1)


def day_cal(task, dd):
    dd = torch.as_tensor(dd); return {k: v[dd] for k, v in task.cal.items()}


def set_split(task, Y):
    """Rolling origin: train up to the end of year Y-2, validate on Y-1, test on Y (2024 keeps the original test period)."""
    dates = pd.DatetimeIndex(task.dates); n = task.Z.shape[0]
    s, e = [int(np.searchsorted(dates, pd.Timestamp(f'{y}-01-01'))) for y in (Y - 1, Y)]
    f = len(dates) if Y == 2024 else int(np.searchsorted(dates, pd.Timestamp(f'{Y + 1}-01-01')))
    task.split = (s, e - s, f - e)
    pairs = lambda d0, d1: np.c_[np.meshgrid(np.arange(n), np.arange(d0, d1), indexing='ij')[0].ravel(), np.meshgrid(np.arange(n), np.arange(d0, d1), indexing='ij')[1].ravel()]
    task.train, task.val, task.test = pairs(task.J, s), pairs(s, e), pairs(e, f)
    rng = np.random.default_rng(123); task.val_sub = task.val[rng.choice(len(task.val), min(4096, len(task.val)), replace=False)]


def aligned_lag(task):
    """Days back to the same position relative to Eid al-Fitr one Hijri year earlier (354 or 355), nearest Eid."""
    import data
    anc = pd.to_datetime(sorted(data.eid_ramadan()[0].values())).values.astype('datetime64[D]')
    days = pd.DatetimeIndex(task.dates).values.astype('datetime64[D]')
    j = np.abs((days[:, None] - anc[None, :]).astype(int)).argmin(1); L = np.full(len(days), 354, np.int64); ok = j >= 1
    L[ok] = (anc[j[ok]] - anc[j[ok] - 1]).astype(int)
    return torch.as_tensor(L)


class CalSeq(nn.Module):
    """Sequence baseline plus a calendar head for the target day: y = f(x) + s(x) g(c_d)."""
    def __init__(self, name, task):
        super().__init__(); self.base = Seq(name, task)
        self.head = nn.Sequential(nn.Linear(NCF, 64), nn.GELU(), nn.Linear(64, task.m))
        nn.init.zeros_(self.head[2].weight); nn.init.zeros_(self.head[2].bias)

    def forward(self, x, me, xd, md, cyc, cf):
        return self.base(x, me, xd, md, cyc) + (x.std(1) + 1e-3) * self.head(cf)


def win_batch_L(task, P, D0=None, Pred=None, L=364):
    """Sequence-model window with a long-range lag token: the curve of day d-L, then the last J contiguous days."""
    J, m = task.J, task.m; i = torch.as_tensor(P[:, 0]); dd = torch.as_tensor(P[:, 1]); K = J + 1
    days = torch.cat([(dd - L)[:, None], dd[:, None] - J + torch.arange(J)[None]], 1)
    x = task.curves(i, days, D0, Pred).reshape(len(P), K * m, 1)
    dmk = task.daymark[days]; D = dmk.shape[-1]
    me = torch.cat([task.tod.repeat(K)[None, :, None].expand(len(P), K * m, 1), dmk[:, :, None, :].expand(len(P), K, m, D).reshape(len(P), K * m, D)], -1)
    fut = torch.cat([task.tod[None, :, None].expand(len(P), m, 1), task.daymark[dd][:, None, :].expand(len(P), m, D)], -1)
    return x, me, torch.cat([x[:, -m:], torch.zeros(len(P), m, 1)], 1), torch.cat([me[:, -m:], fut], 1), task.cal['dow'][days[:, 0]] * m, task.Z[i, dd]


class CalSeqL(CalSeq):
    """CalSeq whose network sees J + 1 day-curves (the long-range lag token first)."""
    def __init__(self, name, task):
        import copy
        tv = copy.copy(task); tv.J = task.J + 1; super().__init__(name, tv)


class FLOATX(FLOAT):
    """FLOAT whose nested functional autoregression also carries functional calendar coefficients (FARX)."""
    def __init__(self, m, **kw):
        super().__init__(m, **kw); self.Ccal = nn.Parameter(torch.zeros(NCF, self.B.shape[1]))

    def forward(self, xl, lags, prior, cal_l=None, cal_t=None, return_attn=False, mask=None):
        out = super().forward(xl, lags, prior, cal_l, cal_t, return_attn, mask)
        add = ((calx(cal_t) @ self.Ccal) @ self.B.T) * (xl.std((1, 2)) + 1e-3)[:, None]
        return (out[0] + add, out[1], out[2]) if return_attn else out + add

    @torch.no_grad()
    def far_init(self, xl, y, lags, xv, yv, cx, cxv, lam_grid=(1e-3, 1e-2, 1e-1, 1.0, 10.0)):
        def prep(xl, y, cx):
            mu = xl.mean((1, 2)); sd = xl.std((1, 2)) + 1e-3
            x = (xl - mu[:, None, None]) / sd[:, None, None]; yt = (y - mu[:, None]) / sd[:, None]
            sc = torch.einsum('bkm,mn->bkn', x, self.B) / self.m
            return torch.cat([sc.reshape(len(x), -1), cx, torch.ones(len(x), 1)], 1).double(), yt.double()
        F, Yt = prep(xl, y, cx); Fv, Yv = prep(xv, yv, cxv)
        Bd = self.B.double(); Pm = torch.linalg.solve(Bd.T @ Bd, Bd.T); A = Yt @ Pm.T; G = F.T @ F; R = F.T @ A; n = len(F); best = None
        for lam in lam_grid:
            W = torch.linalg.solve(G + lam * n * 1e-3 * torch.eye(G.shape[0], dtype=torch.float64), R)
            v = float(((Fv @ W @ Bd.T - Yv) ** 2).mean())
            if best is None or v < best[0]: best = (v, lam, W)
        W = best[2].float(); nb = self.B.shape[1]; K = len(lags)
        for k, l in enumerate(lags): self.Clin.data[int(l)] = W[k * nb:(k + 1) * nb, :].T
        self.Ccal.data = W[K * nb:K * nb + NCF, :].clone(); self.alpha.data = W[-1].clone()
        nn.init.zeros_(self.head2.weight); nn.init.zeros_(self.head2.bias)
        return best[1], best[0]


class FARXSkip:
    """Closed-form calendar-aware functional AR (direct outputs) on the SIPS lags: the statistical expert of the gated
    hybrid. Predictions for the fitting days are cross-fitted over 5 contiguous blocks, so the gate is trained on
    out-of-sample errors of the expert."""
    def __init__(self, task, lags, annual=None):
        self.t, self.lags, self.annual = task, lags, annual; self.B = torch.tensor(bspline_basis(task.m, 12), dtype=torch.float32)

    def feats(self, P, D0=None, Pred=None):
        xl, _, ct, _ = self.t.float_batch(P, self.lags, D0, Pred)
        f = [(torch.einsum('bkm,mn->bkn', xl, self.B) / self.t.m).reshape(len(P), -1), calx(ct)]
        if self.annual:
            dd = torch.as_tensor(P[:, 1]); f.append(self.t.curves(torch.as_tensor(P[:, 0]), (dd - self.annual)[:, None], D0, Pred)[:, 0] @ self.B / self.t.m)
        return torch.cat(f + [torch.ones(len(P), 1)], 1).double()

    def Y(self, P):
        return self.t.Z[torch.as_tensor(P[:, 0]), torch.as_tensor(P[:, 1])].double()

    @staticmethod
    def solve(F, Yv, lam):
        return torch.linalg.solve(F.T @ F + lam * len(F) * 1e-3 * torch.eye(F.shape[1], dtype=torch.float64), F.T @ Yv)

    def select(self, tr, va):
        Ft, Yt, Fv, Yv = self.feats(tr), self.Y(tr), self.feats(va), self.Y(va); best = None
        for lam in [1e-3, 1e-2, 1e-1, 1, 10, 100]:
            v = float(((Fv @ self.solve(Ft, Yt, lam) - Yv) ** 2).mean())
            if best is None or v < best[0]: best = (v, lam)
        self.lam = best[1]; return best

    def build(self, fit_pairs, all_pairs, nfold=5):
        n, N, m = self.t.Z.shape; F, Yv = self.feats(fit_pairs), self.Y(fit_pairs); self.W = self.solve(F, Yv, self.lam)
        self.table = torch.zeros(n, N, m)
        self.table[torch.as_tensor(all_pairs[:, 0]), torch.as_tensor(all_pairs[:, 1])] = (self.feats(all_pairs) @ self.W).float()
        for bk in (np.array_split(np.argsort(fit_pairs[:, 1], kind='stable'), nfold) if nfold else []):
            keep = np.setdiff1d(np.arange(len(fit_pairs)), bk); Wk = self.solve(F[keep], Yv[keep], self.lam)
            self.table[torch.as_tensor(fit_pairs[bk, 0]), torch.as_tensor(fit_pairs[bk, 1])] = (F[bk] @ Wk).float()

    def predict(self, P, D0=None, Pred=None):
        if D0 is None: return self.table[torch.as_tensor(P[:, 0]), torch.as_tensor(P[:, 1])]
        return (self.feats(P, D0, Pred) @ self.W).float()


class Gate(nn.Module):
    """Calendar-gated mixture of the statistical expert and a neural forecaster:
    y = (1 - g) * FARX + g * f,  g = sigmoid(W c_d + b) in (0,1)^m, initialised at g ~ 0.018 (the expert)."""
    def __init__(self, inner, m, b0=-4.0):
        super().__init__(); self.inner = inner; self.gate = nn.Linear(NCF, m)
        nn.init.zeros_(self.gate.weight); nn.init.constant_(self.gate.bias, b0)


def train_fixed(model, fwd, pairs, steps, lr=1e-3, bs=64, seed=0):
    torch.manual_seed(seed); rng = np.random.default_rng(seed + 7)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(steps):
        model.train(); P = pairs[rng.integers(0, len(pairs), bs)]; p, y = fwd(P)
        loss = ((p - y) ** 2).mean(); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()


@torch.no_grad()
def rollout_fn(task, pf, H=7):
    tr, va, te = task.split; n, _, m = task.Z.shape; N = tr + va + te
    ii, oo = np.meshgrid(np.arange(n), np.arange(tr + va, N - H + 1), indexing='ij')
    S = torch.as_tensor(ii.ravel()); D0 = torch.as_tensor(oo.ravel()); Pred = torch.zeros(len(S), H, m)
    for k in range(H):
        P = np.c_[S.numpy(), (D0 + k).numpy()]
        Pred[:, k] = torch.cat([torch.as_tensor(pf(P[a:a + 1024], D0[a:a + 1024], Pred[a:a + 1024]), dtype=torch.float32) for a in range(0, len(P), 1024)])
    return Pred.numpy()


def run(a):
    task = Task(a.data)
    if a.test_year and a.test_year != 2024: set_split(task, a.test_year)
    sfx = f'_y{a.test_year}' if a.test_year and a.test_year != 2024 else ''
    out = os.path.join(RES, a.data + ('_p1' if not sfx else sfx)); os.makedirs(out, exist_ok=True)
    tag = f"{a.model}{'-' + a.abl.replace(',', '-') if a.abl else ''}{'-h' + str(a.hist_years) if a.hist_years else ''}{'+G' if a.gate else ''}{'+L' if a.annual else ''}{'' if a.L == 364 else a.L}{('-' + a.tagx) if a.tagx else ''}_s{a.seed}"; info = dict(data=a.data, model=a.model, gate=a.gate, seed=a.seed); t0 = time.time()
    if a.annual:
        task.train = task.train[task.train[:, 1] >= a.L]
    h0 = max(0, task.split[0] - 365 * a.hist_years) if a.hist_years else 0
    if h0: task.train = task.train[task.train[:, 1] >= h0 + task.J]
    trv = np.concatenate([task.train, task.val]); sp = json.load(open(os.path.join(RES, f'sips_{a.data}{sfx}.json')))
    Y = lambda P: task.Z[torch.as_tensor(P[:, 0]), torch.as_tensor(P[:, 1])]
    model = None
    if a.model in ('Persistence', 'SeasonalNaive'):
        lag = 1 if a.model == 'Persistence' else 7
        def pf(P, D0=None, Pred=None):
            if a.model == 'Persistence' and D0 is not None: return task.Z[torch.as_tensor(P[:, 0]), D0 - 1]
            return task.float_batch(P, [lag], D0, Pred)[0][:, 0]
    elif a.model in ('FAR', 'FARX', 'FARX14', 'FARX14G', 'FARXH', 'FARXH0', 'FARXG', 'FARXD'):
        lags = list(range(1, 15)) if a.model in ('FARX14', 'FARX14G') else sp['lags']
        if os.environ.get('FLOAT_LAGS'): lags = json.loads(os.environ['FLOAT_LAGS'])   # lag-selector comparison
        B = torch.tensor(bspline_basis(task.m, 12), dtype=torch.float32)
        spec_ = {'FARXH': ('H', True), 'FARXH0': ('H', False), 'FARXG': ('G', False), 'FARX14G': ('G', False), 'FARXD': ('GH', True)}
        extra = a.model in spec_
        if extra:
            cals, inter = spec_[a.model]; LH = aligned_lag(task) if 'H' in cals else None   # the holiday-aligned lag is needed only for the H variants
            LG = torch.full_like(LH, a.L) if LH is not None else torch.full((task.Z.shape[1],), a.L, dtype=torch.long)
            Lmax = torch.maximum(LH, LG) if 'G' in cals and 'H' in cals else (LG if cals == 'G' else LH)
        ok = (lambda P: P[(P[:, 1] - Lmax[P[:, 1]].numpy()) >= h0]) if extra else (lambda P: P)
        def feats(P, D0=None, Pred=None):
            xl, _, ct, _ = task.float_batch(P, lags, D0, Pred)
            f = [(torch.einsum('bkm,mn->bkn', xl, B) / task.m).reshape(len(P), -1)] + ([calx(ct)] if a.model != 'FAR' else [])
            if extra:
                dd = torch.as_tensor(P[:, 1]); ii = torch.as_tensor(P[:, 0])
                for c_ in cals:
                    L_ = LH if c_ == 'H' else LG; sa = task.curves(ii, (dd - L_[dd])[:, None], D0, Pred)[:, 0] @ B / task.m; f.append(sa)
                    if inter and c_ == 'H': f += [sa * (ct['spec'] > 0).float()[:, None], sa * ct['ram'].float()[:, None]]
            return torch.cat(f + [torch.ones(len(P), 1)], 1).double()
        Ptr, Pva, Pall = ok(task.train), ok(task.val), ok(trv)
        Ft, Yt, Fv, Yv = feats(Ptr), Y(Ptr).double(), feats(Pva), Y(Pva).double(); best = None
        for lam in [1e-3, 1e-2, 1e-1, 1, 10, 100]:
            W = torch.linalg.solve(Ft.T @ Ft + lam * len(Ft) * 1e-3 * torch.eye(Ft.shape[1], dtype=torch.float64), Ft.T @ Yt)
            v = float(((Fv @ W - Yv) ** 2).mean())
            if best is None or v < best[0]: best = (v, lam, W)
        np.save(os.path.join(out, f'vpred_{tag}.npy'), (feats(task.val) @ best[2]).float().numpy())
        Fa, Ya = feats(Pall), Y(Pall).double()
        W = torch.linalg.solve(Fa.T @ Fa + best[1] * len(Fa) * 1e-3 * torch.eye(Fa.shape[1], dtype=torch.float64), Fa.T @ Ya)
        pf = lambda P, D0=None, Pred=None: (feats(P, D0, Pred) @ W).float()
        info.update(lam=best[1], best_val=best[0], lags=lags, n_params=int(W.numel()), n_fit=int(len(Pall)))
    elif a.model == 'SAFE':
        from safe_model import SAFE, safe_loss
        ab = set(a.abl.split(',')) if a.abl else set(); Lann = a.L if a.anchor == 'FARXG' else None
        lags = sp['lags'] + ([Lann] if Lann and 'noann' not in ab else []); w = np.array(sp['weights'] + ([min(sp['weights'])] if Lann and 'noann' not in ab else []))
        prior = torch.tensor(np.log(w / w.sum()), dtype=torch.float32); Lt = torch.tensor(lags)
        if Lann: task.train = task.train[task.train[:, 1] >= h0 + Lann]
        trv = np.concatenate([task.train, task.val]); allp = np.concatenate([task.train, task.val, task.test])
        farx = FARXSkip(task, sp['lags'], annual=Lann); farx.select(task.train, task.val); nf = 0 if 'nocf' in ab else 5
        safe_kw = json.loads(os.environ.get('FLOAT_SAFE_CFG', '{}'))
        mk = lambda: SAFE(task.m, **safe_kw, use_moe='nomoe' not in ab, use_gate='nogate' not in ab, use_anchor_token='noatok' not in ab, use_attn='noattn' not in ab)
        def fwd_of(mod):
            def fwd(P, D0=None, Pred=None, full=False):
                xl, cl, ct, y = task.float_batch(P, lags, D0, Pred)
                out = mod(xl, Lt[None].expand(len(P), -1), prior[None].expand(len(P), -1), farx.predict(P, D0, Pred), cl, ct, calx(ct))
                return (out if full else out[0]), y
            return fwd
        def train(mod, fwd, pairs, steps, val=None, patience=8):
            torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed + 11); opt = torch.optim.Adam(mod.parameters(), lr=a.lr); hist = []
            if os.environ.get('COST_OUT') and val is not None:
                def _st():
                    mod.train(); P = pairs[rng.integers(0, len(pairs), 64)]; (mn, lo, hi, _), y = fwd(P, full=True); l_ = safe_loss(mn, lo, hi, y)
                    opt.zero_grad(); l_.backward(); nn.utils.clip_grad_norm_(mod.parameters(), 1.0); opt.step()
                __import__('exp').cost_profile(mod, fwd, pairs, _st)
            def vl():
                mod.eval()
                with torch.no_grad(): p = torch.cat([fwd(val[k:k + 2048])[0] for k in range(0, len(val), 2048)])
                return float(((p - Y(val)) ** 2).mean())
            best = (vl(), 0, {k: v.clone() for k, v in mod.state_dict().items()}) if val is not None else None; bad = 0
            for s_ in range(1, steps + 1):
                mod.train(); P = pairs[rng.integers(0, len(pairs), 64)]; (mn, lo, hi, _), y = fwd(P, full=True)
                loss = safe_loss(mn, lo, hi, y); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(mod.parameters(), 1.0); opt.step()
                if val is not None and s_ % 100 == 0:
                    v_ = vl(); hist.append((s_, v_))
                    if v_ < best[0]: best = (v_, s_, {k: v.clone() for k, v in mod.state_dict().items()}); bad = 0
                    else:
                        bad += 1
                        if bad >= patience: break
            if val is not None: mod.load_state_dict(best[2])
            return best, hist
        farx.build(task.train, allp, nfold=nf); torch.manual_seed(a.seed); m1 = mk(); f1 = fwd_of(m1)
        best, hist = train(m1, f1, task.train, a.steps, val=task.val); best_step = best[1]; m1.eval()
        with torch.no_grad():
            vo = [f1(task.val[k:k + 2048], full=True)[0] for k in range(0, len(task.val), 2048)]
        for j, nm_ in enumerate(['vpred', 'vqlo', 'vqhi']): np.save(os.path.join(out, f'{nm_}_{tag}.npy'), torch.cat([o[j] for o in vo]).numpy().astype(np.float32))
        farx.build(trv, allp, nfold=nf); torch.manual_seed(a.seed); model = mk(); f2 = fwd_of(model)
        train(model, f2, trv, best_step); model.eval()
        with torch.no_grad():
            to = [f2(task.test[k:k + 2048], full=True)[0] for k in range(0, len(task.test), 2048)]
        np.save(os.path.join(out, f'qlo_{tag}.npy'), torch.cat([o[1] for o in to]).numpy().astype(np.float32)); np.save(os.path.join(out, f'qhi_{tag}.npy'), torch.cat([o[2] for o in to]).numpy().astype(np.float32))
        for key in ('route', 'gate'): np.save(os.path.join(out, f'{key}_{tag}.npy'), torch.cat([o[3][key] for o in to]).numpy().astype(np.float32))
        np.save(os.path.join(out, f'attn_{tag}.npy'), torch.cat([o[3]['attn'] for o in to]).numpy().astype(np.float32))
        torch.save(model.state_dict(), os.path.join(out, f'model_{tag}.pt'))
        pf = lambda P, D0=None, Pred=None: f2(P, D0, Pred)[0]
        info.update(best_step=best_step, best_val=best[0], n_params=n_params(model), anchor=a.anchor, lags=lags, abl=sorted(ab), hist=hist)
    elif a.model == 'CORR':
        # residual correctors on exactly the target, inputs, anchor, selection and refit used by SAFE (Reviewer 2: linear, MLP, LightGBM)
        Lann = a.L if a.anchor == 'FARXG' else None; lags = sp['lags'] + ([Lann] if Lann else [])
        if Lann: task.train = task.train[task.train[:, 1] >= h0 + Lann]
        trv = np.concatenate([task.train, task.val]); allp = np.concatenate([task.train, task.val, task.test])
        farx = FARXSkip(task, sp['lags'], annual=Lann); farx.select(task.train, task.val); Bs = torch.tensor(bspline_basis(task.m, 12), dtype=torch.float32)
        def raw(P, D0=None, Pred=None):
            xl, _, ct, _ = task.float_batch(P, lags, D0, Pred); return xl, farx.predict(P, D0, Pred), calx(ct)
        def design(P, D0=None, Pred=None):
            xl, A, c = raw(P, D0, Pred)
            return torch.cat([(torch.einsum('bkm,mn->bkn', xl, Bs) / task.m).reshape(len(P), -1), A @ Bs / task.m, c, torch.ones(len(P), 1)], 1), A
        def rows(P, D0=None, Pred=None):
            xl, A, c = raw(P, D0, Pred); b_, K, m_ = xl.shape
            F = torch.cat([xl.permute(0, 2, 1).reshape(b_ * m_, K), A.reshape(-1, 1), torch.arange(m_).repeat(b_)[:, None].float(), c.repeat_interleave(m_, 0)], 1).numpy()
            return F, A
        def chunks(f, P, D0=None, Pred=None): return torch.cat([f(P[k:k + 2048], D0, Pred) for k in range(0, len(P), 2048)])
        def mse(p, P): return float(((p - Y(P)) ** 2).mean())
        def stage(Ptr, Pev, n_fix=None):
            """fit on Ptr; select on Pev (stage one) or use n_fix (refit); returns predictor, selection value, complexity"""
            k = a.corr
            if k == 'lin':
                Xt, At = design(Ptr); Rt = (Y(Ptr) - At).double(); Xt = Xt.double(); cand = [(None, 0.0)] if n_fix is None else []
                lams = [n_fix] if n_fix is not None else [1e-3, 1e-2, 1e-1, 1, 10, 100, 1e3]
                best = None
                for lam in lams:
                    if lam == 0: continue
                    W = torch.linalg.solve(Xt.T @ Xt + lam * len(Xt) * 1e-3 * torch.eye(Xt.shape[1], dtype=torch.float64), Xt.T @ Rt)
                    f = (lambda W_: (lambda P, D0=None, Pred=None: (lambda XA: XA[1] + (XA[0].double() @ W_).float())(design(P, D0, Pred))))(W)
                    v = mse(chunks(f, Pev), Pev) if Pev is not None else 0.0
                    if best is None or v < best[0]: best = (v, lam, f, int(W.numel()))
                if n_fix is None:
                    v0 = mse(chunks(lambda P, D0=None, Pred=None: raw(P, D0, Pred)[1], Pev), Pev)
                    if v0 <= best[0]: return (lambda P, D0=None, Pred=None: raw(P, D0, Pred)[1]), v0, 0, 0
                return best[2], best[0], best[1], best[3]
            if k == 'lgbm':
                import lightgbm as lgb
                Ft, At = rows(Ptr); Rt = (Y(Ptr) - At).reshape(-1).numpy()
                kw = dict(learning_rate=0.05, num_leaves=31, min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, n_jobs=1, verbose=-1, random_state=a.seed)
                if n_fix is None:
                    Fv, Av = rows(Pev); Rv = (Y(Pev) - Av).reshape(-1).numpy()
                    m1 = lgb.LGBMRegressor(n_estimators=2000, **kw); m1.fit(Ft, Rt, eval_set=[(Fv, Rv)], callbacks=[lgb.early_stopping(100, verbose=False)])
                    n_it = int(m1.best_iteration_ or 2000); pv = Av + torch.tensor(m1.predict(Fv, num_iteration=n_it).reshape(Av.shape), dtype=torch.float32)
                    v, v0 = mse(pv, Pev), mse(Av, Pev)
                    if v0 <= v: return (lambda P, D0=None, Pred=None: raw(P, D0, Pred)[1]), v0, 0, 0
                    def fv(P, D0=None, Pred=None):
                        F, A = rows(P, D0, Pred); return A + torch.tensor(m1.predict(F, num_iteration=n_it).reshape(A.shape), dtype=torch.float32)
                    return fv, v, n_it, n_it
                m2 = lgb.LGBMRegressor(n_estimators=max(1, n_fix), **kw); m2.fit(Ft, Rt)
                def f(P, D0=None, Pred=None):
                    F, A = rows(P, D0, Pred); return A + torch.tensor(m2.predict(F).reshape(A.shape), dtype=torch.float32)
                return f, 0.0, n_fix, n_fix
            if k == 'mlp':
                X0, _ = design(Ptr[:2]); torch.manual_seed(a.seed)
                net = nn.Sequential(nn.Linear(X0.shape[1], 128), nn.ReLU(), nn.Dropout(0.1), nn.Linear(128, 128), nn.ReLU(), nn.Dropout(0.1), nn.Linear(128, task.m))
                nn.init.zeros_(net[-1].weight); nn.init.zeros_(net[-1].bias)   # update 0 returns the anchor
                Xt, At = design(Ptr); Rt = Y(Ptr) - At; mu, sd = Xt.mean(0), Xt.std(0) + 1e-6; Xt = (Xt - mu) / sd
                opt = torch.optim.Adam(net.parameters(), lr=a.lr); rng = np.random.default_rng(a.seed + 11)
                def pred_fn(P, D0=None, Pred=None):
                    X, A = design(P, D0, Pred); net.eval()
                    with torch.no_grad(): return A + net((X - mu) / sd)
                steps = a.steps if n_fix is None else n_fix; best = (mse(chunks(pred_fn, Pev), Pev), 0, {q: v.clone() for q, v in net.state_dict().items()}) if n_fix is None else None; bad = 0
                for s_ in range(1, steps + 1):
                    net.train(); idx = rng.integers(0, len(Xt), 64); loss = ((net(Xt[idx]) - Rt[idx]) ** 2).mean()
                    opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
                    if n_fix is None and s_ % 100 == 0:
                        v_ = mse(chunks(pred_fn, Pev), Pev)
                        if v_ < best[0]: best = (v_, s_, {q: v.clone() for q, v in net.state_dict().items()}); bad = 0
                        else:
                            bad += 1
                            if bad >= 8: break
                if n_fix is None: net.load_state_dict(best[2]); return pred_fn, best[0], best[1], sum(p.numel() for p in net.parameters())
                return pred_fn, 0.0, n_fix, sum(p.numel() for p in net.parameters())
        farx.build(task.train, allp, nfold=5); f1, best_val, sel, npar = stage(task.train, task.val)
        np.save(os.path.join(out, f'vpred_{tag}.npy'), chunks(f1, task.val).numpy().astype(np.float32))
        farx.build(trv, allp, nfold=5)
        if sel == 0: pf = lambda P, D0=None, Pred=None: raw(P, D0, Pred)[1]
        else: pf, _, _, npar = stage(trv, None, n_fix=sel)
        info.update(best_val=best_val, corr=a.corr, selected=sel, fallback=bool(sel == 0), n_params=int(npar), anchor=a.anchor, lags=lags)
    elif a.model == 'LGBM':
        # trees cannot extrapolate a growing level, so every curve is expressed as a deviation from the mean of the last 7 days
        import lightgbm as lgb
        L14 = list(range(1, 15))
        def feats(P, D0=None, Pred=None):
            xl, _, ct, _ = task.float_batch(P, L14, D0, Pred); b, K, m = xl.shape
            lev = xl[:, :7].mean((1, 2)); x = xl - lev[:, None, None]; x1 = x[:, 0]
            F = torch.cat([x.permute(0, 2, 1).reshape(b * m, K), torch.stack([torch.roll(x1, 1, 1), torch.roll(x1, -1, 1)], -1).reshape(b * m, 2),
                           torch.stack([x[:, 0].mean(1), x[:, 6].mean(1), xl[:, :7].std((1, 2))], -1).repeat_interleave(m, 0),
                           torch.arange(m).repeat(b)[:, None].float(), calx(ct).repeat_interleave(m, 0)], 1).numpy()
            return F, lev
        def tgt(P):
            _, lev = feats(P); return (Y(P) - lev[:, None]).reshape(-1).numpy()
        kw = dict(learning_rate=0.05, num_leaves=63, min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, n_jobs=1, verbose=-1, random_state=a.seed)
        m1 = lgb.LGBMRegressor(n_estimators=3000, **kw)
        m1.fit(feats(task.train)[0], tgt(task.train), eval_set=[(feats(task.val)[0], tgt(task.val))], callbacks=[lgb.early_stopping(100, verbose=False)])
        bi = int(m1.best_iteration_ or 3000); m2 = lgb.LGBMRegressor(n_estimators=bi, **kw); m2.fit(feats(trv)[0], tgt(trv))
        def pf(P, D0=None, Pred=None):
            F, lev = feats(P, D0, Pred)
            return torch.tensor(m2.predict(F).reshape(len(P), task.m), dtype=torch.float32) + lev[:, None]
        info.update(best_iter=bi, best_val=float(m1.best_score_['valid_0']['l2']))
    else:
        if a.model in ('FLOAT', 'FLOATX'):
            lags = sp['lags'] + ([a.L] if a.annual else []); w = np.array(sp['weights'] + ([min(sp['weights'])] if a.annual else []))
            prior = torch.tensor(np.log(w / w.sum()), dtype=torch.float32); L = torch.tensor(lags)
            kw_ = dict(jmax=max(364, a.L), long_lags=True) if a.annual else {}
            mk = lambda: (FLOATX if a.model == 'FLOATX' else FLOAT)(task.m, **kw_)
            def fwd_of(mod):
                def fwd(P, D0=None, Pred=None):
                    xl, cl, ct, y = task.float_batch(P, lags, D0, Pred)
                    return mod(xl, L[None].expand(len(P), -1), prior[None].expand(len(P), -1), cl, ct), y
                return fwd
            def init(mod, pairs):
                rng = np.random.default_rng(a.seed); Pt = pairs[rng.choice(len(pairs), min(20000, len(pairs)), replace=False)]
                xl, _, ct, y = task.float_batch(Pt, lags); xv, _, cv, yv = task.float_batch(task.val_sub, lags)
                return mod.far_init(xl, y, lags, xv, yv, calx(ct), calx(cv)) if a.model == 'FLOATX' else mod.far_init(xl, y, lags, xv, yv)
        else:
            mk = (lambda: CalSeqL(a.model, task)) if a.annual else (lambda: CalSeq(a.model, task)); init = None
            wb = (lambda P, D0=None, Pred=None: win_batch_L(task, P, D0, Pred, L=a.L)) if a.annual else task.win_batch
            def fwd_of(mod):
                def fwd(P, D0=None, Pred=None):
                    x, me, xd, md, cyc, y = wb(P, D0, Pred)
                    return mod(x, me, xd, md, cyc, calx(day_cal(task, P[:, 1]))), y
                return fwd
        if a.gate:
            farx = FARXSkip(task, sp['lags']); farx.select(task.train, task.val); allp = np.concatenate([task.train, task.val, task.test])
            farx.build(task.train, allp); inner_mk, inner_fwd_of = mk, fwd_of
            if a.model == 'FLOAT': inner_mk = lambda: FLOAT(task.m, use_lin=False)
            mk = lambda: Gate(inner_mk(), task.m); init = None
            def fwd_of(mod):
                fi = inner_fwd_of(mod.inner)
                def fwd(P, D0=None, Pred=None):
                    out, y = fi(P, D0, Pred); yf = farx.predict(P, D0, Pred)
                    g = torch.sigmoid(mod.gate(calx(day_cal(task, P[:, 1])))); return yf + g * (out - yf), y
                return fwd
        torch.manual_seed(a.seed); m1 = mk(); f1 = fwd_of(m1)
        if init: init(m1, task.train)
        r1 = fit(m1, f1, task, task.train, a.steps, a.lr, eval_every=100, patience=6, seed=a.seed)
        best_step = int(min(r1['hist'], key=lambda h: h[2])[0])
        m1.eval()      # out-of-sample validation forecasts of the stage-1 model (used by the combination step)
        with torch.no_grad():
            vp = torch.cat([f1(task.val[k:k + 1024])[0] for k in range(0, len(task.val), 1024)]).numpy()
        np.save(os.path.join(out, f'vpred_{tag}.npy'), vp.astype(np.float32))
        if a.vonly:
            vy = Y(task.val).numpy()
            print(f"{a.data} {tag}: validation mse {float(((vp - vy) ** 2).mean()):.4f} best_step {best_step}", flush=True); return
        if a.gate: farx.build(trv, allp)
        torch.manual_seed(a.seed); model = mk(); f2 = fwd_of(model)
        if init: init(model, trv)
        train_fixed(model, f2, trv, best_step, a.lr, seed=a.seed); model.eval()
        pf = lambda P, D0=None, Pred=None: f2(P, D0, Pred)[0]
        info.update(best_step=best_step, best_val=r1['best_val'], n_params=n_params(model))
        if a.model.startswith('FLOAT'): torch.save(model.state_dict(), os.path.join(out, f'model_{tag}.pt'))
        if a.gate:
            with torch.no_grad(): np.save(os.path.join(out, f'gate_{tag}.npy'), torch.sigmoid(model.gate(calx(day_cal(task, task.test[:, 1])))).numpy())
            info.update(farx_lam=farx.lam)
    with torch.no_grad():
        pred = torch.cat([torch.as_tensor(pf(task.test[k:k + 1024]), dtype=torch.float32) for k in range(0, len(task.test), 1024)]).numpy()
        mp = rollout_fn(task, pf)
    y = Y(task.test).numpy(); info.update(test_mse=float(((pred - y) ** 2).mean()), test_mae=float(np.abs(pred - y).mean()), time=time.time() - t0)
    np.save(os.path.join(out, f'pred_{tag}.npy'), pred.astype(np.float32)); np.save(os.path.join(out, f'mpred_{tag}.npy'), mp.astype(np.float32))
    json.dump(info, open(os.path.join(out, f'info_{tag}.json'), 'w'), default=float)
    print(f"{a.data} {tag}: mse {info['test_mse']:.4f} mae {info['test_mae']:.4f} best_step {info.get('best_step', '-')} time {info['time']:.0f}s", flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--tagx', default=''); ap.add_argument('--corr', default='lin'); ap.add_argument('--data', default='EJ'); ap.add_argument('--model', default='FLOATX'); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--steps', type=int, default=2000); ap.add_argument('--lr', type=float, default=1e-3); ap.add_argument('--gate', action='store_true'); ap.add_argument('--vonly', action='store_true'); ap.add_argument('--test_year', type=int, default=None); ap.add_argument('--annual', action='store_true'); ap.add_argument('--L', type=int, default=364); ap.add_argument('--anchor', default='FARXG'); ap.add_argument('--abl', default=''); ap.add_argument('--hist_years', type=int, default=0)
    run(ap.parse_args())

"""Calendar-conditioned combination of the statistical expert (FARX on the SIPS lags) and a neural expert.

Both experts are trained on the training years; the combination weights g(t, c) = sigmoid(B(t) A z(c)) are estimated on
their out-of-sample forecasts for the validation year and then applied to the experts refitted on training + validation
data (test year, day-ahead and recursive 1-7 days ahead). z(c) = [1, weekend, holiday, festival window, Ramadan].
Ablations: A equal weights 0.5, C one constant weight, T time-of-day weight; G is the proposed calendar gate.
"""
import sys, os, json, numpy as np, torch
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from exp import Task
from exp2 import FARXSkip
from float_model import bspline_basis
from post_p1 import P1, daytypes
from post import dm_test
torch.set_num_threads(1)
RES = __import__('os').environ.get('FLOAT_RES', 'results')
EXPERTS = ['TimeXer', 'TimeMixer', 'SegRNN', 'PatchTST', 'TiDE', 'iTransformer', 'CycleNet', 'DLinear', 'SparseTSF', 'FLOAT', 'FLOATX']


def zdesign(task, days):
    c = {k: v.numpy() for k, v in task.cal.items()}; d = np.asarray(days)
    return np.c_[np.ones(len(d)), c['dow'][d] >= 5, c['hol'][d] > 0, c['spec'][d] > 0, c['ram'][d] > 0].astype(np.float32)


def fit_gate(F, X, Yv, Z, kind, lam=1e-6, nb=8):
    m = F.shape[1]; Bt = torch.tensor(bspline_basis(m, nb), dtype=torch.float32)
    F, X, Yv, Z = [torch.as_tensor(v, dtype=torch.float32) for v in (F, X, Yv, Z)]
    P = torch.zeros({'C': (1,), 'T': (nb,), 'G': (nb, Z.shape[1])}[kind], requires_grad=True)
    def g_of(Zq):
        if kind == 'C': return torch.sigmoid(P).expand(len(Zq), m)
        if kind == 'T': return torch.sigmoid(Bt @ P)[None].expand(len(Zq), m)
        return torch.sigmoid(Zq @ (Bt @ P).T)
    opt = torch.optim.LBFGS([P], lr=1, max_iter=500, line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad(); g = g_of(Z); loss = (((1 - g) * F + g * X - Yv) ** 2).mean() + lam * (P ** 2).sum(); loss.backward(); return loss
    opt.step(closure)
    return lambda Zq: g_of(torch.as_tensor(Zq, dtype=torch.float32)).detach().numpy()


def run(name, experts=EXPERTS, seed=0):
    t = Task(name); tr, va, te = t.split; out = f'{RES}/{name}_p1'; N = t.Z.shape[1]
    sp = json.load(open(f'{RES}/sips_{name}.json')); fx = FARXSkip(t, sp['lags']); fx.select(t.train, t.val)
    W = fx.solve(fx.feats(t.train), fx.Y(t.train), fx.lam)
    Fval = (fx.feats(t.val) @ W).float().numpy(); Yval = t.Z[torch.as_tensor(t.val[:, 0]), torch.as_tensor(t.val[:, 1])].numpy()
    Fte = np.load(f'{out}/pred_FARX_s{seed}.npy'); Fm = np.load(f'{out}/mpred_FARX_s{seed}.npy'); H = Fm.shape[1]
    o = np.arange(tr + va, N - H + 1); Zval, Zte = zdesign(t, t.val[:, 1]), zdesign(t, t.test[:, 1]); info = {}
    for X in experts:
        if not os.path.exists(f'{out}/vpred_{X}_s{seed}.npy'): continue
        Xval = np.load(f'{out}/vpred_{X}_s{seed}.npy'); Xte = np.load(f'{out}/pred_{X}_s{seed}.npy'); Xm = np.load(f'{out}/mpred_{X}_s{seed}.npy')
        info[X] = {'val_mse_X': float(((Xval - Yval) ** 2).mean()), 'val_mse_F': float(((Fval - Yval) ** 2).mean())}
        for kind in 'ACTG':
            gf = (lambda Zq: np.full((len(Zq), t.m), 0.5, np.float32)) if kind == 'A' else fit_gate(Fval, Xval, Yval, Zval, kind)
            g = gf(Zte); gm = np.stack([gf(zdesign(t, o + h)) for h in range(H)], 1); tag = f'{X}+{kind}_s{seed}'
            np.save(f'{out}/pred_{tag}.npy', ((1 - g) * Fte + g * Xte).astype(np.float32)); np.save(f'{out}/mpred_{tag}.npy', ((1 - gm) * Fm + gm * Xm).astype(np.float32))
            if kind == 'G':
                np.save(f'{out}/gate_{tag}.npy', g.astype(np.float32)); gv = gf(Zval)
                info[X]['val_mse_G'] = float((((1 - gv) * Fval + gv * Xval - Yval) ** 2).mean())
                info[X]['gate_by_type'] = {k: float(g[v].mean()) for k, v in daytypes(name).items() if v.sum() > 0}
    # summary
    ds = P1(name); dt = {k: v for k, v in daytypes(name).items() if v.sum() > 0}
    def M(tag):
        r = ds.get(tag); return ds.metrics(*r), ds.daily(*r, 'se'), ds.daily(*r, 'ape')
    mF, sF, aF = M(f'FARX_s{seed}')
    print(f'\n=== {name}: test MAPE (%)   FARX alone {mF["mape"]:.2f}   [festival-window MAPE in brackets where present]')
    print(f"{'expert':12s} {'alone':>6s} {'A=0.5':>6s} {'C':>6s} {'T':>6s} {'G':>6s}  {'RMSE X->G':>14s}  DM p (G vs X, G vs FARX)  gate by day type")
    rows = {}
    for X in experts:
        if X not in info: continue
        r = {k: M(f'{X}{k}_s{seed}') for k in ['', '+A', '+C', '+T', '+G']}; rows[X] = {k: v[0] for k, v in r.items()}
        fest = f" [{r[''][2][dt['festival']].mean():.2f}->{r['+G'][2][dt['festival']].mean():.2f}]" if 'festival' in dt else ''
        print(f"{X:12s} " + ' '.join(f"{r[k][0]['mape']:6.2f}" for k in ['', '+A', '+C', '+T', '+G']) +
              f"  {r[''][0]['rmse']:6.1f}->{r['+G'][0]['rmse']:6.1f}  {dm_test(r['+G'][1], r[''][1])[1]:.3f}, {dm_test(r['+G'][1], sF)[1]:.3f}{fest}  " +
              ' '.join(f"{k[:4]} {v:.2f}" for k, v in info[X]['gate_by_type'].items()))
    json.dump({'info': info, 'rows': rows}, open(f'{RES}/stack_{name}.json', 'w'), indent=1, default=float)


if __name__ == '__main__':
    for nm in sys.argv[1:] or ['EJ']: run(nm)

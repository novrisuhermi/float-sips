"""Statistical expert + neural forecaster, combined with a calendar gate whose weights are estimated on the validation
year (penalty chosen by 5-fold blocked cross-validation inside that year); rolling-origin aware; partner control =
equal-weight pair of the network with the other network of lowest validation error."""
import sys, os, json, numpy as np, torch
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from exp import Task
from exp2 import set_split
from stack import zdesign, fit_gate
from post import dm_test
torch.set_num_threads(1)
RES = __import__('os').environ.get('FLOAT_RES', 'results')
NETS = ['TimeXer', 'TimeMixer', 'SegRNN', 'PatchTST', 'TiDE', 'iTransformer', 'CycleNet', 'DLinear', 'FLOAT', 'FLOATX']


def cv_lambda(F, X, Yv, Z, grid=(0.0, 1e-5, 1e-4, 1e-3), nfold=5):
    blocks = np.array_split(np.arange(len(F)), nfold); best = None
    for lam in grid:
        err = 0.0
        for b in blocks:
            k = np.setdiff1d(np.arange(len(F)), b); g = fit_gate(F[k], X[k], Yv[k], Z[k], 'G', lam)(Z[b])
            err += float((((1 - g) * F[b] + g * X[b] - Yv[b]) ** 2).sum())
        if best is None or err < best[0]: best = (err, lam)
    return best[1]


class Ev:
    def __init__(self, name, Y=None):
        t = Task(name)
        if Y and Y != 2024: set_split(t, Y)
        self.t = t; tr, va, te = t.split; self.dir = f'{RES}/{name}_p1' if not Y or Y == 2024 else f'{RES}/{name}_y{Y}'
        self.mu, self.sd = float(t.mu[0]), float(t.sd[0]); self.yz = t.Z[0, tr + va:tr + va + te].numpy(); self.y = self.yz * self.sd + self.mu
        self.yv = t.Z[0, tr:tr + va].numpy(); c = {k: v.numpy() for k, v in t.cal.items()}; d = np.arange(tr + va, tr + va + te)
        eid = c['spec'][d] > 0; hol = (c['hol'][d] > 0) & ~eid; ram = (c['ram'][d] > 0) & ~eid & ~hol
        self.types = {k: v for k, v in {'reg': ~(eid | hol | ram), 'Ram': ram, 'hol': hol, 'fest': eid}.items() if v.sum() > 0}
        self.Zv, self.Zt = zdesign(t, np.arange(tr, tr + va)), zdesign(t, d)

    def load(self, tag, kind='pred'):
        f = f'{self.dir}/{kind}_{tag}.npy'; return np.load(f) if os.path.exists(f) else None

    def mape_d(self, pz):
        return (np.abs(pz * self.sd + self.mu - self.y) / self.y).mean(1) * 100

    def se_d(self, pz):
        return ((pz - self.yz) ** 2).mean(1)

    def s(self, pz):
        md = self.mape_d(pz); return dict(mape=md.mean(), rmse=float(np.sqrt((((pz - self.yz) * self.sd) ** 2).mean()))) | {k: md[v].mean() for k, v in self.types.items()}


def run(name, Y=None, experts=('FARX', 'FARXG', 'FARXD'), nets=NETS):
    ev = Ev(name, Y); P = {k: ev.load(f'{k}_s0') for k in list(experts) + nets + ['FARXH', 'FARXH0', 'FARX14', 'LGBM', 'SeasonalNaive']}
    P = {k: v for k, v in P.items() if v is not None}; V = {k: ev.load(f'{k}_s0', 'vpred') for k in P}
    print(f"\n=== {name} test {Y or 2024}: single models   (" + ', '.join(f'{k} {int(v.sum())} d' for k, v in ev.types.items()) + ')')
    for k in sorted(P, key=lambda k: ev.s(P[k])['mape']):
        r = ev.s(P[k]); print(f"{k:13s} MAPE {r['mape']:5.2f} RMSE {r['rmse']:6.1f} | " + ' '.join(f"{t} {r[t]:5.2f}" for t in ev.types))
    vm = {k: float(((V[k] - ev.yv) ** 2).mean()) for k in nets if k in P and V.get(k) is not None}
    out = {}
    for E in experts:
        if E not in P or V.get(E) is None: continue
        print(f"\n--- expert {E} ({ev.s(P[E])['mape']:.2f}%): network alone -> calendar gate | equal weights | pair with best other network")
        for X in sorted(vm, key=vm.get):
            lam = cv_lambda(V[E], V[X], ev.yv, ev.Zv); gf = fit_gate(V[E], V[X], ev.yv, ev.Zv, 'G', lam); g = gf(ev.Zt)
            G = (1 - g) * P[E] + g * P[X]; A = 0.5 * (P[E] + P[X]); o = min([k for k in vm if k != X], key=vm.get); Q = 0.5 * (P[X] + P[o])
            rx, rg, ra, rq = ev.s(P[X]), ev.s(G), ev.s(A), ev.s(Q)
            p1 = dm_test(ev.se_d(G), ev.se_d(P[X]))[1]; p2 = dm_test(ev.se_d(G), ev.se_d(Q))[1]; p3 = dm_test(ev.se_d(G), ev.se_d(P[E]))[1]
            ft = 'fest' if 'fest' in ev.types else list(ev.types)[-1]
            print(f"{X:12s} {rx['mape']:5.2f} -> G {rg['mape']:5.2f} (lam {lam:g}) | A {ra['mape']:5.2f} | pair({o[:8]}) {rq['mape']:5.2f} | DM p G vs net {p1:.3f}, vs pair {p2:.3f}, vs expert {p3:.3f} | {ft} {rx[ft]:.2f}->{rg[ft]:.2f} (pair {rq[ft]:.2f}) | gate " +
                  ' '.join(f"{k} {g[v].mean():.2f}" for k, v in ev.types.items()))
            np.save(f'{ev.dir}/pred_{X}+{E}_s0.npy', G.astype(np.float32)); out[f'{X}+{E}'] = dict(net=rx, gate=rg, avg=ra, pair=rq, other=o, lam=lam, p_net=p1, p_pair=p2, p_expert=p3)
    json.dump(out, open(f"{RES}/stack2_{name}_{Y or 2024}.json", 'w'), indent=1, default=float)


if __name__ == '__main__':
    name = sys.argv[1]; Y = int(sys.argv[2]) if len(sys.argv) > 2 else None
    run(name, Y, experts=tuple(sys.argv[3].split(',')) if len(sys.argv) > 3 else ('FARX', 'FARXG', 'FARXD'))

"""Cross-dataset benchmark: single models, statistical expert selected on validation, combinations, DM tests, MCS.
Writes results/summary.json (aggregate metrics only) and LaTeX tables."""
import os, sys, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp import Task
from exp2 import set_split
from post import dm_test, mcs
RES = os.environ.get('FLOAT_RES', 'results'); TAB = os.environ.get('FLOAT_TABLES', 'tables')
NETS = ['TimeXer', 'TimeMixer', 'SegRNN', 'PatchTST', 'iTransformer', 'DLinear', 'CycleNet', 'FLOATX']
EXTRA = ['TiDE', 'SparseTSF', 'FLOAT', 'LGBM']
STAT = ['FARX', 'FARX14', 'FARXG']
SETS = [('EJ', 2024, 'East Java 2024'), ('EJ', 2023, 'East Java 2023'), ('VIC', None, 'Victoria 2014'), ('ES', None, 'Spain 2018'),
        ('NSW', None, 'NSW 2014'), ('QLD', None, 'QLD 2014'), ('SA', None, 'SA 2014'), ('TAS', None, 'TAS 2014'), ('VICL', None, 'VIC-L 2014')]


class Bench:
    def __init__(self, name, Y=None):
        t = Task(name)
        if Y and Y != 2024: set_split(t, Y)
        self.name, self.t = name, t; tr, va, te = t.split; self.te, self.n = te, t.Z.shape[0]
        self.dir = f'{RES}/{name}_p1' if not Y or Y == 2024 else f'{RES}/{name}_y{Y}'
        P, V = t.test, t.val; self.P = P
        self.yz = t.Z[P[:, 0], P[:, 1]].numpy(); self.yvz = t.Z[V[:, 0], V[:, 1]].numpy()
        self.mu, self.sd = np.asarray(t.mu)[P[:, 0], None], np.asarray(t.sd)[P[:, 0], None]; self.y = self.yz * self.sd + self.mu
        c = {k: v.numpy() for k, v in t.cal.items()}; d = P[:, 1]
        eid = c['spec'][d] > 0; hol = (c['hol'][d] > 0) & ~eid; ram = (c['ram'][d] > 0) & ~eid & ~hol
        self.types = {k: v for k, v in {'regular': ~(eid | hol | ram), 'Ramadan': ram, 'holiday': hol, 'festival': eid}.items() if v.sum() > 0}
        self.panel = self.n > 1
        Ytr = t.Z[0, :tr].numpy() * float(np.asarray(t.sd)[0]) + float(np.asarray(t.mu)[0]); self.scale = float(np.abs(Ytr[7:] - Ytr[:-7]).mean())   # weekly seasonal-naive MAE in sample

    def load(self, tag, kind='pred'):
        f = f'{self.dir}/{kind}_{tag}_s0.npy'; return np.load(f) if os.path.exists(f) else None

    def metrics(self, pz):
        p = pz * self.sd + self.mu; e = p - self.y; ae = np.abs(e)
        out = dict(wape=float(ae.sum() / np.abs(self.y).sum() * 100), rmse=float(np.sqrt((e ** 2).mean())), mase=float(ae.mean() / self.scale))
        if not self.panel:
            out['mape'] = float((ae / np.abs(self.y)).mean() * 100)
            ad = (ae / np.abs(self.y)).mean(1) * 100; out.update({k: float(ad[v].mean()) for k, v in self.types.items()})
        out['score'] = out.get('mape', out['wape']); return out

    def daily(self, pz):
        return ((pz - self.yz) ** 2).mean(1).reshape(self.n, self.te).mean(0)


def run_set(name, Y, label):
    b = Bench(name, Y); single = {}
    for k in STAT + NETS + EXTRA + ['SeasonalNaive', 'Persistence']:
        p = b.load(k)
        if p is not None: single[k] = p
    vp = {k: b.load(k, 'vpred') for k in single}; vm = {k: float(((v - b.yvz) ** 2).mean()) for k, v in vp.items() if v is not None}
    stat = [k for k in STAT if k in vm]; E = min(stat, key=vm.get) if stat else None
    rows = {k: b.metrics(p) for k, p in single.items()}; L = {k: b.daily(p) for k, p in single.items()}
    combos = {}
    nets = [k for k in NETS if k in single and k in vm]
    for X in nets:
        if E is None: break
        ev_, xv_ = vp[E] - b.yvz, vp[X] - b.yvz; dlt = ev_ - xv_
        w = float(np.clip((ev_ * dlt).sum() / max((dlt ** 2).sum(), 1e-12), 0, 1))
        A = 0.5 * (single[X] + single[E]); Cw = (1 - w) * single[E] + w * single[X]
        o = min([k for k in nets if k != X], key=vm.get) if len(nets) > 1 else None
        Q = 0.5 * (single[X] + single[o]) if o else None
        combos[X] = dict(avg=b.metrics(A), const=b.metrics(Cw), w=w, pair=b.metrics(Q) if o is not None else None, other=o,
                         p_net=dm_test(b.daily(A), L[X])[1], p_expert=dm_test(b.daily(A), L[E])[1],
                         p_pair=dm_test(b.daily(A), b.daily(Q))[1] if o is not None else None)
        L[f'{X}+E'] = b.daily(A); rows[f'{X}+E'] = combos[X]['avg']
    keys = [k for k in rows if k not in ('Persistence',)]
    pv = mcs(np.stack([L[k] for k in keys], 1)); inmcs = {k: float(p) for k, p in zip(keys, pv)}
    best_single = min([k for k in single if k not in ('SeasonalNaive', 'Persistence')], key=lambda k: rows[k]['score'])
    best_net = min([k for k in NETS + EXTRA if k in single], key=lambda k: rows[k]['score'])
    return dict(label=label, name=name, year=Y, metric='MAPE' if not b.panel else 'WAPE', expert=E, val_mse=vm, rows=rows, combos=combos,
                mcs=inmcs, best_single=best_single, best_net=best_net, types=list(b.types), n_series=b.n, test_days=b.te)


if __name__ == '__main__':
    allr = {}
    for name, Y, label in SETS:
        try:
            r = run_set(name, Y, label); allr[label] = r
        except Exception as ex:
            print('skip', label, ex); continue
        rw = r['rows']; m = r['metric']
        print(f"\n=== {label} ({m}); expert by validation: {r['expert']}; best single {r['best_single']} {rw[r['best_single']]['score']:.2f}; best network {r['best_net']} {rw[r['best_net']]['score']:.2f}")
        for X, c in sorted(r['combos'].items(), key=lambda kv: kv[1]['avg']['score']):
            print(f"  {X:12s} {rw[X]['score']:5.2f} -> +{r['expert']} {c['avg']['score']:5.2f} (w*={c['w']:.2f}: {c['const']['score']:5.2f}) | pair {c['pair']['score'] if c['pair'] else float('nan'):5.2f} | DM p vs net {c['p_net']:.3f}, vs expert {c['p_expert']:.3f}, vs pair {c['p_pair'] if c['p_pair'] is not None else float('nan'):.3f} | MCS {r['mcs'].get(X + '+E', 0):.2f}")
    os.makedirs(RES, exist_ok=True); json.dump(allr, open(f'{RES}/summary.json', 'w'), indent=1, default=float)

"""Tables for the Phase-1 experiments (res/<data>_p1): accuracy in MW, DM tests, MCS, day types and 1-7 day horizons."""
import sys, os, json, glob, numpy as np
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import post
from post import DS_, dm_test, mcs
from exp import Task
RES = post.RES
MODELS = ['FLOATX', 'FLOAT', 'FARX', 'FARX14', 'FAR', 'LGBM', 'LGBMraw', 'TiDE', 'TimeMixer', 'iTransformer', 'SegRNN', 'TimeXer', 'CycleNet',
          'DLinear', 'PatchTST', 'SparseTSF', 'SeasonalNaive', 'Persistence']


class P1(DS_):
    def get(self, tag):
        fn = f'{RES}/{self.d["name"]}_p1/pred_{tag}.npy'
        if not os.path.exists(fn): return None
        pz = np.load(fn); return pz, pz * self.sd[self.P[:, 0], None] + self.mu[self.P[:, 0], None]

    def mget(self, tag):
        fn = f'{RES}/{self.d["name"]}_p1/mpred_{tag}.npy'
        return np.load(fn) if os.path.exists(fn) else None


def daytypes(name):
    t = Task(name); tr, va, te = t.split; c = {k: v.numpy() for k, v in t.cal.items()}; dd = np.arange(tr + va, tr + va + te)
    eid = c['spec'][dd] > 0; hol = (c['hol'][dd] > 0) & ~eid; ram = (c['ram'][dd] > 0) & ~eid & ~hol
    return {'regular': ~(eid | hol | ram), 'Ramadan': ram, 'holiday': hol, 'festival': eid}


def table(name, seed=0, ref=None, out=None):
    ds = P1(name); rows = {}; Lse = {}
    found = sorted({os.path.basename(f)[5:-len(f'_s{seed}.npy')] for f in glob.glob(f'{RES}/{name}_p1/pred_*_s{seed}.npy')})
    for mname in found:
        r = ds.get(f'{mname}_s{seed}')
        if r is None: continue
        rows[mname] = ds.metrics(*r); Lse[mname] = ds.daily(*r, 'se'); rows[mname]['ape_d'] = ds.daily(*r, 'ape')
    names = list(rows); ref = ref or min(names, key=lambda k: rows[k]['mape'])
    pv = mcs(np.stack([Lse[k] for k in names], 1)); dt = {k: v for k, v in daytypes(name).items() if v.sum() > 0}
    print(f'\n=== {name} (seed {seed}); reference for DM: {ref}')
    print(f"{'model':14s} {'MAPE':>6s} {'RMSE':>7s} {'MAE':>7s} {'DM p':>7s} {'MCS':>5s} | " + ' '.join(f'{k:>8s}' for k in dt))
    for k in sorted(names, key=lambda k: rows[k]['mape']):
        p = '-' if k == ref else f'{dm_test(Lse[k], Lse[ref])[1]:.3f}'
        print(f"{k:14s} {rows[k]['mape']:6.2f} {rows[k]['rmse']:7.1f} {rows[k]['mae']:7.1f} {p:>7s} {pv[names.index(k)]:5.2f} | " +
              ' '.join(f"{rows[k]['ape_d'][v].mean():8.2f}" for v in dt.values()))
    gains = [b for b in names if b + '+G' in names]
    if gains:
        print('\nplug-in gain (calendar head -> calendar-gated FARX hybrid)')
        for b in sorted(gains, key=lambda b: rows[b + '+G']['mape']):
            g = b + '+G'; d = dm_test(Lse[g], Lse[b])
            print(f"{b:13s} {rows[b]['mape']:5.2f} -> {rows[g]['mape']:5.2f} ({(rows[g]['mape'] / rows[b]['mape'] - 1) * 100:+5.1f}%)  RMSE {rows[b]['rmse']:6.1f} -> {rows[g]['rmse']:6.1f}  DM p {d[1]:.3f}  | " +
                  ' '.join(f"{k} {rows[b]['ape_d'][v].mean():.2f}->{rows[g]['ape_d'][v].mean():.2f}" for k, v in dt.items()))
    # multi-day
    t = Task(name); tr, va, te = t.split; N = t.Z.shape[1]; H = 7
    o = np.arange(tr + va, N - H + 1); print('\nMAPE by horizon (days ahead 1..7), mean')
    mh = {}
    for k in names:
        mp = ds.mget(f'{k}_s{seed}')
        if mp is None: continue
        s = ds.sd[0]; mu = ds.mu[0]; P = mp[:, :, :] * s + mu
        Y = np.stack([t.Z[0, o + h].numpy() for h in range(H)], 1) * s + mu
        mh[k] = (np.abs(P - Y) / Y).mean((0, 2)) * 100
    for k in sorted(mh, key=lambda k: mh[k].mean()):
        print(f"{k:14s} " + ' '.join(f'{v:5.2f}' for v in mh[k]) + f'  | {mh[k].mean():5.2f}')
    if out:
        json.dump({k: {kk: vv for kk, vv in rows[k].items() if kk != 'ape_d'} | {'h': mh.get(k, np.zeros(1)).tolist()} for k in rows},
                  open(out, 'w'), indent=1, default=float)
    return rows, mh


if __name__ == '__main__':
    for nm in sys.argv[1:] or ['EJ']: table(nm, out=f'{RES}/p1_{nm}.json')

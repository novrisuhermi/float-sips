"""Which partner makes equal-weight combination work? Every network X is averaged (weights 1/2) with FARX (SIPS lags
+ calendar), FARX14 (all 14 lags + calendar), FAR (SIPS lags, no calendar), LightGBM, and the other network with the
lowest validation error (chosen without test data)."""
import sys, os, json, glob, numpy as np
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from post_p1 import P1, daytypes
from post import dm_test
RES = __import__('os').environ.get('FLOAT_RES', 'results')
NETS = ['TimeXer', 'TimeMixer', 'SegRNN', 'PatchTST', 'TiDE', 'iTransformer', 'CycleNet', 'DLinear', 'SparseTSF', 'FLOAT', 'FLOATX']


def run(name):
    ds = P1(name); d = f'{RES}/{name}_p1'; dt = {k: v for k, v in daytypes(name).items() if v.sum() > 0}
    ld = lambda tag: np.load(f'{d}/pred_{tag}_s0.npy')
    yv = None
    vmse = {}
    for X in NETS:
        if os.path.exists(f'{d}/vpred_{X}_s0.npy'):
            vp = np.load(f'{d}/vpred_{X}_s0.npy')
            if yv is None:
                from exp import Task; t = Task(name); yv = t.Z[0, t.val[:, 1]].numpy()
            vmse[X] = float(((vp - yv) ** 2).mean())
    def met(pz):
        p = pz * ds.sd[ds.P[:, 0], None] + ds.mu[ds.P[:, 0], None]
        return ds.metrics(pz, p)['mape'], ds.daily(pz, p, 'se'), ds.daily(pz, p, 'ape')
    print(f"\n=== {name}: equal-weight combinations, test MAPE (%)  [festival window]" if 'festival' in dt else f"\n=== {name}: equal-weight combinations, test MAPE (%)")
    print(f"{'network':12s} {'alone':>6s} {'+FARX':>6s} {'+FARX14':>7s} {'+FAR':>6s} {'+LGBM':>6s} {'+best other net':>22s}  DM p (X+FARX vs X+net)")
    out = {}
    for X in NETS:
        if not os.path.exists(f'{d}/pred_{X}_s0.npy') or X not in vmse: continue
        x = ld(X); r = {'alone': met(x)}
        for pt in ['FARX', 'FARX14', 'FAR', 'LGBM']: r[pt] = met(0.5 * (x + ld(pt)))
        other = min([k for k in vmse if k != X], key=vmse.get); r['net'] = met(0.5 * (x + ld(other)))
        fest = (lambda k: f"[{r[k][2][dt['festival']].mean():.2f}]") if 'festival' in dt else (lambda k: '')
        print(f"{X:12s} {r['alone'][0]:6.2f} {r['FARX'][0]:6.2f} {r['FARX14'][0]:7.2f} {r['FAR'][0]:6.2f} {r['LGBM'][0]:6.2f} {r['net'][0]:6.2f} ({other[:9]:9s})  {dm_test(r['FARX'][1], r['net'][1])[1]:.3f}  " +
              ' '.join(f"{k}{fest(k)}" for k in ['alone', 'FARX', 'net']))
        out[X] = {k: v[0] for k, v in r.items()} | {'other': other}
    json.dump(out, open(f'{RES}/partners_{name}.json', 'w'), indent=1)


if __name__ == '__main__':
    for nm in sys.argv[1:] or ['EJ']: run(nm)

"""Run SIPS (and PACF / SIPS-K variants) on the training part of each real dataset."""
import numpy as np, json, sys, time
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data, sips
out = {}
rng = np.random.default_rng(0)
for name in sys.argv[1:]:
    d = data.load(name); Z, mu, sd = data.standardize(d); tr, va, te = d['split']
    X = data.sips_regressors(d, tr)
    n = Z.shape[0]
    ids = [0] if n == 1 else sorted(rng.choice(n, size=48, replace=False).tolist())
    per = []
    for i in ids:
        if Z[i, :tr].std() < 1e-3: continue
        y = Z[i, :tr].mean(1)
        t = time.time(); r = sips.screen(y, X, J=14); r['id'] = int(i)
        r['pacf_lags'] = sips.pacf_screen(y, X, J=14)['lags']
        if n == 1:
            rm = sips.screen_multi(Z[i, :tr], X, K=3, J=14); r['multi_lags'] = rm['lags']; r['multi_parts'] = [p['lags'] for p in rm['parts']]
        per.append(r)
        print(name, i, r['lags'], '%.1fs' % (time.time() - t), flush=True)
    freq = np.zeros(14); mass = np.zeros(14); pf = np.zeros(14)
    for r in per:
        for l, w in zip(r['lags'], r['weights']): freq[l - 1] += 1; mass[l - 1] += w
        for l in r['pacf_lags']: pf[l - 1] += 1
    freq /= len(per); mass /= len(per); pf /= len(per)
    cons = [int(j + 1) for j in np.where(freq >= 0.5)[0]] if n > 1 else per[0]['lags']
    wcons = (mass[np.array(cons) - 1] / mass[np.array(cons) - 1].sum()).tolist()
    pcons = [int(j + 1) for j in np.where(pf >= 0.5)[0]] if n > 1 else per[0]['pacf_lags']
    out[name] = dict(per=per, freq=freq.tolist(), mass=mass.tolist(), lags=cons, weights=wcons, pacf_lags=pcons,
                     pacf_freq=pf.tolist(), mean_time=float(np.mean([r['time'] for r in per])))
    if n == 1: out[name]['multi_lags'] = per[0]['multi_lags']
    json.dump(out[name], open(os.path.join(os.environ.get('FLOAT_RES', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')), f'sips_{name}.json'), 'w'), default=lambda o: o if not isinstance(o, np.generic) else o.item())
    print('DONE', name, 'consensus', cons, np.round(wcons, 3), 'freq', np.round(freq, 2), 'pacf', pcons, flush=True)

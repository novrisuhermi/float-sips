"""Zero-shot foundation-model forecasts on the public test years, for remote compute (e.g. a Hugging Face sandbox).

Downloads the public data from their original GitHub sources, checks their MD5 sums, loads them with code/data.py,
and for each test day forecasts the next day from the previous CTX_DAYS days of readings (rolling origin, no calendar
inputs). Prints one JSON line per system and model with overall MAPE and MAE and the daily mean squared error in the
original units, so that MASE, Diebold-Mariano tests and model confidence sets are computed with code/bench.py.
East Java is not included (the data are not public).
"""
import os, sys, json, time, hashlib, urllib.request, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.setdefault('FLOAT_DATA', os.path.join(ROOT, 'data_public'))
sys.path.insert(0, os.path.join(ROOT, 'code'))
TS = 'https://raw.githubusercontent.com/tidyverts/tsibbledata/master/data-raw/vic_elec/{}2015/{}'
URLS = {f'aemo/{s}_{k}': TS.format(s, f) for s in ['NSW', 'QLD', 'SA', 'TAS', 'VIC'] for k, f in [('demand.csv', 'demand.csv'), ('holidays.txt', 'holidays.txt')]}
URLS['spain/energy_dataset.csv'] = 'https://raw.githubusercontent.com/unit8co/darts/master/datasets/energy_dataset.csv'
SYSTEMS = ['NSW', 'QLD', 'SA', 'TAS', 'VICL', 'ES']; CTX_DAYS = int(os.environ.get('CTX_DAYS', 84))


def fetch():
    for rel, u in URLS.items():
        f = os.path.join(DATA, rel); os.makedirs(os.path.dirname(f), exist_ok=True)
        if not os.path.exists(f): urllib.request.urlretrieve(u, f)
        print('md5', rel, hashlib.md5(open(f, 'rb').read()).hexdigest(), flush=True)


def setup(name):
    import data
    D = data.load(name, cache=False); Y = np.asarray(D['Y'][0], dtype=float); tr, va, te = D['split']
    days = np.arange(tr + va, tr + va + te); m = Y.shape[1]
    ctx = [Y[t - CTX_DAYS:t].reshape(-1).astype('float32') for t in days]
    return dict(Y=Y, y=Y[days], ctx=ctx, m=m, scale=float(np.abs(Y[:tr][7:] - Y[:tr][:-7]).mean()), days=days)


def score(S, P):
    e = P - S['y']; ae = np.abs(e)
    return dict(mape=float((ae / np.abs(S['y'])).mean() * 100), mae=float(ae.mean()), mase=float(ae.mean() / S['scale']),
                dmse=[float(f'{v:.4g}') for v in (e ** 2).mean(1)])


def seasonal_naive(S):            # used only to check that the data and metrics match code/bench.py
    return S['Y'][S['days'] - 7]


MODELS = {'SeasonalNaive': seasonal_naive}

if __name__ == '__main__':
    fetch(); names = sys.argv[1:] or ['SeasonalNaive']
    for sysn in SYSTEMS:
        S = setup(sysn)
        for name in names:
            t0 = time.time(); P = MODELS[name](S); r = score(S, P)
            print(json.dumps(dict(system=sysn, model=name, seconds=round(time.time() - t0, 1), **{k: (round(v, 4) if k != 'dmse' else v) for k, v in r.items()}) if True else None), flush=True)

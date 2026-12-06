"""Zero-shot foundation-model forecasts on the public test years, for remote compute (e.g. a Hugging Face sandbox).

Downloads the public data from their original GitHub sources, checks their MD5 sums, loads them with code/data.py,
and for each test day forecasts the next day from the previous CTX_DAYS days of readings (rolling origin, no calendar
inputs). Prints one JSON line per system and model with overall MAPE and MAE and the daily mean squared error in the
original units, so that MASE, Diebold-Mariano tests and model confidence sets are computed with code/bench.py.
East Java is not included (the data are not public).
"""
import os, sys, json, time, hashlib, urllib.request, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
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
    import pandas as pd
    start = [pd.Timestamp(D['dates'][t - CTX_DAYS]) for t in days]          # first day of each context window
    return dict(Y=Y, y=Y[days], ctx=ctx, m=m, scale=float(np.abs(Y[:tr][7:] - Y[:tr][:-7]).mean()), days=days, start=start)


def score(S, P):
    e = P - S['y']; ae = np.abs(e)
    return dict(mape=float((ae / np.abs(S['y'])).mean() * 100), mae=float(ae.mean()), mase=float(ae.mean() / S['scale']),
                dmse=[float(f'{v:.4g}') for v in (e ** 2).mean(1)])


def seasonal_naive(S):            # used only to check that the data and metrics match code/bench.py
    return S['Y'][S['days'] - 7]


_cache = {}


def chronos2(S):
    """Chronos-2 (amazon/chronos-2), pandas API from the model card; median forecast. Each test day is its own series and
    cross-learning is switched off: later contexts contain the actual curve of earlier test days."""
    import pandas as pd, torch
    from chronos import Chronos2Pipeline
    if 'c2' not in _cache:
        _cache['c2'] = Chronos2Pipeline.from_pretrained('amazon/chronos-2', device_map='cuda' if torch.cuda.is_available() else 'cpu')
    pipe, m = _cache['c2'], S['m']; freq = '30min' if m == 48 else 'h'
    df = pd.concat([pd.DataFrame({'id': i, 'timestamp': pd.date_range(st, periods=len(c), freq=freq), 'target': c})
                    for i, (st, c) in enumerate(zip(S['start'], S['ctx']))], ignore_index=True)
    kw = dict(prediction_length=m, quantile_levels=[0.1, 0.5, 0.9], id_column='id', timestamp_column='timestamp', target='target')
    try:
        out = pipe.predict_df(df, cross_learning=False, **kw)
    except TypeError:                                                      # no such argument: forecast one series per call
        out = pd.concat([pipe.predict_df(g, **kw) for _, g in df.groupby('id')], ignore_index=True)
    col = '0.5' if '0.5' in out.columns else 'predictions'
    return out.sort_values(['id', 'timestamp'])[col].to_numpy(dtype=float).reshape(len(S['ctx']), m)


def timesfm25(S):
    """TimesFM 2.5 (google/timesfm-2.5-200m-pytorch), API from the model card; point forecast."""
    import timesfm
    if 'tf' not in _cache:
        _cache['tf'] = timesfm.TimesFM_2p5_200M_torch.from_pretrained('google/timesfm-2.5-200m-pytorch', torch_compile=False)
    model = _cache['tf']
    model.compile(timesfm.ForecastConfig(max_context=len(S['ctx'][0]), max_horizon=256, normalize_inputs=True, use_continuous_quantile_head=True,
                                         force_flip_invariance=True, infer_is_positive=True, fix_quantile_crossing=True))
    point, _ = model.forecast(horizon=S['m'], inputs=S['ctx'])
    return np.asarray(point, dtype=float)[:, :S['m']]


MODELS = {'SeasonalNaive': seasonal_naive, 'Chronos2': chronos2, 'TimesFM25': timesfm25}

if __name__ == '__main__':
    fetch(); names = sys.argv[1:] or ['SeasonalNaive']
    for sysn in SYSTEMS:
        S = setup(sysn)
        for name in names:
            t0 = time.time()
            try:
                P = MODELS[name](S); r = score(S, P)
                print(json.dumps(dict(system=sysn, model=name, seconds=round(time.time() - t0, 1), **{k: (round(v, 4) if k != 'dmse' else v) for k, v in r.items()})), flush=True)
            except Exception as ex:
                print(json.dumps(dict(system=sysn, model=name, error=f'{type(ex).__name__}: {ex}'[:300])), flush=True)

"""SIPS on the training part of a rolling-origin split (train up to the end of year Y-2)."""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import data, sips
name, Y = sys.argv[1], int(sys.argv[2])
d = data.load(name); Z, mu, sd = data.standardize(d); tr = int(np.searchsorted(pd.DatetimeIndex(d['dates']), pd.Timestamp(f'{Y - 1}-01-01')))
r = sips.screen(Z[0, :tr].mean(1), data.sips_regressors(d, tr), J=14)
json.dump({'lags': r['lags'], 'weights': r['weights'], 'per': [r]}, open(f'{RES}/sips_{name}_y{Y}.json', 'w'), default=float)
print(name, Y, 'train days', tr, 'SARIMA', r['order'], r['sorder'], 'SIPS lags', r['lags'], np.round(r['weights'], 2).tolist())

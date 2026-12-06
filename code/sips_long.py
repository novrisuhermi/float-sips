"""SIPS-L: screening of long-range and calendar-mapped lags from the residuals of the SIPS weekly regression-SARIMA.
For candidate maps d -> d - L(d) (fixed L, or the Hijri map with L(d) = 354/355 aligned at Eid al-Fitr), the residual
autocorrelation r_L is tested with the Bartlett approximation sqrt(n_L) r_L ~ N(0,1); Benjamini-Hochberg at q = 0.05."""
import sys, json, numpy as np, pandas as pd, warnings
from scipy import stats
from statsmodels.tsa.statespace.sarimax import SARIMAX
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data, sips
warnings.filterwarnings('ignore')
RES = os.environ.get('FLOAT_RES', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results'))


def screen_long(name, Y=None, q=0.05):
    d = data.load(name); Z, mu, sd = data.standardize(d); dates = pd.DatetimeIndex(d['dates'])
    tr = d['split'][0] if not Y or Y == 2024 else int(np.searchsorted(dates, pd.Timestamp(f'{Y - 1}-01-01')))
    sp = json.load(open(f"{RES}/sips_{name}{'' if not Y or Y == 2024 else f'_y{Y}'}.json"))['per'][0]
    y = Z[0, :tr].mean(1); X = data.sips_regressors(d, tr)
    o, so = tuple(sp['order']), tuple(sp['sorder'])
    res = SARIMAX(y, exog=X, order=o, seasonal_order=so if len(so) == 4 else (*so, 7), trend='n').fit(disp=False)
    e = res.resid[30:]; off = 30; n = len(e)
    maps = {f'{L}': np.full(tr, L) for L in (357, 364, 365, 371, 728)}
    if name == 'EJ':
        import exp2, torch
        class T: pass
        t = T(); t.dates = dates; maps['Hijri'] = exp2.aligned_lag(t).numpy()[:tr]
    out = {}
    for k, Lm in maps.items():
        idx = np.arange(off, tr); j = idx - Lm[idx]; ok = j >= off
        a, b = e[idx[ok] - off], e[j[ok] - off]
        r = float(np.corrcoef(a, b)[0, 1]) if ok.sum() > 10 else 0.0; nL = int(ok.sum())
        out[k] = dict(r=r, n=nL, p=float(2 * stats.norm.sf(abs(r) * np.sqrt(max(nL, 1)))))
    sig = sips.bh(np.array([v['p'] for v in out.values()]), q)
    for (k, v), s in zip(out.items(), sig): v['selected'] = bool(s)
    print(f"{name} test {Y or 2024}: weekly model {o}{so}, residuals n={n}; " + '  '.join(f"{k}: r={v['r']:+.3f} (n={v['n']}, p={v['p']:.3g}){' *' if v['selected'] else ''}" for k, v in out.items()))
    return out


if __name__ == '__main__':
    allr = {}
    for nm, Y in [('EJ', 2024), ('EJ', 2023), ('VIC', None)]:
        allr[f'{nm}_{Y or 2024}'] = screen_long(nm, Y)
    json.dump(allr, open(f'{RES}/sips_long.json', 'w'), indent=1)

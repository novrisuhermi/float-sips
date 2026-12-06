"""Data loading for the FLOAT study.

Each dataset: Y (n_series, n_days, m) daily curves, dates, per-day calendar
(dow, hol, spec = offset category to the dominant annual festival [Eid al-Fitr or Christmas] within +-7 days,
ram = Ramadan flag, doy), chronological split (train, val, test) in days.
"""
import gzip, os, re, json, numpy as np, pandas as pd, holidays

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get('FLOAT_DATA', os.path.join(ROOT, 'data'))
RES = os.environ.get('FLOAT_RES', os.path.join(ROOT, 'results'))
EJ_XLSX = '/mnt/user-data/uploads/BKJP_REAL.xlsx'
FTS = os.environ.get('FLOAT_FTS', os.path.join(ROOT, 'code', 'fts_core.py'))


def _dict_from(src, name):
    i = src.index(name + ' = {'); j = src.index('}', i)
    return {int(k): v for k, v in re.findall(r"(\d{4}):\s*'(\d{4}-\d{2}-\d{2})'", src[i:j])}


def eid_ramadan():
    s = open(FTS).read()
    return _dict_from(s, 'EID'), _dict_from(s, 'RAMADAN')


def _calendar(dates, hol, anchors, ram_int=()):
    anc = pd.DatetimeIndex(pd.to_datetime(anchors)).values.astype('datetime64[D]')
    dd = (dates.values.astype('datetime64[D]')[:, None] - anc[None, :]).astype(int)
    off = dd[np.arange(len(dates)), np.abs(dd).argmin(1)]
    spec = np.where(np.abs(off) <= 7, off + 8, 0)
    ram = np.zeros(len(dates), np.int64)
    for s, e in ram_int:
        ram[(dates >= s) & (dates < e)] = 1
    return dict(dow=dates.day_of_week.values.astype(np.int64), hol=np.asarray(hol).astype(np.int64),
                spec=spec.astype(np.int64), ram=ram, doy=(dates.day_of_year.values - 1) / 365.25)


def _xmas(dates):
    return [f'{y}-12-25' for y in range(dates[0].year - 1, dates[-1].year + 2)]


def _pubhol(dates, country, subdiv=None):
    cal = holidays.country_holidays(country, subdiv=subdiv, years=range(dates[0].year, dates[-1].year + 1))
    return np.array([d.date() in cal for d in dates], dtype=np.int64)


def load_ej():
    """Half-hourly load of the East Java (Indonesia) system, PLN, 2020-01-01 .. 2025-01-06 (confidential)."""
    df = pd.read_excel(EJ_XLSX, engine='openpyxl').sort_values(['Tanggal', 'Waktu'])
    dates = pd.DatetimeIndex(sorted(df['Tanggal'].unique()))
    Y = df['Y'].values.reshape(len(dates), 48)[None].astype(np.float32)
    g = df.groupby('Tanggal')
    hol = ((g['LN'].max() + g['LNADJ'].max()) > 0).reindex(dates).values.astype(np.int64)
    eid, ram = eid_ramadan()
    cal = _calendar(dates, hol, [eid[y] for y in sorted(eid)],
                    [(pd.Timestamp(ram[y]), pd.Timestamp(eid[y])) for y in sorted(eid) if y in ram])
    tr = int((dates < '2023-01-01').sum()); va = int(((dates >= '2023-01-01') & (dates < '2024-01-01')).sum())
    return dict(name='EJ', Y=Y, dates=dates, cal=cal, m=48, split=(tr, va, len(dates) - tr - va))


def load_vic():
    """Half-hourly demand, Victoria (AU), 2012-2014 (tsibbledata::vic_elec); local clock, DST days repaired."""
    import pyreadr
    df = pyreadr.read_r(os.path.join(DATA, 'vic_elec.rda'))['vic_elec']
    df['Date'] = pd.to_datetime(df['Date'])
    days = []
    for d, g in df.groupby('Date', sort=True):
        x = g['Demand'].values.astype(float)
        if len(x) == 50:
            x = np.r_[x[:4], 0.5 * (x[4:6] + x[6:8]), x[8:]]
        elif len(x) == 46:
            x = np.r_[x[:4], x[3] + (x[4] - x[3]) * np.array([1, 2]) / 3, x[4:]]
        days.append(x)
    Y = np.stack(days)[None].astype(np.float32)
    dates = pd.DatetimeIndex(sorted(df['Date'].unique()))
    hflag = df.groupby('Date')['Holiday'].max().reindex(dates).values.astype(np.int64)
    cal = _calendar(dates, np.maximum(_pubhol(dates, 'AU', 'VIC'), hflag), _xmas(dates))
    tr = int((dates < '2013-09-01').sum()); va = int(((dates >= '2013-09-01') & (dates < '2014-01-01')).sum())
    return dict(name='VIC', Y=Y, dates=dates, cal=cal, m=48, split=(tr, va, len(dates) - tr - va))


def load_ecl():
    with gzip.open(os.path.join(DATA, 'electricity.txt.gz'), 'rt') as f:
        X = np.loadtxt(f, delimiter=',', dtype=np.float32)
    nd = X.shape[0] // 24
    Y = X[:nd * 24].T.reshape(X.shape[1], nd, 24)
    dates = pd.date_range('2012-01-01', periods=nd, freq='D')
    cal = _calendar(dates, _pubhol(dates, 'PT'), _xmas(dates))
    tr = int((dates < '2013-09-01').sum()); va = int(((dates >= '2013-09-01') & (dates < '2014-01-01')).sum())
    return dict(name='ECL', Y=Y, dates=dates, cal=cal, m=24, split=(tr, va, nd - tr - va))


def load_eclp():
    """Random panel of ECL clients (the clients drawn for lag screening)."""
    d = load('ECL'); ids = json.load(open(os.path.join(RES, 'sips_ECLp.json')))['ids']
    d = dict(d); d['Y'] = d['Y'][ids]; d['name'] = 'ECLp'; d['ids'] = ids
    return d


def load_es():
    """Spain, hourly total load 2015-2018 (ENTSO-E via the darts repository), local time; DST days repaired."""
    df = pd.read_csv(os.path.join(DATA, 'spain', 'energy_dataset.csv'), usecols=['time', 'total load actual'])
    t = pd.to_datetime(df['time'], utc=True).dt.tz_convert('Europe/Madrid')
    s = pd.Series(df['total load actual'].values, index=t).interpolate(limit_direction='both')
    loc = s.index.tz_localize(None)
    g = pd.DataFrame({'y': s.values, 'date': loc.normalize(), 'hour': loc.hour}).groupby(['date', 'hour'])['y'].mean().unstack()
    g = g.reindex(columns=range(24)).interpolate(axis=1, limit_direction='both')
    dates = pd.DatetimeIndex(g.index); Y = g.values[None].astype(np.float32)
    cal = _calendar(dates, _pubhol(dates, 'ES'), _xmas(dates))
    tr = int(np.searchsorted(dates, pd.Timestamp('2017-01-01'))); va = int(np.searchsorted(dates, pd.Timestamp('2018-01-01'))) - tr
    return dict(name='ES', Y=Y, dates=dates, cal=cal, m=24, split=(tr, va, len(dates) - tr - va))


def load_aemo(state, name):
    """AEMO half-hourly demand (NEM time, 48 periods a day) from the tsibbledata repository, 2007-2014."""
    dm = pd.read_csv(os.path.join(DATA, 'aemo', f'{state}_demand.csv'))
    dm['date'] = pd.Timestamp('1899-12-30') + pd.to_timedelta(dm['Date'].astype(int), unit='D')
    dm['y'] = dm['OperationalLessIndustrial'] + dm['Industrial']
    g = dm.pivot_table(index='date', columns='Period', values='y', aggfunc='mean').reindex(columns=range(1, 49))
    g = g.reindex(pd.date_range('2007-01-01', '2014-12-31')).interpolate(axis=1, limit_direction='both').interpolate(axis=0, limit_direction='both')
    dates = pd.DatetimeIndex(g.index); Y = g.values[None].astype(np.float32)
    hd = pd.to_datetime(pd.read_csv(os.path.join(DATA, 'aemo', f'{state}_holidays.txt'), header=None)[0], dayfirst=True)
    hol = np.isin(dates.values.astype('datetime64[D]'), hd.values.astype('datetime64[D]')).astype(np.int64)
    tr = int(np.searchsorted(dates, pd.Timestamp('2013-01-01'))); va = int(np.searchsorted(dates, pd.Timestamp('2014-01-01'))) - tr
    return dict(name=name, Y=Y, dates=dates, cal=_calendar(dates, hol, _xmas(dates)), m=48, split=(tr, va, len(dates) - tr - va))


LOADERS = dict(EJ=load_ej, VIC=load_vic, ECL=load_ecl, ECLp=load_eclp, ES=load_es, NSW=lambda: load_aemo('NSW', 'NSW'), QLD=lambda: load_aemo('QLD', 'QLD'),
               SA=lambda: load_aemo('SA', 'SA'), TAS=lambda: load_aemo('TAS', 'TAS'), VICL=lambda: load_aemo('VIC', 'VICL'))


def load(name, cache=True):
    fn = os.path.join(DATA, f'{name}.npz')
    if cache and os.path.exists(fn):
        return np.load(fn, allow_pickle=True)['d'].item()
    d = LOADERS[name]()
    np.savez(fn, d=np.array(d, dtype=object))
    return d


def standardize(d):
    tr = d['split'][0]; n = d['Y'].shape[0]
    mu = d['Y'][:, :tr].reshape(n, -1).mean(1); sd = d['Y'][:, :tr].reshape(n, -1).std(1) + 1e-6
    return ((d['Y'] - mu[:, None, None]) / sd[:, None, None]).astype(np.float32), mu, sd


def sips_regressors(d, tr):
    c = d['cal']
    X = np.c_[c['hol'][:tr], (c['spec'][:tr] > 0), c['ram'][:tr], np.eye(7)[c['dow'][:tr]][:, 1:]].astype(float)
    return X[:, X.std(0) > 0]


def _from(d, start, name):
    """Same series with a shorter history: drop the days before `start` (training years shrink, validation and test unchanged)."""
    i = int(np.searchsorted(np.asarray(d['dates'], dtype='datetime64[ns]'), np.datetime64(start, 'ns')))
    tr, va, te = d['split']
    return dict(name=name, Y=d['Y'][:, i:], dates=d['dates'][i:], cal={k: np.asarray(v)[i:] for k, v in d['cal'].items()}, m=d['m'], split=(tr - i, va, te))


for _s, _k in [('NSW', 'NSW'), ('QLD', 'QLD'), ('SA', 'SA'), ('TAS', 'TAS'), ('VIC', 'VICL')]:
    LOADERS[_k + '2y'] = (lambda s=_s, k=_k: _from(load_aemo(s, k + '2y'), '2011-01-01', k + '2y'))

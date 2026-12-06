"""Post-processing: metrics, DM tests, model confidence sets, LaTeX tables, figures and a text summary."""
import os, sys, json, glob, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans'], 'font.size': 8, 'axes.titlesize': 8,
                     'axes.labelsize': 8, 'legend.fontsize': 7, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'pdf.fonttype': 42})
RES = os.environ.get('FLOAT_RES', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')); OUT = os.environ.get('FLOAT_OUT', '.')
BASE = ['Persistence', 'SeasonalNaive', 'FAR', 'DLinear', 'SparseTSF', 'CycleNet', 'TiDE', 'SegRNN', 'TimeMixer',
        'PatchTST', 'iTransformer', 'TimeXer', 'FLOAT']
LABEL = {'SeasonalNaive': 'Seasonal naive', 'FAR': 'FAR (SIPS lags)', 'FLOAT': 'FLOAT (ours)'}
DS = ['EJ', 'VIC']
DSNAME = {'EJ': 'East Java', 'VIC': 'Victoria', 'ECLp': 'ECL panel'}
summary = {}


def tagname(model, variant='base', seed=0):
    if model == 'FLOAT' and variant == 'base': variant = 'sips'
    if model == 'FAR' and variant == 'base': variant = 'sips'
    return f'{model}_{variant}_s{seed}'


class DS_:
    def __init__(self, name):
        d = data.load(name); Z, mu, sd = data.standardize(d)
        tr, va, te = d['split']; n, N, m = Z.shape
        self.d, self.Z, self.mu, self.sd, self.m, self.n = d, Z, mu, sd, m, n
        ii, dd = np.meshgrid(np.arange(n), np.arange(tr + va, N), indexing='ij')
        self.P = np.c_[ii.ravel(), dd.ravel()]; self.T = N - tr - va; self.days = np.arange(tr + va, N)
        self.yz = Z[self.P[:, 0], self.P[:, 1]]
        self.y = self.yz * sd[self.P[:, 0], None] + mu[self.P[:, 0], None]

    def get(self, tag):
        fn = f'{RES}/{self.d["name"]}/pred_{tag}.npy'
        if not os.path.exists(fn): return None
        pz = np.load(fn); return pz, pz * self.sd[self.P[:, 0], None] + self.mu[self.P[:, 0], None]

    def metrics(self, pz, p):
        e = p - self.y; ez = pz - self.yz
        out = dict(mse_z=float((ez ** 2).mean()), mae_z=float(np.abs(ez).mean()),
                   rmse=float(np.sqrt((e ** 2).mean())), mae=float(np.abs(e).mean()),
                   wape=float(np.abs(e).sum() / np.abs(self.y).sum() * 100))
        with np.errstate(divide='ignore', invalid='ignore'):
            ape = np.abs(e) / np.abs(self.y)
        out['mape'] = float(np.nanmean(np.where(np.isfinite(ape), ape, np.nan)) * 100)
        return out

    def daily(self, pz, p, kind):
        """Daily loss series (averaged over series and time points): length T."""
        if kind == 'ape': L = np.abs(p - self.y) / np.maximum(np.abs(self.y), 1e-9) * 100
        elif kind == 'se': L = (pz - self.yz) ** 2
        else: L = np.abs(pz - self.yz)
        return L.mean(1).reshape(self.n, self.T).mean(0)


def dm_test(l1, l2, lag=None):
    d = l1 - l2; T = len(d); lag = lag or int(np.floor(T ** (1 / 3)))
    dc = d - d.mean(); g = [dc @ dc / T] + [dc[k:] @ dc[:-k] / T for k in range(1, lag + 1)]
    lrv = g[0] + 2 * sum((1 - k / (lag + 1)) * g[k] for k in range(1, lag + 1))
    stat = d.mean() / np.sqrt(max(lrv, 1e-18) / T) * np.sqrt((T - 1) / T)
    return float(stat), float(2 * stats.t.sf(abs(stat), T - 1))


def mcs(L, alpha=0.10, B=2000, block=7, seed=0):
    """Model confidence set with the range statistic T_R (Hansen, Lunde and Nason, 2011)."""
    rng = np.random.default_rng(seed); T, M = L.shape
    nb = int(np.ceil(T / block))
    idx = np.array([np.concatenate([np.arange(s, s + block) % T for s in rng.integers(0, T, nb)])[:T] for _ in range(B)])
    boot_means = L[idx].mean(1)                       # (B, M)
    means = L.mean(0)
    alive = list(range(M)); pv = np.ones(M); pmax = 0.0
    while len(alive) > 1:
        a = np.array(alive)
        d = means[a][:, None] - means[a][None, :]                       # d_ij
        db = boot_means[:, a][:, :, None] - boot_means[:, a][:, None, :]
        var = ((db - d) ** 2).mean(0) + np.eye(len(a))
        t = d / np.sqrt(var)
        TR = np.abs(t).max(); TRb = (np.abs(db - d) / np.sqrt(var)).max((1, 2))
        p = float((TRb >= TR).mean()); pmax = max(pmax, p)
        worst = alive[int(np.argmax(t.max(1)))]; pv[worst] = pmax
        alive.remove(worst)
    pv[alive[0]] = 1.0
    return pv


def fmt(v, best, second, nd=2):
    s = f'{v:.{nd}f}'
    return r'\textbf{' + s + '}' if v == best else (r'\underline{' + s + '}' if v == second else s)


def main_table():
    rows, allres = [], {}
    for ds in DS:
        if not os.path.exists(f'{RES}/{ds}'): continue
        D = DS_(ds); res = {}
        for mdl in BASE:
            g = D.get(tagname(mdl))
            if g is None: continue
            pz, p = g; r = D.metrics(pz, p)
            info = json.load(open(f'{RES}/{ds}/info_{tagname(mdl)}.json'))
            r.update(params=info.get('n_params', 0), train=info.get('train_time', 0), infer=info.get('infer_time', 0))
            for k in ['ape', 'se', 'ae']: r['d_' + k] = D.daily(pz, p, k)
            res[mdl] = r
        if 'FLOAT' in res:
            for mdl in res:
                if mdl == 'FLOAT': continue
                res[mdl]['dm_se'] = dm_test(res['FLOAT']['d_se'], res[mdl]['d_se'])
                res[mdl]['dm_ae'] = dm_test(res['FLOAT']['d_ae'], res[mdl]['d_ae'])
        names = list(res)
        if len(names) > 2:
            for k in ['se', 'ae']:
                pv = mcs(np.stack([res[n]['d_' + k] for n in names], 1))
                for n, v in zip(names, pv): res[n]['mcs_' + k] = float(v)
        allres[ds] = res
        summary[ds] = {n: {k: (v if not isinstance(v, np.ndarray) else None) for k, v in r.items() if not k.startswith('d_')} for n, r in res.items()}
    # LaTeX: EJ & VIC -> MAPE, RMSE, MAE ; ECLp -> MSE_z, MAE_z, WAPE
    cols = []
    for ds in DS:
        if ds not in allres: continue
        cols += [(ds, 'mape', 'MAPE'), (ds, 'rmse', 'RMSE'), (ds, 'mae', 'MAE')] if ds != 'ECLp' else [(ds, 'mse_z', 'MSE'), (ds, 'mae_z', 'MAE'), (ds, 'wape', 'WAPE')]
    lines = []
    for mdl in BASE:
        if not any(mdl in allres[ds] for ds in allres): continue
        cells = [LABEL.get(mdl, mdl)]
        for ds, k, _ in cols:
            r = allres[ds].get(mdl)
            if r is None: cells.append('--'); continue
            vals = sorted({allres[ds][n][k] for n in allres[ds] if n not in ('Persistence',)})
            nd = 3 if k in ('mse_z', 'mae_z') else (2 if k in ('mape', 'wape') else 1)
            s = fmt(round(r[k], nd), round(vals[0], nd), round(vals[1], nd) if len(vals) > 1 else None, nd)
            key = 'mcs_se' if k in ('rmse', 'mse_z') else 'mcs_ae'
            if r.get(key, 0) >= 0.10: s += r'$^{\dagger}$'
            cells.append(s)
        lines.append(' & '.join(cells) + r' \\')
    head = ' & '.join([''] + [r'\multicolumn{3}{c}{' + DSNAME[ds] + '}' for ds in allres]) + r' \\'
    cm = ' '.join([r'\cmidrule(lr){%d-%d}' % (2 + 3 * i, 4 + 3 * i) for i in range(len(allres))])
    sub = ' & '.join(['Model'] + [c[2] for c in cols]) + r' \\'
    tex = (r'\begin{tabular}{l' + 'r' * len(cols) + '}\n\\toprule\n' + head + '\n' + cm + '\n' + sub + '\n\\midrule\n'
           + '\n'.join(lines) + '\n\\bottomrule\n\\end{tabular}\n')
    open(f'{OUT}/tab_main.tex', 'w').write(tex)
    # DM table (p-values, FLOAT vs each)
    L2 = []
    for mdl in BASE:
        if mdl == 'FLOAT': continue
        cells = [LABEL.get(mdl, mdl)]
        for ds in allres:
            r = allres[ds].get(mdl)
            for k in ['dm_se', 'dm_ae']:
                if r is None or k not in r: cells.append('--'); continue
                st, p = r[k]; cells.append(('%.2f' % st) + (' (%.3f)' % p if p >= 0.001 else ' ($<$.001)'))
        L2.append(' & '.join(cells) + r' \\')
    head = ' & '.join([''] + [r'\multicolumn{2}{c}{' + DSNAME[ds] + '}' for ds in allres]) + r' \\'
    cm = ' '.join([r'\cmidrule(lr){%d-%d}' % (2 + 2 * i, 3 + 2 * i) for i in range(len(allres))])
    sub = ' & '.join(['Competitor'] + ['SE', 'AE'] * len(allres)) + r' \\'
    open(f'{OUT}/tab_dm.tex', 'w').write(r'\begin{tabular}{l' + 'r' * 2 * len(allres) + '}\n\\toprule\n' + head + '\n' + cm + '\n' + sub
                                          + '\n\\midrule\n' + '\n'.join(L2) + '\n\\bottomrule\n\\end{tabular}\n')
    # efficiency table
    L3 = []
    for mdl in BASE:
        if mdl in ('Persistence', 'SeasonalNaive'): continue
        cells = [LABEL.get(mdl, mdl)]
        for ds in ['EJ', 'VIC']:
            r = allres.get(ds, {}).get(mdl)
            cells += ['--'] * 3 if r is None else [f"{r['params'] / 1e3:.1f}", f"{r['train']:.0f}", f"{r['infer']:.1f}"]
        L3.append(' & '.join(cells) + r' \\')
    open(f'{OUT}/tab_eff.tex', 'w').write(r'\begin{tabular}{lrrrrrr}' + '\n\\toprule\n & \\multicolumn{3}{c}{East Java} & \\multicolumn{3}{c}{Victoria}\\\\\n'
          r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}' + '\nModel & Par.\\,(k) & Train (s) & Test (s) & Par.\\,(k) & Train (s) & Test (s)\\\\\n\\midrule\n'
          + '\n'.join(L3) + '\n\\bottomrule\n\\end{tabular}\n')
    return allres


def special_days(allres):
    D = DS_('EJ'); c = D.d['cal']; days = D.days
    cat = np.where(c['spec'][days] > 0, 'Eid window', np.where(c['hol'][days] == 1, 'Other holiday',
                   np.where(c['ram'][days] == 1, 'Ramadan', 'Regular')))
    out = {}
    for mdl in BASE:
        g = D.get(tagname(mdl))
        if g is None: continue
        dm = D.daily(*g, 'ape'); out[mdl] = {k: float(dm[cat == k].mean()) for k in ['Regular', 'Ramadan', 'Other holiday', 'Eid window']}
    cnt = {k: int((cat == k).sum()) for k in ['Regular', 'Ramadan', 'Other holiday', 'Eid window']}
    lines = []
    for mdl in out:
        if mdl == 'Persistence': continue
        cells = [LABEL.get(mdl, mdl)]
        for k in cnt:
            col = sorted(out[m][k] for m in out if m != 'Persistence')
            cells.append(fmt(round(out[mdl][k], 2), round(col[0], 2), round(col[1], 2)))
        lines.append(' & '.join(cells) + r' \\')
    head = 'Model & ' + ' & '.join(f'{k} ({v})' for k, v in cnt.items()) + r' \\'
    open(f'{OUT}/tab_special.tex', 'w').write('\\begin{tabular}{lrrrr}\n\\toprule\n' + head + '\n\\midrule\n' + '\n'.join(lines) + '\n\\bottomrule\n\\end{tabular}\n')
    summary['special'] = out; summary['special_n'] = cnt


def ablation():
    D = DS_('EJ'); rows = []
    V = [('sips', 'FLOAT (full model, SIPS lags)'), ('full14', 'All lags 1--14'), ('pacf', 'PACF lags'), ('multi', 'SIPS-K lags'),
         ('noprior', 'w/o SIPS attention prior'), ('nocal', 'w/o calendar embeddings'), ('noattn', 'w/o lag attention (static weights)'),
         ('nofko', 'w/o integral kernels (pointwise)'), ('nolin', 'w/o FAR path'), ('nowarm', 'w/o FAR warm start')]
    out = {}
    for v, lab in V:
        tag = f'FLOAT_{v}_s0'; g = D.get(tag)
        if g is None: continue
        r = D.metrics(*g); info = json.load(open(f'{RES}/EJ/info_{tag}.json'))
        r.update(K=len(info.get('lags', [])), params=info.get('n_params', 0), train=info.get('train_time', 0)); out[v] = r
        rows.append(f"{lab} & {r['K']} & {r['mape']:.2f} & {r['rmse']:.1f} & {r['mae']:.1f} & {r['params'] / 1e3:.1f} & {r['train']:.0f}" + r' \\')
    for tg, lab in [('FAR_sips_s0', 'FAR, SIPS lags (ridge)'), ('FAR_full_s0', 'FAR, lags 1--14 (ridge)')]:
        g = D.get(tg)
        if g is None: continue
        r = D.metrics(*g); info = json.load(open(f'{RES}/EJ/info_{tg}.json')); out[tg] = r
        rows.append(f"{lab} & {len(info.get('lags', []))} & {r['mape']:.2f} & {r['rmse']:.1f} & {r['mae']:.1f} & {info.get('n_params', 0) / 1e3:.1f} & {info.get('train_time', 0):.0f}" + r' \\')
    open(f'{OUT}/tab_ablation.tex', 'w').write('\\begin{tabular}{lrrrrrr}\n\\toprule\nVariant & $K$ & MAPE & RMSE & MAE & Par.\\,(k) & Train (s)\\\\\n\\midrule\n'
                                              + '\n'.join(rows) + '\n\\bottomrule\n\\end{tabular}\n')
    summary['ablation'] = out


def sips_table():
    rows = []; out = {}
    for ds in DS:
        fn = f'{RES}/sips_{ds}.json'
        if not os.path.exists(fn): continue
        s = json.load(open(fn))
        if ds == 'ECLp':
            rows.append(f"{DSNAME[ds]} ({len(s['ids'])} clients) & per client & $\\{{{','.join(map(str, s['lags']))}\\}}$ (consensus) & -- & -- & --" + r' \\')
            out[ds] = s['lags']; continue
        p = s['per'][0]
        o = 'SARIMA$({},{},{})({},{},{})_7$'.format(*p['order'], *p['sorder'])
        rows.append(f"{DSNAME[ds]} & {o} & $\\{{{','.join(map(str, s['lags']))}\\}}$ & $\\{{{','.join(map(str, s.get('multi_lags', [])))}\\}}$ & {len(s['pacf_lags'])} & {p['time']:.1f}" + r' \\')
        out[ds] = dict(lags=s['lags'], w=s['weights'], pacf=s['pacf_lags'], multi=s.get('multi_lags'), order=o, n_avg=p.get('n_avg'), t=p['time'])
    open(f'{OUT}/tab_sips.tex', 'w').write('\\begin{tabular}{llllrr}\n\\toprule\nSystem & Best AICc model & SIPS lags & SIPS-K lags & \\#PACF & Time (s)\\\\\n\\midrule\n'
                                           + '\n'.join(rows) + '\n\\bottomrule\n\\end{tabular}\n')
    summary['sips'] = out


def simulation():
    true = dict(S1=[1, 7, 8], S2=[1, 7], S3=[1, 7, 8, 14]); rows = []; out = {}
    for s in ['S1', 'S2', 'S3']:
        fn = f'{RES}/sim_screen_{s}.jsonl'
        if not os.path.exists(fn): continue
        R = list({json.loads(l)['rep']: json.loads(l) for l in open(fn)}.values())
        for meth in ['SIPS', 'SIPS-K', 'PACF']:
            Rm = [r for r in R if meth in r]
            if not Rm: continue
            met = []
            for r in Rm:
                sel, tr = set(r[meth]), set(true[s])
                met.append((len(sel & tr) / len(tr), len(sel - tr) / (21 - len(tr)), float(sel == tr), len(sel)))
            met = np.array(met); tt = np.mean([r.get('t_' + meth, np.nan) for r in Rm])
            out[(s, meth)] = met.mean(0).tolist() + [len(Rm), tt]
            rows.append(f"{s} & {meth} & {met[:, 0].mean():.2f} & {met[:, 1].mean():.3f} & {met[:, 2].mean():.2f} & {met[:, 3].mean():.1f} & {len(Rm)}" + r' \\')
    open(f'{OUT}/tab_sim_screen.tex', 'w').write('\\begin{tabular}{llrrrrr}\n\\toprule\nDGP & Method & TPR & FPR & Exact & $|\\widehat L|$ & Reps\\\\\n\\midrule\n'
                                                 + '\n'.join(rows) + '\n\\bottomrule\n\\end{tabular}\n')
    rows = []; fo = {}
    for s in ['S1', 'S2', 'S3']:
        fn = f'{RES}/sim_forecast_{s}.jsonl'
        if not os.path.exists(fn): continue
        R = list({json.loads(l)['rep']: json.loads(l) for l in open(fn)}.values())
        keys = [k for k in R[0] if k.startswith('FLOAT[') or k.startswith('FAR[')]
        for k in keys:
            rel = np.array([r[k]['rmse'] / r['bayes_rmse'] for r in R if k in r])
            tt = np.mean([r[k].get('time', np.nan) for r in R if k in r])
            fo[(s, k)] = (rel.mean(), rel.std(), tt, len(rel))
            rows.append(f"{s} & {k.replace('FLOAT[', 'FLOAT, ').replace('FAR[', 'FAR, ').rstrip(']')} & {rel.mean():.3f} ({rel.std():.3f}) & " + ('--' if np.isnan(tt) else f'{tt:.0f}') + f" & {len(rel)}" + r' \\')
    open(f'{OUT}/tab_sim_fc.tex', 'w').write('\\begin{tabular}{llrrr}\n\\toprule\nDGP & Model, lag set & RMSE / Bayes & Time (s) & Reps\\\\\n\\midrule\n'
                                             + '\n'.join(rows) + '\n\\bottomrule\n\\end{tabular}\n')
    summary['sim_screen'] = {f'{k[0]}|{k[1]}': v for k, v in out.items()}; summary['sim_fc'] = {f'{k[0]}|{k[1]}': v for k, v in fo.items()}
    # figure: selection frequency per lag
    fig, axs = plt.subplots(1, 3, figsize=(7.16, 1.9), sharey=True)
    for ax, s in zip(axs, ['S1', 'S2', 'S3']):
        fn = f'{RES}/sim_screen_{s}.jsonl'
        if not os.path.exists(fn): continue
        R = list({json.loads(l)['rep']: json.loads(l) for l in open(fn)}.values())
        for j, (meth, col) in enumerate([('SIPS', '#1f77b4'), ('SIPS-K', '#2ca02c'), ('PACF', '#bbbbbb')]):
            Rm = [r for r in R if meth in r]
            if not Rm: continue
            f = np.zeros(21)
            for r in Rm:
                for l in r[meth]: f[l - 1] += 1 / len(Rm)
            ax.bar(np.arange(1, 22) + (j - 1) * 0.28, f, width=0.28, color=col, label=meth)
        for l in true[s]: ax.axvline(l, color='k', lw=0.6, ls=':')
        ax.set_title(f'{s}: true lags {{{",".join(map(str, true[s]))}}}'); ax.set_xlabel('Lag (days)'); ax.set_xticks([1, 7, 14, 21])
    axs[0].set_ylabel('Selection frequency'); axs[0].legend(frameon=False, loc='upper right')
    fig.tight_layout(); fig.savefig(f'{OUT}/Fig_sim.pdf'); plt.close(fig)


def fig_data():
    D = DS_('EJ'); Y = D.d['Y'][0]; dates = D.d['dates']
    fig = plt.figure(figsize=(7.16, 3.6)); gs = fig.add_gridspec(2, 3, width_ratios=[1.35, 1, 1])
    ax = fig.add_subplot(gs[0, 0]); i0 = np.where(dates == pd.Timestamp('2023-03-06'))[0][0]
    seg = Y[i0:i0 + 14].ravel(); ax.plot(np.arange(len(seg)) / 48, seg / 1e3, lw=0.7, color='#1f4e79')
    ax.set_xlabel('Day (from Mon 6 Mar 2023)'); ax.set_ylabel('Load (GW)'); ax.set_title('(a) East Java, two weeks, half-hourly')
    ax = fig.add_subplot(gs[1, 0]); yr = (dates.year == 2023)
    im = ax.imshow((Y[yr] / 1e3).T, aspect='auto', origin='lower', cmap='viridis', extent=[0, yr.sum(), 0, 24])
    ax.set_xlabel('Day of 2023'); ax.set_ylabel('Hour'); ax.set_title('(b) Daily curves, 2023 (Eid: dark band)')
    plt.colorbar(im, ax=ax, pad=0.01).set_label('GW')
    axv = fig.add_subplot(gs[1, 1]); DV = DS_('VIC'); dv = DV.d['dates']; yv = DV.d['Y'][0].mean(1) / 1e3
    axv.plot(dv, yv, lw=0.5, color='#1f4e79'); axv.set_title('(e) Victoria daily mean'); axv.set_ylabel('GW')
    trv, vav, tev = DV.d['split']; axv.axvspan(dv[trv], dv[trv + vav - 1], color='#f5b041', alpha=0.3, lw=0); axv.axvspan(dv[trv + vav], dv[-1], color='#58d68d', alpha=0.3, lw=0)
    axv.tick_params(axis='x', rotation=30)
    for k, (ds, pos) in enumerate([('EJ', gs[0, 1]), ('VIC', gs[0, 2])]):
        fn = f'{RES}/sips_{ds}.json'
        if not os.path.exists(fn): continue
        s = json.load(open(fn)); ax = fig.add_subplot(pos)
        if ds == 'ECLp':
            f = np.array(s['freq']); ax.bar(np.arange(1, 15), f, color=['#c0392b' if l in s['lags'] else '#bbbbbb' for l in range(1, 15)])
            ax.set_ylabel('Selection freq.'); ax.set_title(f'(e) ECL panel: per-client SIPS')
        else:
            pi = np.array(s['per'][0]['pi']); se = np.array(s['per'][0]['se'])
            ax.bar(np.arange(1, 15), pi, yerr=1.96 * se, color=['#c0392b' if l in s['lags'] else '#bbbbbb' for l in range(1, 15)], error_kw=dict(lw=0.5))
            ax.axhline(0, color='k', lw=0.5); ax.set_ylabel(r'$\bar\pi_j$'); ax.set_title(f'({"c" if ds == "EJ" else "d"}) {DSNAME[ds]}: implied $\\pi$-weights')
        ax.set_xticks([1, 7, 14]); ax.set_xlabel('Lag (days)')
    ax = fig.add_subplot(gs[1, 2]); dm = Y.mean(1) / 1e3
    ax.plot(dates, dm, lw=0.5, color='#1f4e79'); ax.set_title('(f) East Java daily mean'); ax.set_ylabel('GW')
    tr, va, te = D.d['split']; ax.axvspan(dates[tr], dates[tr + va - 1], color='#f5b041', alpha=0.3, lw=0); ax.axvspan(dates[tr + va], dates[-1], color='#58d68d', alpha=0.3, lw=0)
    ax.tick_params(axis='x', rotation=30)
    fig.tight_layout(); fig.savefig(f'{OUT}/Fig_data.pdf'); plt.close(fig)


def fig_interp():
    fn = f'{RES}/EJ/attn_FLOAT_sips_s0.npz'
    if not os.path.exists(fn): return
    z = np.load(fn); A = z['A'].astype(float); G = z['G']; info = json.load(open(f'{RES}/EJ/info_FLOAT_sips_s0.json')); lags = info['lags']
    s = json.load(open(f'{RES}/sips_EJ.json')); w = np.array(s['weights'])
    D = DS_('EJ'); c = D.d['cal']; days = D.days
    surf = np.einsum('th,nkh->nkt', G, A)                       # (n, K, m)
    fig, axs = plt.subplots(1, 3, figsize=(7.16, 2.0), gridspec_kw=dict(width_ratios=[1.3, 1, 1]))
    im = axs[0].imshow(surf.mean(0), aspect='auto', cmap='magma', origin='upper', extent=[0, 24, len(lags) - .5, -.5])
    axs[0].set_yticks(range(len(lags))); axs[0].set_yticklabels([f'lag {l}' for l in lags]); axs[0].set_xlabel('Hour of target day')
    axs[0].set_title(r'(a) Mean lag-attention surface $\mathcal{A}_\ell(t)$'); plt.colorbar(im, ax=axs[0], pad=0.01)
    mean_att = surf.mean((0, 2)); x = np.arange(len(lags))
    axs[1].bar(x - 0.2, w, 0.4, color='#bbbbbb', label='SIPS prior $w_\\ell$'); axs[1].bar(x + 0.2, mean_att, 0.4, color='#1f4e79', label='learned attention')
    axs[1].set_xticks(x); axs[1].set_xticklabels(lags); axs[1].set_xlabel('Lag (days)'); axs[1].legend(frameon=False); axs[1].set_title('(b) Prior vs learned weight')
    prev_sp = (c['hol'][days - 1] == 1) | (c['spec'][days - 1] > 0)
    for k, (msk, lab, col) in enumerate([(~prev_sp, 'day before regular', '#1f4e79'), (prev_sp, 'day before holiday/Eid', '#c0392b')]):
        axs[2].bar(x + (k - 0.5) * 0.4, surf[msk].mean((0, 2)), 0.4, color=col, label=f'{lab} ({msk.sum()})')
    axs[2].set_xticks(x); axs[2].set_xticklabels(lags); axs[2].set_xlabel('Lag (days)'); axs[2].legend(frameon=False, fontsize=6); axs[2].set_title('(c) Attention after special days')
    fig.tight_layout(); fig.savefig(f'{OUT}/Fig_interp.pdf'); plt.close(fig)
    summary['attn'] = dict(lags=lags, prior=w.tolist(), mean=mean_att.tolist(), corr=float(np.corrcoef(w, mean_att)[0, 1]),
                           after_special=surf[prev_sp].mean((0, 2)).tolist(), after_regular=surf[~prev_sp].mean((0, 2)).tolist(),
                           n_special=int(prev_sp.sum()), beta=z['beta'].tolist())


def fig_eid(allres):
    D = DS_('EJ'); dates = D.d['dates']; days = D.days
    sel = np.where((dates[days] >= '2024-04-03') & (dates[days] <= '2024-04-20'))[0]
    if 'FLOAT' not in allres.get('EJ', {}): return
    ranked = sorted([m for m in allres['EJ'] if m not in ('FLOAT', 'Persistence', 'SeasonalNaive')], key=lambda m: allres['EJ'][m]['mape'])[:2]
    fig, ax = plt.subplots(figsize=(7.16, 1.9))
    t = np.arange(len(sel) * 48) / 48
    ax.plot(t, D.y[sel].ravel() / 1e3, color='k', lw=0.9, label='Actual')
    for mdl, col in zip(['FLOAT'] + ranked, ['#c0392b', '#2e86c1', '#7d3c98']):
        ax.plot(t, D.get(tagname(mdl))[1][sel].ravel() / 1e3, color=col, lw=0.7, label=LABEL.get(mdl, mdl))
    eid = np.where(dates[days][sel] == pd.Timestamp('2024-04-10'))[0]
    if len(eid): ax.axvspan(eid[0], eid[0] + 1, color='#f5b041', alpha=0.3, lw=0)
    ax.set_xticks(np.arange(0, len(sel), 2)); ax.set_xticklabels(dates[days][sel][::2].strftime('%d %b'))
    ax.set_ylabel('Load (GW)'); ax.legend(frameon=False, ncol=4, loc='lower left'); ax.set_title('Day-ahead forecasts around Eid al-Fitr 2024 (shaded: Eid day)')
    fig.tight_layout(); fig.savefig(f'{OUT}/Fig_eid.pdf'); plt.close(fig)


def seeds():
    out = {}
    for ds in DS:
        if not os.path.exists(f'{RES}/{ds}'): continue
        D = DS_(ds); out[ds] = {}
        for mdl in BASE:
            vals = []
            for s in range(3):
                g = D.get(tagname(mdl, seed=s))
                if g is not None: r = D.metrics(*g); vals.append((r['mape'], r['rmse'], r['mae']))
            if len(vals) > 1:
                v = np.array(vals); out[ds][mdl] = dict(n=len(vals), mean=v.mean(0).tolist(), sd=v.std(0, ddof=1).tolist())
    summary['seeds'] = out
    rows = []
    for mdl, r in sorted(out.get('EJ', {}).items(), key=lambda kv: kv[1]['mean'][0]):
        rows.append(f"{LABEL.get(mdl, mdl)} & {r['n']} & {r['mean'][0]:.2f} $\\pm$ {r['sd'][0]:.2f} & {r['mean'][1]:.1f} $\\pm$ {r['sd'][1]:.1f} & {r['mean'][2]:.1f} $\\pm$ {r['sd'][2]:.1f}" + r' \\')
    open(f'{OUT}/tab_seeds.tex', 'w').write('\\begin{tabular}{lrrrr}\n\\toprule\nModel & Seeds & MAPE & RMSE & MAE\\\\\n\\midrule\n' + '\n'.join(rows) + '\n\\bottomrule\n\\end{tabular}\n')


def sips_table():
    out = {}; cols = []
    for ds in DS:
        fn = f'{RES}/sips_{ds}.json'
        if not os.path.exists(fn): continue
        s = json.load(open(fn)); p = s['per'][0]
        o = '$({},{},{})({},{},{})_7$'.format(*p['order'], *p['sorder'])
        cols.append((DSNAME[ds], o, s['lags'], s.get('multi_lags', []), len(s['pacf_lags']), p['time']))
        out[ds] = dict(lags=s['lags'], w=s['weights'], pacf=s['pacf_lags'], multi=s.get('multi_lags'), order=o, t=p['time'])
    L = lambda v: '$\\{' + ','.join(map(str, v)) + '\\}$'
    rows = [' & ' + ' & '.join(c[0] for c in cols) + r' \\', r'\midrule',
            'SARIMA, best AICc & ' + ' & '.join(c[1] for c in cols) + r' \\',
            'SIPS lags & ' + ' & '.join(L(c[2]) for c in cols) + r' \\',
            'SIPS-K lags & ' + ' & '.join(L(c[3]) for c in cols) + r' \\',
            'PACF lags (number) & ' + ' & '.join(str(c[4]) for c in cols) + r' \\',
            'Screening time (s) & ' + ' & '.join(f'{c[5]:.1f}' for c in cols) + r' \\']
    open(f'{OUT}/tab_sips.tex', 'w').write('\\begin{tabular}{lcc}\n\\toprule\n' + '\n'.join(rows) + '\n\\bottomrule\n\\end{tabular}\n')
    summary['sips'] = out


def fig_eid(allres):
    D = DS_('EJ'); dates = D.d['dates']; days = D.days
    sel = np.where((dates[days] >= '2024-04-03') & (dates[days] <= '2024-04-20'))[0]
    if 'FLOAT' not in allres.get('EJ', {}): return
    ranked = sorted([m for m in allres['EJ'] if m not in ('FLOAT', 'Persistence', 'SeasonalNaive', 'FAR')], key=lambda m: allres['EJ'][m]['mape'])[:2]
    fig, ax = plt.subplots(figsize=(7.16, 2.15))
    t = np.arange(len(sel) * 48) / 48
    ax.plot(t, D.y[sel].ravel() / 1e3, color='k', lw=1.0, label='Actual')
    for mdl, col in zip(['FLOAT'] + ranked, ['#c0392b', '#2e86c1', '#7d3c98']):
        ax.plot(t, D.get(tagname(mdl))[1][sel].ravel() / 1e3, color=col, lw=0.8, alpha=0.9, label=LABEL.get(mdl, mdl))
    eid = np.where(dates[days][sel] == pd.Timestamp('2024-04-10'))[0]
    if len(eid):
        ax.axvspan(eid[0], eid[0] + 1, color='#f5b041', alpha=0.25, lw=0)
        ax.text(eid[0] + 0.5, 0.04, 'Eid al-Fitr', transform=ax.get_xaxis_transform(), ha='center', fontsize=6.5, color='#9c640c')
    ax.set_xlim(0, len(sel)); ax.set_xticks(np.arange(0, len(sel), 2) + 0.5); ax.set_xticklabels(dates[days][sel][::2].strftime('%d %b'))
    ax.set_ylabel('Load (GW)'); ax.legend(frameon=False, ncol=4, loc='lower center', bbox_to_anchor=(0.5, 1.0))
    for sp in ['top', 'right']: ax.spines[sp].set_visible(False)
    fig.tight_layout(); fig.savefig(f'{OUT}/Fig_eid.pdf'); plt.close(fig)


def fig_interp():
    fn = f'{RES}/EJ/attn_FLOAT_sips_s0.npz'
    if not os.path.exists(fn): return
    z = np.load(fn); A = z['A'].astype(float); G = z['G']; lags = json.load(open(f'{RES}/EJ/info_FLOAT_sips_s0.json'))['lags']
    w = np.array(json.load(open(f'{RES}/sips_EJ.json'))['weights'])
    D = DS_('EJ'); c = D.d['cal']; days = D.days
    surf = np.einsum('th,nkh->nkt', G, A)
    fig, axs = plt.subplots(1, 3, figsize=(7.16, 2.15), gridspec_kw=dict(width_ratios=[1.3, 1, 1]))
    im = axs[0].imshow(surf.mean(0), aspect='auto', cmap='magma', extent=[0, 24, len(lags) - .5, -.5])
    axs[0].set_yticks(range(len(lags))); axs[0].set_yticklabels([f'lag {l}' for l in lags]); axs[0].set_xlabel('Hour of target day')
    axs[0].set_title(r'(a) Lag-attention surface $\mathcal{A}_\ell(t)$'); plt.colorbar(im, ax=axs[0], pad=0.02)
    mean_att = surf.mean((0, 2)); x = np.arange(len(lags))
    axs[1].bar(x - 0.2, w, 0.4, color='#bbbbbb', label='SIPS prior'); axs[1].bar(x + 0.2, mean_att, 0.4, color='#1f4e79', label='learned')
    axs[1].set_ylim(0, max(w.max(), mean_att.max()) * 1.45); axs[1].legend(frameon=False, fontsize=6, loc='upper right', ncol=1)
    axs[1].set_xticks(x); axs[1].set_xticklabels(lags); axs[1].set_xlabel('Lag (days)'); axs[1].set_title('(b) Prior and learned weight')
    prev_sp = (c['hol'][days - 1] == 1) | (c['spec'][days - 1] > 0)
    a1, a2 = surf[~prev_sp].mean((0, 2)), surf[prev_sp].mean((0, 2))
    axs[2].bar(x - 0.2, a1, 0.4, color='#1f4e79', label=f'after regular day ({(~prev_sp).sum()})')
    axs[2].bar(x + 0.2, a2, 0.4, color='#c0392b', label=f'after holiday/Eid ({prev_sp.sum()})')
    axs[2].set_ylim(0, max(a1.max(), a2.max()) * 1.5); axs[2].legend(frameon=False, fontsize=6, loc='upper left')
    axs[2].set_xticks(x); axs[2].set_xticklabels(lags); axs[2].set_xlabel('Lag (days)'); axs[2].set_title('(c) Attention after special days')
    for ax in axs[1:]:
        for sp in ['top', 'right']: ax.spines[sp].set_visible(False)
    fig.tight_layout(); fig.savefig(f'{OUT}/Fig_interp.pdf'); plt.close(fig)
    summary['attn'] = dict(lags=lags, prior=w.tolist(), mean=mean_att.tolist(), corr=float(np.corrcoef(w, mean_att)[0, 1]),
                           after_special=a2.tolist(), after_regular=a1.tolist(), n_special=int(prev_sp.sum()), beta=z['beta'].tolist())


def fig_sim():
    true = dict(S1=[1, 7, 8], S2=[1, 7], S3=[1, 7, 8, 14])
    fig, axs = plt.subplots(1, 3, figsize=(7.16, 2.0), sharey=True); hs = None
    for ax, s in zip(axs, ['S1', 'S2', 'S3']):
        fn = f'{RES}/sim_screen_{s}.jsonl'
        ax.set_title(f'{s}: true lags {{{",".join(map(str, true[s]))}}}'); ax.set_xlabel('Lag (days)'); ax.set_xticks([1, 7, 14, 21])
        for l in true[s]: ax.axvline(l, color='k', lw=0.6, ls=':')
        if not os.path.exists(fn): continue
        R = list({json.loads(l)['rep']: json.loads(l) for l in open(fn)}.values())
        for j, (meth, col) in enumerate([('SIPS', '#1f77b4'), ('SIPS-K', '#2ca02c'), ('PACF', '#bbbbbb')]):
            Rm = [r for r in R if meth in r]
            if not Rm: continue
            f = np.zeros(21)
            for r in Rm:
                for l in r[meth]: f[l - 1] += 1 / len(Rm)
            ax.bar(np.arange(1, 22) + (j - 1) * 0.28, f, width=0.28, color=col, label=meth)
        for sp in ['top', 'right']: ax.spines[sp].set_visible(False)
    axs[0].set_ylabel('Selection frequency')
    h, l = axs[2].get_legend_handles_labels() if axs[2].get_legend_handles_labels()[0] else axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=[0, 0, 1, 0.9]); fig.savefig(f'{OUT}/Fig_sim.pdf'); plt.close(fig)


def multi_day():
    out = {}; H = 7
    for ds in DS:
        if not os.path.exists(f'{RES}/{ds}'): continue
        D = DS_(ds); n, N, m = D.Z.shape; tr, va, te = D.d['split']
        ii, oo = np.meshgrid(np.arange(n), np.arange(tr + va, N - H + 1), indexing='ij'); S, D0 = ii.ravel(), oo.ravel()
        res = {}
        for mdl in BASE:
            fn = f'{RES}/{ds}/mpred_{tagname(mdl)}.npy'
            if not os.path.exists(fn): continue
            Pz = np.load(fn); mape, rmse, dly = [], [], []
            for k in range(H):
                y = D.Z[S, D0 + k] * D.sd[S, None] + D.mu[S, None]; p = Pz[:, k] * D.sd[S, None] + D.mu[S, None]; e = p - y
                mape.append(float(np.mean(np.abs(e) / np.abs(y)) * 100)); rmse.append(float(np.sqrt((e ** 2).mean()))); dly.append(np.mean(np.abs(e) / np.abs(y), 1) * 100)
            res[mdl] = dict(mape=mape, rmse=rmse, avg=float(np.mean(mape)), d_avg=np.mean(dly, 0))
        if 'FLOAT' in res:
            for mdl in res:
                if mdl != 'FLOAT': res[mdl]['dm_avg'] = dm_test(res['FLOAT']['d_avg'], res[mdl]['d_avg'])
        out[ds] = res
    if not out: return
    cols = [ds for ds in DS if ds in out]; lines = []
    for mdl in BASE:
        if not any(mdl in out[ds] for ds in cols) or mdl == 'Persistence': continue
        cells = [LABEL.get(mdl, mdl)]
        for ds in cols:
            r = out[ds].get(mdl)
            for key in ['h1', 'h7', 'avg']:
                if r is None: cells.append('--'); continue
                get = (lambda rr: rr['mape'][0]) if key == 'h1' else ((lambda rr: rr['mape'][6]) if key == 'h7' else (lambda rr: rr['avg']))
                vals = sorted(round(get(out[ds][n]), 2) for n in out[ds] if n != 'Persistence')
                cells.append(fmt(round(get(r), 2), vals[0], vals[1] if len(vals) > 1 else None))
        lines.append(' & '.join(cells) + r' \\')
    head = ' & '.join([''] + [r'\multicolumn{3}{c}{' + DSNAME[ds] + '}' for ds in cols]) + r' \\'
    cm = ' '.join([r'\cmidrule(lr){%d-%d}' % (2 + 3 * i, 4 + 3 * i) for i in range(len(cols))])
    sub = 'Model' + ' & $h{=}1$ & $h{=}7$ & mean' * len(cols) + r' \\'
    open(f'{OUT}/tab_multi.tex', 'w').write('\\begin{tabular}{l' + 'r' * 3 * len(cols) + '}\n\\toprule\n' + head + '\n' + cm + '\n' + sub + '\n\\midrule\n' + '\n'.join(lines) + '\n\\bottomrule\n\\end{tabular}\n')
    fig, axs = plt.subplots(1, len(cols), figsize=(7.16, 2.3))
    axs = np.atleast_1d(axs); cmap = plt.get_cmap('tab10')
    for ax, ds in zip(axs, cols):
        k = 0
        for mdl in BASE:
            r = out[ds].get(mdl)
            if r is None or mdl in ('Persistence', 'SeasonalNaive', 'SparseTSF'): continue
            if mdl == 'FLOAT': ax.plot(range(1, 8), r['mape'], color='#c0392b', lw=2.0, marker='o', ms=3, label='FLOAT (ours)', zorder=5)
            elif mdl == 'FAR': ax.plot(range(1, 8), r['mape'], color='#1e8449', lw=1.1, ls='--', label='FAR (SIPS lags)')
            else: ax.plot(range(1, 8), r['mape'], color=cmap(k % 10), lw=0.9, label=mdl); k += 1
        ax.set_title(DSNAME[ds]); ax.set_xlabel('Horizon (days)'); ax.set_ylabel('MAPE (%)'); ax.set_xticks(range(1, 8))
        for sp in ['top', 'right']: ax.spines[sp].set_visible(False)
    h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc='center right', frameon=False, fontsize=6.5)
    fig.tight_layout(rect=[0, 0, 0.83, 1]); fig.savefig(f'{OUT}/Fig_multi.pdf'); plt.close(fig)
    summary['multi'] = {ds: {mm: {kk: vv for kk, vv in r.items() if kk != 'd_avg'} for mm, r in res.items()} for ds, res in out.items()}


try:


    import figcheck


except ImportError:


    figcheck = None


def eff_table(allres):
    rows = []
    for mdl in BASE:
        if mdl in ('Persistence', 'SeasonalNaive'): continue
        v = [allres.get(ds, {}).get(mdl, {}).get('params') for ds in ('EJ', 'VIC')]
        v = [x for x in v if x is not None]
        if not v: continue
        s = f'{v[0] / 1e3:.1f}' if len(set(v)) == 1 else ' / '.join(f'{x / 1e3:.1f}' for x in v)
        rows.append(f'{LABEL.get(mdl, mdl)} & {s}' + r' \\')
    open(f'{OUT}/tab_eff.tex', 'w').write('\\begin{tabular}{lr}\n\\toprule\nModel & Parameters (k)\\\\\n\\midrule\n' + '\n'.join(rows) + '\n\\bottomrule\n\\end{tabular}\n')


def ablation():
    D = DS_('EJ'); rows = []; out = {}
    V = [('sips', 'FLOAT (full model, SIPS lags)'), ('full14', 'All lags 1--14'), ('pacf', 'PACF lags'), ('noprior', 'w/o SIPS attention prior'),
         ('nocal', 'w/o calendar embeddings'), ('noattn', 'w/o lag attention (static weights)'), ('nofko', 'w/o integral kernels (pointwise)'),
         ('nolin', 'w/o FAR path'), ('nowarm', 'w/o FAR warm start')]
    for v, lab in V:
        tag = f'FLOAT_{v}_s0'; g = D.get(tag)
        if g is None: continue
        r = D.metrics(*g); info = json.load(open(f'{RES}/EJ/info_{tag}.json')); out[v] = r
        rows.append(f"{lab} & {len(info.get('lags', []))} & {r['mape']:.2f} & {r['rmse']:.1f} & {r['mae']:.1f}" + r' \\')
    for tg, lab in [('FAR_sips_s0', 'FAR, SIPS lags (ridge)'), ('FAR_full_s0', 'FAR, lags 1--14 (ridge)')]:
        g = D.get(tg)
        if g is None: continue
        r = D.metrics(*g); info = json.load(open(f'{RES}/EJ/info_{tg}.json')); out[tg] = r
        rows.append(f"{lab} & {len(info.get('lags', []))} & {r['mape']:.2f} & {r['rmse']:.1f} & {r['mae']:.1f}" + r' \\')
    open(f'{OUT}/tab_ablation.tex', 'w').write('\\begin{tabular}{lrrrr}\n\\toprule\nVariant & $K$ & MAPE & RMSE & MAE\\\\\n\\midrule\n' + '\n'.join(rows) + '\n\\bottomrule\n\\end{tabular}\n')
    summary['ablation'] = out


_old_sips_table = sips_table
def sips_table():
    _old_sips_table()
    t = open(f'{OUT}/tab_sips.tex').read().split('\n')
    open(f'{OUT}/tab_sips.tex', 'w').write('\n'.join(l for l in t if not l.startswith('Screening time')))


def fig_eid(allres):
    D = DS_('EJ'); dates = D.d['dates']; days = D.days
    sel = np.where((dates[days] >= '2024-04-03') & (dates[days] <= '2024-04-20'))[0]
    ranked = sorted([m for m in allres['EJ'] if m not in ('FLOAT', 'Persistence', 'SeasonalNaive', 'FAR')], key=lambda m: allres['EJ'][m]['mape'])[:2]
    fig, ax = plt.subplots(figsize=(7.16, 2.2)); t = np.arange(len(sel) * 48) / 48
    ax.plot(t, D.y[sel].ravel() / 1e3, color='k', lw=1.0, label='Actual')
    for mdl, col in zip(['FLOAT'] + ranked, ['#c0392b', '#2e86c1', '#7d3c98']):
        ax.plot(t, D.get(tagname(mdl))[1][sel].ravel() / 1e3, color=col, lw=0.8, alpha=0.9, label=LABEL.get(mdl, mdl))
    eid = np.where(dates[days][sel] == pd.Timestamp('2024-04-10'))[0]
    ax.set_ylim(ax.get_ylim()[0], ax.get_ylim()[1] * 1.06)
    if len(eid):
        ax.axvspan(eid[0], eid[0] + 1, color='#f5b041', alpha=0.25, lw=0)
        ax.text(eid[0] + 1.15, 0.96, 'Eid al-Fitr (10 Apr)', transform=ax.get_xaxis_transform(), ha='left', va='top', fontsize=6.5, color='#9c640c')
    ax.set_xlim(0, len(sel)); ax.set_xticks(np.arange(0, len(sel), 2) + 0.5); ax.set_xticklabels(dates[days][sel][::2].strftime('%d %b'))
    ax.set_ylabel('Load (GW)'); ax.legend(frameon=False, ncol=4, loc='lower center', bbox_to_anchor=(0.5, 1.0))
    for sp in ['top', 'right']: ax.spines[sp].set_visible(False)
    fig.tight_layout(); print('eid issues:', figcheck.check(fig) or 'none'); fig.savefig(f'{OUT}/Fig_eid.pdf'); fig.savefig(f'{OUT}/Fig_eid.png', dpi=150); plt.close(fig)


def fig_sim():
    true = dict(S1=[1, 7, 8], S2=[1, 7], S3=[1, 7, 8, 14])
    fig, axs = plt.subplots(1, 3, figsize=(7.16, 2.0), sharey=True)
    for ax, s in zip(axs, ['S1', 'S2', 'S3']):
        fn = f'{RES}/sim_screen_{s}.jsonl'
        ax.set_title(f'{s} (true lags: {", ".join(map(str, true[s]))})'); ax.set_xlabel('Lag (days)'); ax.set_xticks([1, 7, 14, 21])
        for l in true[s]: ax.axvline(l, color='k', lw=0.6, ls=':')
        if os.path.exists(fn):
            R = list({json.loads(l)['rep']: json.loads(l) for l in open(fn)}.values())
            for j, (meth, col) in enumerate([('SIPS', '#1f77b4'), ('SIPS-K', '#2ca02c'), ('PACF', '#bbbbbb')]):
                Rm = [r for r in R if meth in r]
                if not Rm: continue
                f = np.zeros(21)
                for r in Rm:
                    for l in r[meth]: f[l - 1] += 1 / len(Rm)
                ax.bar(np.arange(1, 22) + (j - 1) * 0.28, f, width=0.28, color=col, label=meth)
        for sp in ['top', 'right']: ax.spines[sp].set_visible(False)
    axs[0].set_ylabel('Selection frequency'); axs[0].set_ylim(0, 1.05)
    h_, l_ = axs[2].get_legend_handles_labels(); axs[1].legend(h_, l_, frameon=False, fontsize=6.5, loc='upper right')
    fig.tight_layout(); print('sim issues:', figcheck.check(fig) or 'none'); fig.savefig(f'{OUT}/Fig_sim.pdf'); fig.savefig(f'{OUT}/Fig_sim.png', dpi=150); plt.close(fig)


_old_multi_day = multi_day
def multi_day():
    _old_multi_day()
    M = summary.get('multi', {}); H = 7
    from matplotlib.gridspec import GridSpec
    fig = plt.figure(figsize=(7.16, 4.3)); gs = GridSpec(2, 3, figure=fig, width_ratios=[1.75, 1.0, 0.58], wspace=0.3, hspace=0.62)
    cmap = plt.get_cmap('tab10'); hz = None
    for row, (ds, start) in enumerate([('EJ', '2024-10-07'), ('VIC', '2014-05-05')]):
        if ds not in M: continue
        D = DS_(ds); dates = D.d['dates']; c = D.d['cal']; tr, va, te = D.d['split']; n, N, m = D.Z.shape
        d0 = int(np.where(dates == pd.Timestamp(start))[0][0])
        while (c['hol'][d0:d0 + 7].sum() + (c['spec'][d0:d0 + 7] > 0).sum()) > 0 or c['dow'][d0] != 0: d0 += 1
        o = d0 - (tr + va); ax = fig.add_subplot(gs[row, 0]); t = np.arange(H * m) / m
        ax.plot(t, D.d['Y'][0, d0:d0 + H].ravel() / 1e3, color='k', lw=0.9, label='Actual')
        for mdl, col, lw in [('FLOAT', '#c0392b', 1.0), ('iTransformer', '#2e86c1', 0.8), ('TiDE', '#7d3c98', 0.8)]:
            fn = f'{RES}/{ds}/mpred_{tagname(mdl)}.npy'
            if os.path.exists(fn): ax.plot(t, (np.load(fn)[o].ravel() * D.sd[0] + D.mu[0]) / 1e3, color=col, lw=lw, alpha=0.9, label=LABEL.get(mdl, mdl))
        for k in range(1, H): ax.axvline(k, color='#d5d8dc', lw=0.5, zorder=0)
        ax.set_xticks(np.arange(H) + 0.5); ax.set_xticklabels([f'{k}' for k in range(1, H + 1)]); ax.set_xlim(0, H)
        ax.set_xlabel('Days ahead'); ax.set_ylabel('Load (GW)')
        ax.set_title(f'({"a" if row == 0 else "c"}) {DSNAME[ds]}: forecasts from {dates[d0].strftime("%a %d %b %Y")}', loc='left')
        for sp in ['top', 'right']: ax.spines[sp].set_visible(False)
        if row == 0: hp = ax.get_legend_handles_labels()
        ax2 = fig.add_subplot(gs[row, 1]); k = 0
        for mdl in BASE:
            r = M[ds].get(mdl)
            if r is None or mdl in ('Persistence', 'SeasonalNaive', 'SparseTSF'): continue
            if mdl == 'FLOAT': ax2.plot(range(1, 8), r['mape'], color='#c0392b', lw=2.0, marker='o', ms=2.5, label='FLOAT (ours)', zorder=5)
            elif mdl == 'FAR': ax2.plot(range(1, 8), r['mape'], color='#1e8449', lw=1.0, ls='--', label='FAR')
            else: ax2.plot(range(1, 8), r['mape'], color=cmap(k % 10), lw=0.8, label=mdl); k += 1
        ax2.set_title(f'({"b" if row == 0 else "d"}) {DSNAME[ds]}: MAPE by horizon', loc='left'); ax2.set_xlabel('Days ahead'); ax2.set_ylabel('MAPE (%)'); ax2.set_xticks(range(1, 8))
        for sp in ['top', 'right']: ax2.spines[sp].set_visible(False)
        if row == 0: hz = ax2.get_legend_handles_labels()
    lax = fig.add_subplot(gs[:, 2]); lax.axis('off')
    if hz: lax.legend(*hz, loc='center left', frameon=False, fontsize=5.9, title='(b), (d)', title_fontsize=6.2, borderaxespad=0.0)
    fig.legend(*hp, loc='upper center', ncol=4, frameon=False, bbox_to_anchor=(0.38, 1.0), fontsize=6.8)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.88, bottom=0.1)
    print('multi issues:', figcheck.check(fig) or 'none'); fig.savefig(f'{OUT}/Fig_multi.pdf'); fig.savefig(f'{OUT}/Fig_multi.png', dpi=150); plt.close(fig)


if __name__ == '__main__':
    allres = main_table(); eff_table(allres)
    for f in (seeds, sips_table, simulation, fig_sim, multi_day):
        try: f()
        except Exception as e: print('ERR', f.__name__, e)
    for f in (special_days, fig_interp):
        try: f(allres) if f is special_days else f()
        except Exception as e: print('ERR', f.__name__, e)
    for f in (ablation, fig_data):
        try: f()
        except Exception as e: print('ERR', f.__name__, e)
    try: fig_eid(allres)
    except Exception as e: print('ERR fig_eid', e)
    def clean(o):
        if isinstance(o, dict): return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)): return [clean(v) for v in o]
        if isinstance(o, (np.floating, np.integer)): return o.item()
        return o
    json.dump(clean(summary), open(f'{RES}/summary.json', 'w'), indent=1)

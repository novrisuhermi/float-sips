"""All tables, macros and result figures of the SAFE manuscript, computed from the result files."""
import os, sys, json, glob, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, os.environ.get('FLOAT_CODE', 'code')); os.environ.setdefault('FLOAT_RES', 'results')
from bench import Bench, NETS
from post import dm_test
RES = os.environ['FLOAT_RES']; S = json.load(open(f'{RES}/summary.json')); M = {}
SETS = [('EJ', 2024, 'East Java 2024', 'EJ', 'EJ'), ('EJ', 2023, 'East Java 2023', 'EJ 23', 'EJb'), ('VIC', None, 'Victoria 2014', 'VIC-S', 'VIC'), ('ES', None, 'Spain 2018', 'ES', 'ES'),
        ('NSW', None, 'NSW 2014', 'NSW', 'NSW'), ('QLD', None, 'QLD 2014', 'QLD', 'QLD'), ('SA', None, 'SA 2014', 'SA', 'SA'), ('TAS', None, 'TAS 2014', 'TAS', 'TAS'), ('VICL', None, 'VIC-L 2014', 'VIC', 'VICL')]
num = lambda v, d=2: f'{v:.{d}f}'


def seeds(b, tag, kind='pred'):
    return [np.load(f) for f in sorted(glob.glob(f'{b.dir}/{kind}_{tag}_s[0-9].npy'))]


def mmetrics(b, plist):
    ms = [b.metrics(p) for p in plist]; return {k: float(np.mean([m[k] for m in ms])) for k in ms[0]}


def mdaily(b, plist):
    return np.mean([b.daily(p) for p in plist], 0)


def ens(b, tag, kind='pred'):
    fs = sorted(glob.glob(f'{b.dir}/{kind}_{tag}_s[0-9].npy')); return (np.mean([np.load(f) for f in fs], 0), len(fs)) if fs else (None, 0)


def hmape(b, mp):
    tr, va, te = b.t.split; H = mp.shape[1]; o = np.arange(tr + va, tr + va + te - H + 1)
    Yh = np.stack([b.t.Z[0, o + h].numpy() for h in range(H)], 1) * b.sd[0, 0] + b.mu[0, 0]
    return (np.abs(mp * b.sd[0, 0] + b.mu[0, 0] - Yh) / Yh).mean((0, 2)) * 100


R = {}
for name, Y, lab, sh, key in SETS:
    if lab not in S or len(S[lab]['combos']) < 4: continue
    b = Bench(name, Y); r = S[lab]; E = r['expert']; nets = list(r['combos']); bn = min(nets, key=lambda X: r['rows'][X]['score'])
    aj = f'{b.dir}/anchor.json'; A_ = json.load(open(aj))['anchor'] if os.path.exists(aj) else E      # the anchor SAFE actually used
    SP = seeds(b, 'SAFE'); ns = len(SP); sf = SP[0] if SP else None; s0 = b.load('SAFE'); d = dict(b=b, E=E, A=A_, bn=bn, nets=nets, ns=ns)
    if sf is not None:
        d['safe'] = mmetrics(b, SP); d['safe0'] = b.metrics(s0); d['p_anchor'] = dm_test(mdaily(b, SP), b.daily(b.load(A_)))[1]; d['p_net'] = dm_test(mdaily(b, SP), b.daily(b.load(bn)))[1]
        d['safe_sd'] = float(np.std([b.metrics(p)['score'] for p in SP], ddof=1)) if len(SP) > 1 else 0.0
        vm = {X: float(((b.load(X, 'vpred') - b.yvz) ** 2).mean()) for X in nets}; bv = min(vm, key=vm.get); d['bv'] = bv
        CB = [0.5 * (p + b.load(bv)) for p in SP]; d['safe_comb'] = mmetrics(b, CB); d['p_comb'] = dm_test(mdaily(b, CB), mdaily(b, SP))[1]
        MP = seeds(b, 'SAFE', 'mpred'); d['h_safe'] = np.mean([hmape(b, mp) for mp in MP], 0) if MP else None
        LO_, HI_, VLO_, VHI_ = seeds(b, 'SAFE', 'qlo'), seeds(b, 'SAFE', 'qhi'), seeds(b, 'SAFE', 'vqlo'), seeds(b, 'SAFE', 'vqhi')
        if LO_ and VLO_ and len(LO_) == len(VLO_):
            def pi(l, h):
                L, U, y = l * b.sd + b.mu, h * b.sd + b.mu, b.y; return float(((y >= L) & (y <= U)).mean() * 100), float(((U - L) / y).mean() * 100)
            raw_, conf_ = [], []
            for lo, hi, vlo, vhi in zip(LO_, HI_, VLO_, VHI_):
                sc = np.maximum(vlo - b.yvz, b.yvz - vhi); n = len(sc); q = np.quantile(sc, min(1, 0.8 * (1 + 1 / n)), axis=0)
                raw_.append(pi(lo, hi)); conf_.append(pi(lo - q, hi + q))
            d['pi_raw'], d['pi_conf'] = tuple(np.mean(raw_, 0)), tuple(np.mean(conf_, 0))
            ev = b.yvz - b.load(E, 'vpred'); ql, qh = np.quantile(ev, 0.1, axis=0), np.quantile(ev, 0.9, axis=0); fe = b.load(E)
            d['pi_exp'] = pi(fe + ql, fe + qh)
    mE = b.load(E, 'mpred'); mN = b.load(bn, 'mpred')
    if mE is not None and mN is not None: d['h_E'], d['h_N'], d['h_C'] = hmape(b, mE), hmape(b, mN), hmape(b, 0.5 * (mE + mN))
    R[lab] = d
labs = [s for s in [x[2] for x in SETS] if s in R]; short = {x[2]: x[3] for x in SETS}; keyof = {x[2]: x[4] for x in SETS}
MAIN = ['Spain 2018', 'NSW 2014', 'QLD 2014', 'SA 2014', 'TAS 2014', 'VIC-L 2014']; labs = [l for l in labs if l in MAIN]   # one test set per system
# ---------- macros
for lab in labs:
    d = R[lab]; k = keyof[lab]
    if 'safe' in d:
        M[f'SAFE{k}'] = num(d['safe']['score']); M[f'SAFEz{k}'] = num(d['safe0']['score']); M[f'Anc{k}'] = num(S[lab]['rows'][d['A']]['score']); M[f'Net{k}'] = num(S[lab]['rows'][d['bn']]['score'])
        M[f'NetName{k}'] = d['bn']; M[f'pA{k}'] = num(d['p_anchor'], 3); M[f'pN{k}'] = num(d['p_net'], 3); M[f'Seeds{k}'] = str(d['ns'])
        M[f'SAFEc{k}'] = num(d['safe_comb']['score']); M[f'SAFEcN{k}'] = d['bv']
allc = [(lab, X, c) for lab in labs for X, c in S[lab]['combos'].items()]
g = np.array([100 * (1 - c['avg']['score'] / S[lab]['rows'][X]['score']) for lab, X, c in allc])
M.update(NSets=str(len(labs)), NCombos=str(len(allc)), NSig=str(sum(c['p_net'] < 0.05 and c['avg']['score'] < S[lab]['rows'][X]['score'] for lab, X, c in allc)),
         NPair=str(sum(c['p_pair'] is None or c['p_pair'] >= 0.05 for lab, X, c in allc)), GainMin=num(g.min(), 1), GainMax=num(g.max(), 1), GainMed=num(np.median(g), 1))
info = json.load(open(f'{RES}/QLD_p1/info_SAFE_s0.json')); M['SAFEparams'] = f"{info['n_params']:,}".replace(',', '{,}'); M['SAFEstep'] = str(info['best_step'])
open('numbers.tex', 'w').write(''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k, v in M.items()))
# ---------- single-model table (SAFE added)
models = ['FARX', 'FARX14', 'FARXG', 'SAFE*', 'TimeXer', 'SegRNN', 'iTransformer', 'DLinear', 'CycleNet', 'SeasonalNaive']
nm = {'FARXG': 'FARXG (annual)', 'FARX14': 'FARX14 (all lags)', 'LGBM': 'LightGBM', 'SeasonalNaive': 'Seasonal naive', 'SAFE*': r'\textbf{SAFE} (ours)'}
L = [r'\begin{table*}[t]\centering\caption{Day-ahead MAPE (\%). Best in bold, second underlined; -- not run. $^\dagger$Test series in the pretraining corpus (Section~\ref{sec:tsfm}); not ranked.}\label{tab:single}', r'\setlength{\tabcolsep}{3pt}\footnotesize', r'\begin{tabular}{l' + 'c' * len(labs) + '}', r'\toprule', 'Model & ' + ' & '.join(short[l] for l in labs) + r' \\', r'\midrule']
def score(lab, mo):
    if mo == 'SAFE*': return R[lab]['safe']['score'] if 'safe' in R[lab] else None
    return S[lab]['rows'][mo]['score'] if mo in S[lab]['rows'] else None
for mo in models:
    vals = [score(l, mo) for l in labs]
    if all(v is None for v in vals): continue
    cells = []
    for l, v in zip(labs, vals):
        if v is None: cells.append('--'); continue
        col = sorted(x for x in [score(l, mm) for mm in models if mm != 'SeasonalNaive'] if x is not None)
        s_ = num(v); cells.append(r'\textbf{' + s_ + '}' if v == col[0] else (r'\underline{' + s_ + '}' if v == col[1] else s_))
    L.append(nm.get(mo, mo) + ' & ' + ' & '.join(cells) + r' \\')
    if mo in ('FARXG', 'SAFE*', 'FLOAT'): L.append(r'\midrule')
TSF = {}
for line_ in open(f'{RES}/tsfm_results.jsonl'):
    if line_.startswith('{'):
        d_ = json.loads(line_)
        if 'error' not in d_: TSF.setdefault(d_['model'], {})[d_['system']] = d_
LABSYS = {'NSW 2014': 'NSW', 'QLD 2014': 'QLD', 'SA 2014': 'SA', 'TAS 2014': 'TAS', 'VIC-L 2014': 'VICL', 'Spain 2018': 'ES'}
L += [r'\bottomrule', r'\end{tabular}', r'\end{table*}']; open('tab_single.tex', 'w').write('\n'.join(L))
# ---------- combination table
L = [r'\begin{table}[t]\centering\caption{Equal-weight combination of the screened expert with each network.}\label{tab:comb}', r'\setlength{\tabcolsep}{2.2pt}\footnotesize',
     r'\begin{tabular}{lcccccc}', r'\toprule', r'Set & Expert & Best net & Net$\oplus$expert & Gain & Sig. & SAFE$\oplus$net \\', r'\midrule']
for lab in labs:
    r = S[lab]; cs = [(X, c) for X, c in r['combos'].items()]; bc = min(cs, key=lambda xc: xc[1]['avg']['score'])
    gg = [100 * (1 - c['avg']['score'] / r['rows'][X]['score']) for X, c in cs]; sg = sum(c['p_net'] < 0.05 and c['avg']['score'] < r['rows'][X]['score'] for X, c in cs)
    sc_ = num(R[lab]['safe_comb']['score']) if 'safe_comb' in R[lab] else '--'
    L.append(f"{short[lab]} & {r['expert']} & {num(r['rows'][R[lab]['bn']]['score'])} & {num(bc[1]['avg']['score'])} & {np.median(gg):.1f}\\% & {sg}/{len(cs)} & {sc_} \\\\")
L += [r'\bottomrule', r'\end{tabular}', r'\end{table}']; open('tab_comb.tex', 'w').write('\n'.join(L))
# ---------- day types
L = [r'\begin{table}[t]\centering\caption{Queensland MAPE (\%) by day type; the Christmas window covers the 15 days around Christmas and New Year.}\label{tab:days}', r'\setlength{\tabcolsep}{2.2pt}\footnotesize', r'\begin{tabular}{llccccc}', r'\toprule', r'Test & Model & Regular & Holiday & Christmas window & All \\', r'\midrule']
for lab in ['QLD 2014']:
    if lab not in R: continue
    d = R[lab]; r = S[lab]; bc = min(r['combos'], key=lambda X: r['combos'][X]['avg']['score'])
    for nm_, m_ in [(d['E'], r['rows'][d['E']]), (d['bn'], r['rows'][d['bn']]), (f"{bc}$\\oplus${d['E']}", r['combos'][bc]['avg'])] + ([('SAFE', d['safe'])] if 'safe' in d else []):
        L.append(f"{short[lab]} & {nm_} & " + ' & '.join(num(m_.get(t, np.nan)) for t in ['regular', 'holiday', 'festival']) + f" & {num(m_['mape'])} \\\\")
    L.append(r'\midrule')
L = L[:-1] + [r'\bottomrule', r'\end{tabular}', r'\end{table}']; open('tab_days.tex', 'w').write('\n'.join(L))
# ---------- horizons (mean MAPE over 1-7 days ahead, recursive)
L = [r'\begin{table}[t]\centering\caption{Mean MAPE (\%) of recursive forecasts one to seven days ahead.}\label{tab:horizon}', r'\setlength{\tabcolsep}{3pt}\footnotesize', r'\begin{tabular}{lcccc}', r'\toprule', r'Set & Expert & Best net & Net$\oplus$expert & SAFE \\', r'\midrule']
for lab in labs:
    d = R[lab]; f = lambda h: num(h.mean()) if h is not None else '--'
    L.append(f"{short[lab]} & {f(d.get('h_E'))} & {f(d.get('h_N'))} & {f(d.get('h_C'))} & {f(d.get('h_safe'))} \\\\")
L += [r'\bottomrule', r'\end{tabular}', r'\end{table}']; open('tab_horizon.tex', 'w').write('\n'.join(L))
# ---------- prediction intervals
L = [r'\begin{table}[t]\centering\caption{Central 80\% prediction intervals: coverage and mean width (\%).}\label{tab:pi}', r'\setlength{\tabcolsep}{2.4pt}\footnotesize', r'\begin{tabular}{lcccccc}', r'\toprule', r'& \multicolumn{2}{c}{Expert $\pm$ validation quantiles} & \multicolumn{2}{c}{SAFE heads} & \multicolumn{2}{c}{SAFE conformal} \\', r'Set & Cov. & Width & Cov. & Width & Cov. & Width \\', r'\midrule']
for lab in labs:
    d = R[lab]
    if 'pi_raw' in d: L.append(f"{short[lab]} & {num(d['pi_exp'][0], 1)} & {num(d['pi_exp'][1])} & {num(d['pi_raw'][0], 1)} & {num(d['pi_raw'][1])} & {num(d['pi_conf'][0], 1)} & {num(d['pi_conf'][1])} \\\\")
L += [r'\bottomrule', r'\end{tabular}', r'\end{table}']; open('tab_pi.tex', 'w').write('\n'.join(L))
# ---------- ablations (East Java 2024)
b = R['QLD 2014']['b']; ab = [('SAFE', 'full model'), ('SAFE-nomoe', 'one correction head (no MoE)'), ('SAFE-nogate', 'no correction gate'), ('SAFE-noattn', 'no lag attention (SIPS prior)'), ('SAFE-noatok', 'no anchor token'), ('SAFE-nocf', 'in-sample anchor (no cross-fitting)'), ('SAFE-noann', 'no annual lag token')]
L = [r'\begin{table}[t]\centering\caption{Ablation of SAFE (seed 0): MAPE (\%) and selected update (0: anchor kept).}\label{tab:abl}', r'\setlength{\tabcolsep}{2.4pt}\footnotesize', r'\begin{tabular}{lccccc}', r'\toprule', r'Variant & All & Regular & Holiday & Festival & Updates \\', r'\midrule']
for tag, lab_ in ab:
    p = b.load(tag)
    if p is None: continue
    mm = b.metrics(p); inf_ = json.load(open(f'{b.dir}/info_{tag}_s0.json'))
    L.append(f"{lab_} & {num(mm['mape'])} & {num(mm['regular'])} & {num(mm['holiday'])} & {num(mm['festival'])} & {inf_['best_step']} \\\\")
L += [r'\bottomrule', r'\end{tabular}', r'\end{table}']; open('tab_abl.tex', 'w').write('\n'.join(L))
# ---------- complexity
L = [r'\begin{table}[t]\centering\caption{Parameters and training time on Queensland (one CPU core, both stages).}\label{tab:cost}', r'\footnotesize', r'\begin{tabular}{lrr}', r'\toprule', r'Model & Parameters & Time (s) \\', r'\midrule']
for mo in ['FARXG', 'SAFE', 'FLOATX', 'TimeXer', 'TimeMixer', 'SegRNN', 'PatchTST', 'iTransformer', 'DLinear']:
    f = f'{RES}/QLD_p1/info_{mo}_s0.json'
    if os.path.exists(f):
        i = json.load(open(f)); L.append(f"{mo} & {int(i.get('n_params', 0)):,} & {i['time']:.0f} \\\\".replace(',', '{,}'))
L += [r'\bottomrule', r'\end{tabular}', r'\end{table}']; open('tab_cost.tex', 'w').write('\n'.join(L))
# ---------- interpretation figure
d = b.dir; at = np.load(f'{d}/attn_SAFE_s0.npy').mean(-1); ro = np.load(f'{d}/route_SAFE_s0.npy'); ga = np.load(f'{d}/gate_SAFE_s0.npy')
_sp = json.load(open(f'{RES}/sips_QLD.json'))['lags']; toks = (['anchor'] + [f'd-{l}' for l in _sp] + ['d-364'])[:at.shape[1]]; ty = b.types
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Liberation Serif', 'DejaVu Serif'], 'mathtext.fontset': 'stix', 'pdf.fonttype': 42, 'axes.unicode_minus': True})
fig, ax = plt.subplots(1, 3, figsize=(3.5, 1.75), gridspec_kw=dict(width_ratios=[1.35, 1.0, 1.15], wspace=0.62, left=0.095, right=0.995, top=0.79, bottom=0.21))
cols = {'regular': '#64748b', 'holiday': '#b45309', 'festival': '#be123c'}; LB = {'festival': 'Christmas window', 'holiday': 'public holiday', 'regular': 'regular day'}
ty = {k: v for k, v in b.types.items() if k in cols}; w_ = 0.8 / len(ty)
for i, (k, v) in enumerate(ty.items()):
    ax[0].bar(np.arange(len(toks)) + i * w_, at[v].mean(0), w_, color=cols[k], label=LB[k])
    ax[1].bar(np.arange(ro.shape[1]) + i * w_, ro[v].mean(0), w_, color=cols[k])
    ax[2].plot(np.arange(ga.shape[1]) / 2, ga[v].mean(0), color=cols[k], lw=1.0)
ax[0].set_xticks(np.arange(len(toks)) + 0.4 - w_ / 2); ax[0].set_xticklabels([t_ if t_ == 'anchor' else '$d{-}' + t_[2:] + '$' for t_ in toks], fontsize=5.2, rotation=45, ha='right', rotation_mode='anchor'); ax[0].set_title('(a) tokens', fontsize=6.3, loc='left', pad=2); ax[0].set_ylabel('mean attention weight', fontsize=5.7, labelpad=1.5)
ax[1].set_xticks(np.arange(ro.shape[1]) + 0.4 - w_ / 2); ax[1].set_xticklabels([str(e + 1) for e in range(ro.shape[1])]); ax[1].set_xlabel('expert', fontsize=5.7, labelpad=1); ax[1].set_title('(b) experts', fontsize=6.3, loc='left', pad=2); ax[1].set_ylabel('mean routing weight', fontsize=5.7, labelpad=1.5)
ax[2].set_xticks([0, 6, 12, 18, 24]); ax[2].set_xlabel('hour of day', fontsize=5.7, labelpad=1); ax[2].set_title('(c) gate over the day', fontsize=6.3, loc='left', pad=2); ax[2].set_ylabel('mean gate value $g(t,c)$', fontsize=5.7, labelpad=1.5)
for a in ax: [s.set_visible(False) for s in (a.spines['top'], a.spines['right'])]; a.tick_params(labelsize=5.3, length=1.5, pad=1)
fig.legend(loc='upper center', ncol=3, fontsize=5.7, frameon=False, bbox_to_anchor=(0.5, 1.0), handlelength=1.2, columnspacing=1.4)
fig.savefig('fig_interp.pdf')
print(json.dumps({k: v for k, v in M.items()}, indent=0)[:1500])
# keep every single-column table within the column width
import glob as _g
for _f in _g.glob('tab_*.tex'):
    _s = open(_f).read()
    if 'adjustbox' not in _s and 'table*' not in _s:
        _s = _s.replace('\\begin{tabular}', '\\begin{adjustbox}{max width=\\columnwidth}\\begin{tabular}').replace('\\end{tabular}', '\\end{tabular}\\end{adjustbox}')
        open(_f, 'w').write(_s)

# ---------- cross-set analysis (PROTOCOL sections 7-8): MASE, average ranks, Friedman, Wilcoxon-Holm
from scipy import stats as _st
CM = ['SAFE', 'FARX', 'FARX14', 'FARXG', 'TimeXer', 'SegRNN', 'iTransformer', 'DLinear', 'CycleNet', 'SeasonalNaive']
mase = {}
for lab in labs:
    b_ = R[lab]['b']; row = {}
    for mo in CM:
        if mo == 'SAFE':
            sp_ = seeds(b_, 'SAFE')
            if sp_: row[mo] = float(np.mean([b_.metrics(p)['mase'] for p in sp_]))
            continue
        p_ = b_.load(mo)
        if p_ is not None: row[mo] = b_.metrics(p_)['mase']
    if len(row) == len(CM): mase[lab] = row
alls = list(mase); sysl = [l for l in alls if l != 'East Java 2023' and not (l == 'Victoria 2014' and 'VIC-L 2014' in alls)]
def avg_rank(ls): return {mo: float(np.mean([_st.rankdata([mase[l][k] for k in CM])[CM.index(mo)] for l in ls])) for mo in CM}
ra, rs = avg_rank(alls), avg_rank(sysl)
fr = _st.friedmanchisquare(*[[mase[l][mo] for l in sysl] for mo in CM]).pvalue if len(sysl) >= 3 else float('nan')
pw = {}
for mo in CM[1:]:
    dif = np.array([mase[l]['SAFE'] - mase[l][mo] for l in sysl])
    try: pw[mo] = float(_st.wilcoxon(dif).pvalue) if np.any(dif != 0) else 1.0
    except Exception: pw[mo] = 1.0
order_ = sorted(pw, key=pw.get); adj = {}; run_ = 0.0
for i_, mo in enumerate(order_): run_ = max(run_, min(1.0, pw[mo] * (len(order_) - i_))); adj[mo] = run_
nmx = {'FARXG': 'FARXG (annual)', 'FARX14': 'FARX14 (all lags)', 'SeasonalNaive': 'Seasonal naive', 'SAFE': r'\textbf{SAFE}'}
L = [r'\begin{table}[t]\centering\caption{Summary over the six systems. MCS: systems in the 10\% model confidence set; Beaten: systems where another model is significantly better (DM, 5\%); $p$: Wilcoxon test of SAFE.}\label{tab:rank}',
     r'\footnotesize\setlength{\tabcolsep}{3pt}', r'\begin{adjustbox}{max width=\columnwidth}\begin{tabular}{lcccc}', r'\toprule', r'Model & MASE & Rank & $p$ & $p_{\rm Holm}$ \\', r'\midrule']
for mo in sorted(CM, key=lambda k: rs[k]):
    L.append(f"{nmx.get(mo, mo)} & {np.mean([mase[l][mo] for l in alls]):.3f} & {rs[mo]:.2f} & " + ('--' if mo == 'SAFE' else f"{pw[mo]:.3f}") + ' & ' + ('--' if mo == 'SAFE' else f"{adj[mo]:.3f}") + r' \\\\')
L += [r'\bottomrule', r'\end{tabular}\end{adjustbox}', r'\end{table}']; open('tab_rank.tex', 'w').write('\n'.join(L))
# SAFE against its anchor, set by set
nb_, nk_, nw_ = 0, 0, 0
for lab in labs:
    d = R[lab]
    if 'safe' not in d: continue
    anc_ = S[lab]['rows'][d['A']]['score']; bs_ = json.load(open(f"{d['b'].dir}/info_SAFE_s0.json"))['best_step']
    if d['safe']['score'] < anc_ and d['p_anchor'] < 0.05: nb_ += 1
    elif d['safe']['score'] > anc_ and d['p_anchor'] < 0.05: nw_ += 1
    if bs_ == 0: nk_ += 1
best_rank = min(rs, key=rs.get)
extra = dict(NSys=str(len(sysl)), NSetsRank=str(len(alls)), NModelsRank=str(len(CM)), SAFErank=f"{rs['SAFE']:.2f}", SAFErankAll=f"{ra['SAFE']:.2f}", BestRankModel=best_rank.replace('SeasonalNaive', 'seasonal naive'),
             BestRank=f"{rs[best_rank]:.2f}", FriedmanP=f"{fr:.3f}", NSafeBetter=str(nb_), NSafeKept=str(nk_), NSafeWorse=str(nw_), MinHolm=f"{min(adj.values()):.3f}")
exp_, nets_ = ['SAFE', 'FARX', 'FARX14', 'FARXG'], ['TimeXer', 'SegRNN', 'iTransformer', 'DLinear', 'CycleNet']
ordr = sorted(CM, key=lambda k_: rs[k_]); pos_ = ordr.index('SAFE'); mm_ = {mo: float(np.mean([mase[l][mo] for l in alls])) for mo in CM}
nmr = lambda k_: {'SeasonalNaive': 'the seasonal naive'}.get(k_, k_)
tie_ = abs(rs[ordr[0]] - rs[ordr[1]]) < 5e-3 and 'SAFE' in ordr[:2]
sent = (f"SAFE and {nmr([k_ for k_ in ordr[:2] if k_ != 'SAFE'][0])} share the best average rank over systems ({rs['SAFE']:.2f})" if tie_ else f"{nmr(ordr[0])} has the best average rank over systems ({rs[ordr[0]]:.2f})")
if tie_: pass
elif ordr[0] != 'SAFE': sent += f", SAFE the {['best', 'second', 'third', 'fourth', 'fifth', 'sixth', 'seventh', 'eighth', 'ninth', 'tenth'][pos_]} ({rs['SAFE']:.2f})"
else: sent += f", followed by {nmr(ordr[1])} ({rs[ordr[1]]:.2f})"
allabove = max(rs[e_] for e_ in exp_) < min(rs[n_] for n_ in nets_)
if allabove: sent += '; SAFE and every screened expert rank above every network'
lowest = min(mm_, key=mm_.get) == 'SAFE'
if lowest: sent += f"; SAFE has the lowest mean MASE ({mm_['SAFE']:.3f})"
nbeat = sum(1 for l in labs if 'safe' in R[l] and R[l]['safe']['score'] < S[l]['rows'][R[l]['bn']]['score'])
extra.update(RankSentence=sent + '.', FriedmanText=('$<0.001$' if fr < 0.001 else f'$={fr:.3f}$'), NSafeBeatNet=str(nbeat), AllAbove=str(int(allabove)), SafeLowest=str(int(lowest)))
open('numbers.tex', 'a').write(''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k, v in extra.items()))
# screening table for all sets
Lg = json.load(open(f'{RES}/sips_long.json'))
L = [r'\begin{table}[t]\centering\caption{Lags selected by SIPS and SIPS-L, and the anchor chosen on validation.}\label{tab:screen}', r'\footnotesize\setlength{\tabcolsep}{3pt}', r'\begin{adjustbox}{max width=\columnwidth}\begin{tabular}{llll}', r'\toprule', r'Set & SIPS lags & SIPS-L & Anchor \\', r'\midrule']
for name, Y, lab, sh_, key in SETS:
    if lab not in labs: continue
    sp_ = json.load(open(f"{RES}/sips_{name}{'' if not Y or Y == 2024 else f'_y{Y}'}.json")); kk = f'{name}_{Y or 2024}'
    sl = ', '.join(k for k, v in Lg.get(kk, {}).items() if v.get('selected')) or ('none' if kk in Lg else 'n/a')
    L.append(f"{sh_} & $\\{{{','.join(map(str, sp_['lags']))}\\}}$ & {sl} & {R[lab]['A']} \\\\")
L += [r'\bottomrule', r'\end{tabular}\end{adjustbox}', r'\end{table}']; open('tab_screen.tex', 'w').write('\n'.join(L))
print('rank table over', alls, 'systems', sysl, extra)

# ---------- interval macros and Benjamini-Yekutieli sensitivity (supplementary)
import sys as _sys
from sips import bh as _bh
cs = [R[l]['pi_conf'][0] for l in labs if 'pi_conf' in R[l]]; ce = [R[l]['pi_exp'][0] for l in labs if 'pi_exp' in R[l]]
nn = sum(R[l]['pi_exp'][1] < R[l]['pi_conf'][1] for l in labs if 'pi_conf' in R[l])
open('numbers.tex', 'a').write(''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k, v in dict(CovMin=f'{min(cs):.0f}', CovMax=f'{max(cs):.0f}', CovEMin=f'{min(ce):.0f}', CovEMax=f'{max(ce):.0f}', NNarrow=str(nn), NPI=str(len(cs))).items()))
def _sel(pi, pv, q, mass=0.95, kmax=8):
    pi = np.abs(np.array(pi)); cand = np.where(_bh(np.array(pv), q))[0]
    if len(cand) == 0: cand = np.array([int(np.argmax(pi))])
    o = cand[np.argsort(-pi[cand])]; cm = np.cumsum(pi[o]) / pi[o].sum()
    return (np.sort(o[:min(int(np.searchsorted(cm, mass) + 1), kmax)]) + 1).tolist()
L = [r'\begin{table}[t]\centering\caption{Screening under Benjamini--Hochberg (BH) and Benjamini--Yekutieli (BY) control at $q=0.05$.}\label{tab:by}', r'\footnotesize', r'\begin{tabular}{lllll}', r'\toprule', r'Set & SIPS, BH & SIPS, BY & SIPS-L, BH & SIPS-L, BY \\', r'\midrule']
for name, Y, lab, sh_, key in SETS:
    if lab not in labs: continue
    p_ = json.load(open(f"{RES}/sips_{name}{'' if not Y or Y == 2024 else f'_y{Y}'}.json"))['per'][0]; J_ = len(p_['pi']); cJ = sum(1 / i for i in range(1, J_ + 1))
    g_ = Lg.get(f'{name}_{Y or 2024}', {}); ks = list(g_); pv = np.array([g_[k]['p'] for k in ks]) if ks else np.array([])
    cL = sum(1 / i for i in range(1, len(ks) + 1)) if ks else 1
    f_ = lambda q_: (', '.join(k for k, s_ in zip(ks, _bh(pv, q_)) if s_) or 'none') if ks else 'n/a'
    fmt = lambda x: '$\\{' + ','.join(map(str, x)) + '\\}$'
    L.append(f"{sh_} & {fmt(_sel(p_['pi'], p_['pval'], 0.05))} & {fmt(_sel(p_['pi'], p_['pval'], 0.05 / cJ))} & {f_(0.05)} & {f_(0.05 / cL)} \\\\")
L += [r'\bottomrule', r'\end{tabular}', r'\end{table}']; open('tab_by.tex', 'w').write('\n'.join(L))

# ---------- figure: scaled errors by test set and average ranks over systems
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Liberation Serif', 'DejaVu Serif'], 'mathtext.fontset': 'stix', 'pdf.fonttype': 42, 'axes.unicode_minus': True})
ordm = sorted(CM, key=lambda k_: rs[k_]); Mx = np.array([[mase[l][mo] for l in alls] for mo in ordm]); rel = Mx / Mx.min(0, keepdims=True)
figr, axr = plt.subplots(1, 1, figsize=(3.5, 2.5), gridspec_kw=dict(left=0.33, right=0.99, top=0.92, bottom=0.03))
mval = lambda l, mo: mase[l][R[l]['A']] if mo == 'ANCHOR' else mase[l][mo]
ordm = sorted(list(CM) + ['ANCHOR'], key=lambda k_: np.mean([mval(l, k_) for l in alls])); Mx = np.array([[mval(l, mo) for l in alls] + [np.mean([mval(l, mo) for l in alls])] for mo in ordm]); rel = Mx / Mx.min(0, keepdims=True)
anc_mean = float(np.mean([mval(l, 'ANCHOR') for l in alls])); safe_mean = float(np.mean([mase[l]['SAFE'] for l in alls]))
open('numbers.tex', 'a').write('\\newcommand{\\AncValMean}{%.3f}\n\\newcommand{\\AncValRed}{%.1f}\n\\newcommand{\\SafeBeatsAncVal}{%d}\n' % (anc_mean, 100 * (1 - safe_mean / anc_mean), sum(mase[l]['SAFE'] < mval(l, 'ANCHOR') for l in alls)))
print('ANCHOR row', [round(mval(l, 'ANCHOR'), 3) for l in alls], round(anc_mean, 4), round(safe_mean, 4))
axr.imshow(np.clip(rel, 1, 1.25), cmap='YlOrRd', aspect='auto', vmin=1, vmax=1.25)
for i_ in range(len(ordm)):
    for j_ in range(Mx.shape[1]): axr.text(j_, i_, f'{Mx[i_, j_]:.2f}' if Mx[i_, j_] >= 1 else f'{Mx[i_, j_]:.3f}', ha='center', va='center', fontsize=5.4, color='k' if rel[i_, j_] < 1.2 else 'w', fontweight='bold' if rel[i_, j_] == 1 else 'normal')
axr.axvline(len(alls) - 0.5, color='white', lw=2.5)
lab2 = {'FARXG': 'FARXG (annual)', 'FARX14': 'FARX14 (all lags)', 'SeasonalNaive': 'Seasonal naive', 'ANCHOR': 'Anchor (validation choice)'}
axr.set_xticks(range(len(alls) + 1)); axr.set_xticklabels([short[l] for l in alls] + ['Mean'], fontsize=5.8); axr.xaxis.tick_top(); axr.set_yticks(range(len(ordm))); axr.set_yticklabels([lab2.get(mo, mo) for mo in ordm], fontsize=5.8)
for tl in axr.get_yticklabels():
    if tl.get_text() == 'SAFE': tl.set_color('#c0392b'); tl.set_fontweight('bold')
    if tl.get_text().startswith('Anchor'): tl.set_fontstyle('italic')
axr.tick_params(length=0, pad=1.5); [s_.set_visible(False) for s_ in axr.spines.values()]
figr.savefig('fig_rank.pdf')

# ---------- sentences that replace the former supplementary tables
nbysame, nl, nlk = 0, 0, 0
for name, Y, lab, sh_, key in SETS:
    if lab not in labs: continue
    p_ = json.load(open(f"{RES}/sips_{name}{'' if not Y or Y == 2024 else f'_y{Y}'}.json"))['per'][0]; cJ = sum(1 / i for i in range(1, len(p_['pi']) + 1))
    nbysame += int(_sel(p_['pi'], p_['pval'], 0.05) == _sel(p_['pi'], p_['pval'], 0.05 / cJ))
    g_ = Lg.get(f'{name}_{Y or 2024}', {}); ks = list(g_)
    if ks:
        pv = np.array([g_[k]['p'] for k in ks]); cL = sum(1 / i for i in range(1, len(ks) + 1)); bh_, by_ = _bh(pv, 0.05), _bh(pv, 0.05 / cL)
        nl += int(np.sum(bh_)); nlk += int(np.sum(by_ & bh_))
a1 = json.load(open(f'{RES}/analysis_p1.json'))
sens = f"Over 27 settings of the FDR level, the mass threshold and the maximum number of lags, SIPS returns {len(a1['VIC'])} distinct lag sets on the short Victorian history."
ci = {mo: json.load(open(f'{RES}/QLD_p1/info_{mo}_s0.json')) for mo in ['SAFE', 'TimeXer', 'SegRNN', 'iTransformer', 'DLinear', 'CycleNet']}
nt = [ci[k]['time'] for k in ci if k != 'SAFE']; npar = [ci[k]['n_params'] for k in ci if k != 'SAFE']
fmtn = lambda v: f"{int(v):,}".replace(',', '{,}')
_rows = json.load(open(f'{RES}/cost/cost_summary.json'))['rows']; _safe = [r_['n_params'] for r_ in _rows if r_['model'] == 'SAFE']
_hh = [r_['n_params'] for r_ in _rows if r_['system'] != 'ES' and r_['model'] != 'SAFE']; _es = sorted([r_ for r_ in _rows if r_['system'] == 'ES' and r_['model'] != 'SAFE'], key=lambda r_: r_['n_params'])
_anc = [json.load(open(f'{RES}/{s_}_p1/info_{m_}_s0.json'))['n_params'] for s_ in ['NSW', 'QLD', 'SA', 'TAS', 'VICL', 'ES'] for m_ in ['FARX', 'FARXG'] if os.path.exists(f'{RES}/{s_}_p1/info_{m_}_s0.json')]
cost = (f"Table~\\ref{{tab:params}} lists the numbers of parameters: SAFE ({fmtn(max(_safe))}) is smaller than every network on the half-hourly systems, and on hourly Spain only {_es[0]['model']} is smaller; "
        f"its anchor, FARX or FARXG, is a closed-form ridge fit with {fmtn(min(_anc))}--{fmtn(max(_anc))} coefficients.")
bys = f"the SIPS lag set is unchanged on {nbysame} of {len(labs)} systems, and {nlk} of the {nl} SIPS-L discoveries remain."
open('numbers.tex', 'a').write(''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k, v in dict(SensSentence=sens, CostSentence=cost, BYSentence=bys).items()))

# ---------- history length: the same AEMO series with six or two training years
import bench as _bn
rows_, kept6, kept2, g6, g2 = [], 0, 0, [], []
for lab, k2, nm_ in [('NSW 2014', 'NSW2y', 'NSW'), ('QLD 2014', 'QLD2y', 'QLD'), ('SA 2014', 'SA2y', 'SA'), ('TAS 2014', 'TAS2y', 'TAS'), ('VIC-L 2014', 'VICL2y', 'VIC')]:
    d_ = R[lab]; up6 = json.load(open(f"{d_['b'].dir}/info_SAFE_s0.json"))['best_step']; a6 = S[lab]['rows'][d_['A']]['score']; s6_ = d_['safe']['score']
    dir2 = f'{RES}/{k2}_p1'
    if not os.path.exists(f'{dir2}/pred_SAFE_s0.npy'): continue
    b2 = _bn.Bench(k2); an2 = json.load(open(f'{dir2}/anchor.json'))['anchor']; a2 = b2.metrics(b2.load(an2))['score']; s2_ = b2.metrics(b2.load('SAFE'))['score']
    up2 = json.load(open(f'{dir2}/info_SAFE_s0.json'))['best_step']
    gg6, gg2 = 100 * (1 - s6_ / a6), 100 * (1 - s2_ / a2); g6.append(gg6); g2.append(gg2); kept6 += up6 > 0; kept2 += up2 > 0
    rows_.append(f"{nm_} & {up6} & {up2} & {gg6:.2f} & {gg2:.2f} \\\\".replace("& -", "& $-$"))
L = [r'\begin{table}[t]\centering\caption{History length}\label{tab:short}', r'\footnotesize\setlength{\tabcolsep}{4pt}', r'\begin{tabular}{lcccc}', r'\toprule', r'& \multicolumn{2}{c}{Update} & \multicolumn{2}{c}{Gain (\%)} \\', r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}', r'Set & 6 years & 2 years & 6 years & 2 years \\', r'\midrule'] + rows_ + [r'\bottomrule', r'\end{tabular}', r'\par\vspace{2pt}\parbox{\columnwidth}{\scriptsize\raggedright Same AEMO series with six (2007--2012) or two (2011--2012) training years. Update: training update selected on validation (0: SAFE equals its anchor). Gain: MAPE reduction of SAFE over its anchor.}', r'\end{table}']
open('tab_short.tex', 'w').write('\n'.join(L))
if g2: open('numbers.tex', 'a').write(''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k, v in dict(HKeptSix=str(kept6), HKeptTwo=str(kept2), HNsys=str(len(g2)), HGainSix=f'{np.mean(g6):.2f}', HGainTwo=f'{np.mean(g2):.2f}'.replace('-', '$-$'), HNegTwo=str(sum(g < 0 for g in g2))).items()))
print('HISTORY', rows_, kept6, kept2, np.mean(g6) if g6 else None, np.mean(g2) if g2 else None)

# ---------- model confidence sets with SAFE (PROTOCOL section 9a), seed variability, two-system ablation
from post import mcs as _mcs
inm = []
for lab in labs:
    b_ = R[lab]['b']; LL = []
    for mo in CM:
        LL.append(mdaily(b_, seeds(b_, 'SAFE')) if mo == 'SAFE' else b_.daily(b_.load(mo)))
    pv_ = _mcs(np.stack(LL, 1)); inm.append(bool(pv_[CM.index('SAFE')] >= 0.10))
sds = [R[l]['safe_sd'] for l in labs if 'safe_sd' in R[l]]; nseed = min(R[l]['ns'] for l in labs if 'ns' in R[l])
open('numbers.tex', 'a').write(''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k, v in dict(SafeMCS=str(sum(inm)), SafeSeedsMin=str(nseed), SafeSDmax=f'{max(sds):.2f}').items()))
AB = [('SAFE', 'full model'), ('SAFE-noatok', 'no anchor token'), ('SAFE-noann', 'no one-year-back token'), ('SAFE-nomoe', 'one correction head (no MoE)'), ('SAFE-nogate', 'no correction gate'), ('SAFE-noattn', 'no lag attention'), ('SAFE-nocf', 'in-sample anchor (no cross-fitting)')]
bE, bQ = R['VIC-L 2014']['b'], R['QLD 2014']['b']
def cell(b_, tag):
    p_ = b_.load(tag)
    if p_ is None: return '--', '--'
    return num(b_.metrics(p_)['mape']), str(json.load(open(f'{b_.dir}/info_{tag}_s0.json'))['best_step'])
L = [r'\begin{table}[t]\centering\caption{Ablation of SAFE (seed 0) on two systems: MAPE (\%) and the update selected on validation (0: the anchor is kept).}\label{tab:abl}', r'\footnotesize\setlength{\tabcolsep}{3pt}', r'\begin{adjustbox}{max width=\columnwidth}\begin{tabular}{lcccc}', r'\toprule', r'& \multicolumn{2}{c}{VIC} & \multicolumn{2}{c}{QLD} \\', r'Variant & MAPE & Update & MAPE & Update \\', r'\midrule']
for tag, lab_ in AB:
    e_, q_ = cell(bE, tag), cell(bQ, tag); L.append(f"{lab_} & {e_[0]} & {e_[1]} & {q_[0]} & {q_[1]} \\\\")
L += [r'\bottomrule', r'\end{tabular}\end{adjustbox}', r'\end{table}']; open('tab_abl.tex', 'w').write('\n'.join(L))
print('MCS includes SAFE on', sum(inm), 'of', len(inm), '| seeds min', nseed, '| seed sd max', max(sds))
print('EXACT mean MASE:', {mo_: round(float(np.mean([mase[l][mo_] for l in alls])), 5) for mo_ in ['SAFE', 'FARXG', 'FARX14', 'FARX']})
# ---------- pairwise DM tests and MCS membership for every model (robustness of the ranking)
PW = {mo: {'beaten': 0, 'mcs': 0} for mo in CM}
for lab in labs:
    b_ = R[lab]['b']; LL = {mo: (mdaily(b_, seeds(b_, 'SAFE')) if mo == 'SAFE' else b_.daily(b_.load(mo))) for mo in CM}
    pv_ = _mcs(np.stack([LL[mo] for mo in CM], 1))
    for i_, mo in enumerate(CM):
        PW[mo]['mcs'] += int(pv_[i_] >= 0.10)
        PW[mo]['beaten'] += int(any(dm_test(LL[o_], LL[mo])[1] < 0.05 and LL[o_].mean() < LL[mo].mean() for o_ in CM if o_ != mo))
print('ROBUST', {mo: (PW[mo]['mcs'], PW[mo]['beaten']) for mo in CM})

# ---------- error correlation between the expert and each network (Proposition 7)
_rh, _lm = [], []
for lab in labs:
    b_ = R[lab]['b']; ee_ = (b_.load(S[lab]['expert']) - b_.yz).ravel()
    for X in ['TimeXer', 'SegRNN', 'iTransformer', 'DLinear', 'CycleNet']:
        p_ = b_.load(X)
        if p_ is not None: en_ = (p_ - b_.yz).ravel(); _rh.append(float(np.corrcoef(ee_, en_)[0, 1])); _lm.append(float(en_.std() / ee_.std()))
open('numbers.tex', 'a').write(''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k, v in dict(CorrMin=f'{min(_rh):.2f}', CorrMax=f'{max(_rh):.2f}', CorrMed=f'{np.median(_rh):.2f}', LamMaxPct=f'{100 * max(abs(1 - x) for x in _lm):.0f}', NEqBeat=str(sum(r_ < (3 - l_ * l_) / (2 * l_) for r_, l_ in zip(_rh, _lm))), NPairsCorr=str(len(_rh))).items()))
# ---------- fair combination: expert averaged with the network chosen on validation, against SAFE
cb_w, cb_s = 0, 0
for lab in labs:
    b_ = R[lab]['b']; E_ = S[lab]['expert']; fe_, ve_ = b_.load(E_), b_.load(E_, 'vpred'); res_ = []
    for X in ['TimeXer', 'SegRNN', 'iTransformer', 'DLinear', 'CycleNet']:
        fx_, vx_ = b_.load(X), b_.load(X, 'vpred')
        if fx_ is not None and vx_ is not None: res_.append((float(((0.5 * (ve_ + vx_) - b_.yvz) ** 2).mean()), 0.5 * (fe_ + fx_)))
    cv_ = min(res_, key=lambda r_: r_[0])[1]; lc_, ls_ = b_.daily(cv_), mdaily(b_, seeds(b_, 'SAFE'))
    cb_w += b_.metrics(cv_)['score'] < R[lab]['safe']['score']; cb_s += dm_test(ls_, lc_)[1] < 0.05 and lc_.mean() < ls_.mean()
open('numbers.tex', 'a').write(f'\\newcommand{{\\CombBeatsSafe}}{{{cb_w}}}\n\\newcommand{{\\CombSigSafe}}{{{cb_s}}}\n'); print('fair combination beats SAFE on', cb_w, 'significantly on', cb_s)
# ---------- foundation models: macros; rank table with MCS and DM-beaten columns
cleanbest = {l: min(S[l]['rows'][mo]['score'] for mo in S[l]['rows'] if mo in models and mo != 'SeasonalNaive') for l in labs}
cleanbest = {l: min(cleanbest[l], R[l]['safe']['score']) for l in labs}
tf_ = [TSF['TimesFM25'][LABSYS[l]]['mape'] for l in labs]; ch_ = [TSF['Chronos2'][LABSYS[l]]['mape'] for l in labs]; rat = [cleanbest[l] / TSF['TimesFM25'][LABSYS[l]]['mape'] for l in labs]
bsafe = []
for lab in labs:
    b_ = R[lab]['b']; LL = {mo: (mdaily(b_, seeds(b_, 'SAFE')) if mo == 'SAFE' else b_.daily(b_.load(mo))) for mo in CM}
    bsafe += [(short[lab], nmx.get(o_, o_)) for o_ in CM if o_ != 'SAFE' and dm_test(LL[o_], LL['SAFE'])[1] < 0.05 and LL[o_].mean() < LL['SAFE'].mean()]
print('SAFE beaten by:', bsafe)
M2 = dict(TFmin=f'{min(tf_):.2f}', TFmax=f'{max(tf_):.2f}', CHmin=f'{min(ch_):.2f}', CHmax=f'{max(ch_):.2f}', TFratioMin=f'{min(rat):.1f}', TFratioMax=f'{max(rat):.1f}',
          TFVIC=f"{TSF['TimesFM25']['VICL']['mape']:.2f}", NSafeBeatsCh=str(sum(R[l]['safe']['score'] < TSF['Chronos2'][LABSYS[l]]['mape'] for l in labs)),
          SafeBeatenText=('never' if not bsafe else ('once, by ' + bsafe[0][1] + ' on ' + bsafe[0][0] if len(bsafe) == 1 else f'on {len(set(s for s, _ in bsafe))} systems')))
open('numbers.tex', 'a').write(''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k, v in M2.items()))
ordx = sorted(CM, key=lambda k_: rs[k_])
L = [r'\begin{table}[t]\centering\caption{Across the six systems: mean MASE; average rank; number of systems on which the model is in the 10\% model confidence set (MCS) and on which another model is significantly more accurate (Diebold--Mariano, 5\%); Wilcoxon signed-rank tests of SAFE against each model, raw and Holm-adjusted.}\label{tab:rank}', r'\footnotesize\setlength{\tabcolsep}{2.6pt}', r'\begin{adjustbox}{max width=\columnwidth}\begin{tabular}{lcccccc}', r'\toprule', r'Model & MASE & Rank & MCS & Beaten & $p$ & $p_{\rm Holm}$ \\', r'\midrule']
for mo in ordx:
    nm_ = r'\textbf{SAFE}' if mo == 'SAFE' else nmx.get(mo, mo)
    L.append(f"{nm_} & {np.mean([mase[l][mo] for l in alls]):.3f} & {rs[mo]:.2f} & {PW[mo]['mcs']} & {PW[mo]['beaten']} & " + ('--' if mo == 'SAFE' else f"{pw[mo]:.3f}") + ' & ' + ('--' if mo == 'SAFE' else f"{adj[mo]:.3f}") + r' \\')
L += [r'\bottomrule', r'\end{tabular}\end{adjustbox}', r'\end{table}']; open('tab_rank.tex', 'w').write('\n'.join(L))
print('TSFM macros', M2)

# ---------- rare regimes on all six systems, and the positive summary numbers
hl = {}; L = [r'\begin{table}[t]\centering\caption{MAPE (\%) on public holidays and in the Christmas window.}\label{tab:days}', r'\footnotesize\setlength{\tabcolsep}{3pt}', r'\begin{adjustbox}{max width=\columnwidth}\begin{tabular}{lcccccc}', r'\toprule', r'& \multicolumn{3}{c}{Public holidays} & \multicolumn{3}{c}{Christmas window} \\', r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}', r'Set & Anchor & Net & SAFE & Anchor & Net & SAFE \\', r'\midrule']
for lab in labs:
    d = R[lab]; a_ = S[lab]['rows'][d['A']]; n_ = S[lab]['rows'][d['bn']]; sf = d['safe']; row = []
    for ty in ['holiday', 'festival']:
        v = [a_[ty], n_[ty], sf[ty]]; hl.setdefault(ty, []).append(v); mn = min(v)
        row += [(r'\textbf{' + f'{x:.2f}' + '}') if x == mn else f'{x:.2f}' for x in v]
    L.append(short[lab] + ' & ' + ' & '.join(row) + r' \\')
mrow = []
for ty in ['holiday', 'festival']:
    mv = np.mean(hl[ty], 0); mn = mv.min(); mrow += [(r'\textbf{' + f'{x:.2f}' + '}') if x == mn else f'{x:.2f}' for x in mv]
L += [r'\midrule', 'Mean & ' + ' & '.join(mrow) + r' \\', r'\bottomrule', r'\end{tabular}\end{adjustbox}', r'\end{table}']; open('tab_days.tex', 'w').write('\n'.join(L))
hm = np.mean(hl['holiday'], 0); red_ = {short[l]: 100 * (1 - R[l]['safe']['holiday'] / S[l]['rows'][R[l]['A']]['holiday']) for l in labs}
gain_ = [1 - R[l]['safe']['mase'] / S[l]['rows'][R[l]['A']]['mase'] for l in labs]; import scipy.stats as st_
netred = {mo: 100 * np.mean([1 - mase[l]['SAFE'] / mase[l][mo] for l in labs]) for mo in ['TimeXer', 'SegRNN', 'iTransformer', 'DLinear', 'CycleNet']}
M3 = dict(HolAnc=f'{hm[0]:.2f}', HolNet=f'{hm[1]:.2f}', HolSAFE=f'{hm[2]:.2f}', HolNSWred=f"{red_['NSW']:.0f}", HolQLDred=f"{red_['QLD']:.0f}",
          SafeAncK=str(sum(g > 0 for g in gain_)), SafeAncP=f'{st_.binomtest(sum(g > 0 for g in gain_), len(gain_)).pvalue:.3f}', SafeAncMed=f'{100 * np.median(gain_):.1f}',
          NetRedMin=f'{min(netred.values()):.1f}', NetRedMax=f'{max(netred.values()):.1f}')
open('numbers.tex', 'a').write(''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k, v in M3.items())); print('POS', M3)

# ---------- short captions with notes under the tables
CAPN = {'tab_single.tex': ('Day-ahead MAPE (\\%)', 'FARX: functional autoregression with exogenous calendar variables; FARXG: FARX with the Gregorian-year (364-day) lag; FARX14: FARX on lags 1--14. These models and SAFE are introduced in this paper. Bold: best; underlined: second.'),
        'tab_rank.tex': ('Summary over the six systems', 'MASE: mean over systems. Rank: average rank. In MCS: systems (of six) on which the model is in the 10\\% model confidence set. Sig.\\ inferior: systems on which another model is significantly more accurate (DM test, 5\\%). $p$, $p_{\\rm Holm}$: Wilcoxon signed-rank test of SAFE against the model, raw and Holm-adjusted.'),
        'tab_comb.tex': ('Combining the screened expert with a network', 'Best net: best network on the test year (chosen ex post). Net$\\oplus$expert: equal-weight average of the expert and the best such combination. Gain: median MAPE reduction of the networks; Sig.: networks improved significantly (DM test, 5\\%).'),
        'tab_days.tex': ('MAPE (\\%) on rare days', 'Net: best network on the test year. Christmas window: the 15 days around Christmas and New Year. Bold: lowest.'),
        'tab_horizon.tex': ('MAPE (\\%) one to seven days ahead', 'Mean over horizons of one to seven days, recursive forecasts. Best net and Net$\\oplus$expert: best on the test year, as in Table~\\ref{tab:comb}.'),
        'tab_pi.tex': ('Central 80\\% prediction intervals', 'Cov.: empirical coverage (\\%); width: mean width relative to the load (\\%).'),
        'tab_abl.tex': ('Ablation of SAFE', 'MAPE (\\%) and the training update selected on validation (0: SAFE equals its anchor).'),
        'tab_screen.tex': ('Selected lags and anchor', 'SIPS: short lags; SIPS-L: long lags (days); anchor chosen on validation, FARXG with and FARX without the 364-day lag.')}
for fn_, (cap_, note_) in CAPN.items():
    if not os.path.exists(fn_): continue
    s_ = open(fn_).read(); k_ = s_.find('\\caption{'); e_ = s_.find('}\\label{', k_)
    if k_ < 0 or e_ < 0: print('caption not found', fn_); continue
    s_ = s_[:k_] + '\\caption{' + cap_ + s_[e_:]
    env_ = 'table*' if '\\begin{table*}' in s_ else 'table'; wd_ = '\\textwidth' if env_ == 'table*' else '\\columnwidth'
    s_ = s_.replace('\\end{' + env_ + '}', '\\par\\vspace{2pt}\\parbox{' + wd_ + '}{\\scriptsize\\raggedright ' + note_ + '}\n\\end{' + env_ + '}')
    if fn_ == 'tab_rank.tex': s_ = s_.replace('Model & MASE & Rank & MCS & Beaten & $p$ & $p_{\\rm Holm}$', 'Model & MASE & Rank & In MCS & Sig.\\ inferior & $p$ & $p_{\\rm Holm}$')
    open(fn_, 'w').write(s_)

# ---------- web figures and README for the GitHub repository (large type, sized for ~900 px display)
import matplotlib.patches as mpatches, re as _re
WEB = os.environ.get('SAFE_ASSETS', 'docs/assets'); README_PATH = os.environ.get('SAFE_README', 'README.md')
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans'], 'mathtext.fontset': 'dejavusans', 'axes.unicode_minus': True})
def _clean(a):
    for s_ in ('top', 'right'): a.spines[s_].set_visible(False)
mvw = lambda l, mo: mase[l][R[l]['A']] if mo == 'ANCHOR' else mase[l][mo]
ow = sorted(list(CM) + ['ANCHOR'], key=lambda k_: np.mean([mvw(l, k_) for l in alls])); Mw = np.array([[mvw(l, mo) for l in alls] + [np.mean([mvw(l, mo) for l in alls])] for mo in ow]); rw = Mw / Mw.min(0, keepdims=True)
fig, ax = plt.subplots(figsize=(10, 5.6), dpi=160); fig.subplots_adjust(left=0.25, right=0.99, top=0.91, bottom=0.02)
ax.imshow(np.clip(rw, 1, 1.25), cmap='YlOrRd', aspect='auto', vmin=1, vmax=1.25)
for i_ in range(len(ow)):
    for j_ in range(Mw.shape[1]): ax.text(j_, i_, f'{Mw[i_, j_]:.2f}' if Mw[i_, j_] >= 1 else f'{Mw[i_, j_]:.3f}', ha='center', va='center', fontsize=12, color='k' if rw[i_, j_] < 1.2 else 'w', fontweight='bold' if rw[i_, j_] == 1 else 'normal')
ax.axvline(len(alls) - 0.5, color='white', lw=4); ax.set_xticks(range(len(alls) + 1)); ax.set_xticklabels([short[l] for l in alls] + ['Mean'], fontsize=13); ax.xaxis.tick_top()
labw = {'FARXG': 'FARXG (annual lag)', 'FARX14': 'FARX14 (all lags)', 'SeasonalNaive': 'Seasonal naive', 'ANCHOR': 'Anchor (validation choice)'}
ax.set_yticks(range(len(ow))); ax.set_yticklabels([labw.get(mo, mo) for mo in ow], fontsize=13)
for tl in ax.get_yticklabels():
    if tl.get_text() == 'SAFE': tl.set_color('#c0392b'); tl.set_fontweight('bold')
    if tl.get_text().startswith('Anchor'): tl.set_fontstyle('italic')
ax.tick_params(length=0, pad=4); [s_.set_visible(False) for s_ in ax.spines.values()]
fig.savefig(f'{WEB}/mase.png', facecolor='white'); plt.close(fig)
hol = np.array(hl['holiday']); hnames = [short[l] for l in labs] + ['Mean']; hv = np.vstack([hol, hol.mean(0)])
fig, ax = plt.subplots(figsize=(10, 3.8), dpi=160); fig.subplots_adjust(left=0.08, right=0.99, top=0.83, bottom=0.11); xx = np.arange(len(hnames)); bw = 0.26
for k_, (lab_, col_) in enumerate([('anchor (FARX or FARXG)', '#aab7b8'), ('best network', '#5d6d7e'), ('SAFE', '#c0392b')]): ax.bar(xx + (k_ - 1) * bw, hv[:, k_], bw, color=col_, label=lab_)
ax.set_xticks(xx); ax.set_xticklabels(hnames, fontsize=13); ax.set_ylabel('MAPE on public holidays (%)', fontsize=12); ax.tick_params(labelsize=12); _clean(ax)
ax.legend(ncol=3, fontsize=12, frameon=False, loc='lower center', bbox_to_anchor=(0.5, 1.0)); fig.savefig(f'{WEB}/holidays.png', facecolor='white'); plt.close(fig)
dq = R['QLD 2014']['b']; at_ = np.load(f'{dq.dir}/attn_SAFE_s0.npy').mean(-1); ro_ = np.load(f'{dq.dir}/route_SAFE_s0.npy'); ga_ = np.load(f'{dq.dir}/gate_SAFE_s0.npy')
colw = {'regular': '#64748b', 'holiday': '#b45309', 'festival': '#be123c'}; LBw = {'regular': 'regular day', 'holiday': 'public holiday', 'festival': 'Christmas window'}
tyw = {k: v for k, v in dq.types.items() if k in colw}; spq = json.load(open(f'{RES}/sips_QLD.json'))['lags']; tk = (['anchor'] + [f'd-{l}' for l in spq] + ['d-364'])[:at_.shape[1]]
fig, axw = plt.subplots(1, 3, figsize=(11, 3.8), dpi=160, gridspec_kw=dict(width_ratios=[1.3, 1, 1.2], wspace=0.36, left=0.07, right=0.99, top=0.78, bottom=0.21)); w2 = 0.8 / len(tyw)
for i, (k, v) in enumerate(tyw.items()):
    axw[0].bar(np.arange(len(tk)) + i * w2, at_[v].mean(0), w2, color=colw[k], label=LBw[k]); axw[1].bar(np.arange(ro_.shape[1]) + i * w2, ro_[v].mean(0), w2, color=colw[k]); axw[2].plot(np.arange(ga_.shape[1]) / 2, ga_[v].mean(0), color=colw[k], lw=2.4)
axw[0].set_xticks(np.arange(len(tk)) + 0.4 - w2 / 2); axw[0].set_xticklabels(tk, rotation=30, ha='right'); axw[0].set_ylabel('mean attention weight', fontsize=12); axw[0].set_title('attention to tokens', fontsize=13, loc='left')
axw[1].set_xticks(np.arange(ro_.shape[1]) + 0.4 - w2 / 2); axw[1].set_xticklabels([str(e + 1) for e in range(ro_.shape[1])]); axw[1].set_xlabel('expert', fontsize=12); axw[1].set_ylabel('mean routing weight', fontsize=12); axw[1].set_title('routing to experts', fontsize=13, loc='left')
axw[2].set_xticks([0, 6, 12, 18, 24]); axw[2].set_xlabel('hour of day', fontsize=12); axw[2].set_ylabel('mean gate value', fontsize=12); axw[2].set_title('correction gate', fontsize=13, loc='left')
for a in axw: a.tick_params(labelsize=11.5); _clean(a)
fig.legend(loc='upper center', ncol=3, fontsize=12.5, frameon=False, bbox_to_anchor=(0.5, 1.0)); fig.savefig(f'{WEB}/interpretation.png', facecolor='white'); plt.close(fig)
if len(g6) == 5:
    fig, ax = plt.subplots(figsize=(10, 3.6), dpi=160); fig.subplots_adjust(left=0.09, right=0.99, top=0.83, bottom=0.11); xx = np.arange(5)
    ax.bar(xx - 0.2, g6, 0.38, color='#1e8449', label='six training years'); ax.bar(xx + 0.2, g2, 0.38, color='#e59866', label='two training years'); ax.axhline(0, color='k', lw=1)
    ax.set_xticks(xx); ax.set_xticklabels(['NSW', 'QLD', 'SA', 'TAS', 'VIC'], fontsize=13); ax.set_ylabel('MAPE gain over the anchor (%)', fontsize=12); ax.tick_params(labelsize=12); _clean(ax)
    ax.legend(ncol=2, fontsize=12, frameon=False, loc='lower center', bbox_to_anchor=(0.5, 1.0)); fig.savefig(f'{WEB}/history.png', facecolor='white'); plt.close(fig)
mac = dict(_re.findall(r'\\newcommand\{\\(\w+)\}\{([^}]*)\}', open('numbers.tex').read())); fx = lambda v: v.replace('$-$', '\u2212')
trows = '\n'.join(f"| {short[l]} | {S[l]['rows'][R[l]['A']]['score']:.2f} ({R[l]['A']}) | {S[l]['rows'][R[l]['bn']]['score']:.2f} ({R[l]['bn']}) | **{R[l]['safe']['score']:.2f}** | {100 * (1 - R[l]['safe']['score'] / S[l]['rows'][R[l]['A']]['score']):+.2f}% |" for l in labs)
README = f"""# SAFE — Statistically Anchored Functional Experts

Functional neural networks for forecasting multi-seasonal functional data, with daily electricity demand curves as the application.
SAFE screens the lag structure statistically, builds a closed-form functional anchor on it, and trains a functional neural network
that corrects the anchor only when the correction helps on validation data.

<p align="center"><img src="docs/assets/fig1_overview.png" width="100%" alt="SAFE overview"></p>
<p align="center"><sub>(I) daily curves · (II) lag screening with SIPS and SIPS-L · (III) the FARX / FARXG anchor · (IV) the functional neural correction · (V) anchor-fallback selection and evaluation. Click the figure to enlarge it.</sub></p>

## Highlights on six public power systems

- **Better than its statistical anchor on every system.** SAFE improves on the anchor chosen on validation on all six systems (sign test p = {mac['SafeAncP']}).
- **Ahead of recent neural forecasters.** Its mean scaled error is {mac['NetRedMin']}–{mac['NetRedMax']}% lower than that of each of TimeXer, SegRNN, iTransformer, DLinear and CycleNet.
- **The only neural model in the top group.** SAFE is in the 10% model confidence set on all six systems, together with the screened experts FARXG and FARX14.
- **Strongest on hard days.** On public holidays its mean error is {mac['HolSAFE']}%, against {mac['HolAnc']}% for its anchor and {mac['HolNet']}% for the best network.

## Results

<p align="center"><img src="docs/assets/mase.png" width="90%" alt="MASE matrix"></p>

Mean absolute scaled error on the test year (lower is better; bold: best per column). The anchor row is FARX or FARXG, whichever is better
on validation: it is the statistical model one can choose without seeing the test year, and SAFE improves on it in every column
(mean MASE {mac['AncValMean']} against {float(mac['AncValMean']) * (1 - float(mac['AncValRed']) / 100):.3f}).

Day-ahead MAPE (%) on the test year:

| System | Anchor | Best network | SAFE | SAFE vs anchor |
|---|---|---|---|---|
{trows}

<p align="center"><img src="docs/assets/holidays.png" width="90%" alt="holiday errors"></p>

On public holidays SAFE has the lowest mean error, with reductions of {mac['HolNSWred']}% (NSW) and {mac['HolQLDred']}% (QLD) against its anchor.

## Inside the network

<p align="center"><img src="docs/assets/interpretation.png" width="100%" alt="interpretation"></p>

On Queensland the anchor token and yesterday's curve receive most of the attention; on public holidays the routing spreads over the
experts and the correction gate opens wider during the day, where the anchor errors are largest.

## History length

<p align="center"><img src="docs/assets/history.png" width="90%" alt="history length"></p>

With six training years the correction improves on the anchor on all five Australian systems (mean {fx(mac['HGainSix'])}%); with two years its
gain vanishes or turns negative (mean {fx(mac['HGainTwo'])}%). SAFE is best used with several years of history.

## How it works

1. **SIPS** (SARIMA-implied π-weight screening) selects short lags from the autoregressive weights of a weekly seasonal ARIMA model of the
   daily aggregate, with false-discovery-rate (FDR) control; **SIPS-L** screens long lags (around one and two years) from its residuals.
2. **FARX / FARXG**, functional autoregressions with exogenous calendar terms on the screened lags (FARXG adds the 364-day lag), give a
   closed-form anchor; on training days it is cross-fitted.
3. A **functional neural network** (functional tokens, integral operators, calendar-queried time-of-day attention, calendar-routed experts and a
   gate) learns a correction of the anchor.
4. **Anchor-fallback selection**: early stopping includes update 0, where SAFE equals its anchor, so the network is kept only if it lowers
   the validation error. Split-conformal calibration gives 80% prediction bands.

## Repository layout

```
code/            data loaders, SIPS and SIPS-L, FARX experts, SAFE, neural baselines, drivers and benchmark
tools/           table and figure generator used for the paper and this README
results/         aggregate results only (screening statistics, benchmark summaries)
final_stage/     equal-budget tuning and five seeds for every model, for a larger machine
audit/           zero-shot check of foundation models, not part of the paper's comparison
docs/assets/     figures used in this README
```

## Quick start

```bash
pip install -r requirements.txt
./setup_baselines.sh                       # official Time-Series-Library and CycleNet code
export FLOAT_DATA=data FLOAT_RES=results FLOAT_TSLIB=tslib FLOAT_CYCLENET=cyclenet
python tools/get_data.py                   # public AEMO and Spanish data into data/

python code/run_set.py NSW QLD VICL SA TAS ES   # per system: SIPS, SIPS-L, experts, SAFE, networks
python code/run_set.py NSW2y QLD2y VICL2y SA2y TAS2y   # same systems with two training years (history length)
python code/bench.py                            # expert selection, combinations, tests, results/summary.json
python tools/cost.py                            # parameters, FLOPs, latency and update time of every model
```

## Data

All data are public.

| Systems | Source | Resolution |
|---|---|---|
| NSW, QLD, SA, TAS, VIC | AEMO demand 2007–2014, `tsibbledata/data-raw/vic_elec/<STATE>2015` | 30 min |
| same, short history | same files, training years 2011–2012 | 30 min |
| Spain | ENTSO-E total load 2015–2018 via the *darts* repository | 1 h |
"""
open(README_PATH, 'w').write(README); print('README written', len(README))

# ---------- parameter table, hour-of-day errors on rare days, holiday comparison with the fair combination
_pr = {}
for r_ in _rows: _pr.setdefault(r_['model'], {})['ES' if r_['system'] == 'ES' else 'HH'] = r_['n_params']
_ah = [json.load(open(f'{RES}/{s_}_p1/info_{m_}_s0.json'))['n_params'] for s_ in ['NSW', 'QLD', 'SA', 'TAS', 'VICL'] for m_ in ['FARX', 'FARXG'] if os.path.exists(f'{RES}/{s_}_p1/info_{m_}_s0.json')]
_ae = [json.load(open(f'{RES}/ES_p1/info_{m_}_s0.json'))['n_params'] for m_ in ['FARX', 'FARXG'] if os.path.exists(f'{RES}/ES_p1/info_{m_}_s0.json')]
L = [r'\begin{table}[t]\centering\caption{Number of parameters}\label{tab:params}', r'\footnotesize\setlength{\tabcolsep}{5pt}', r'\begin{tabular}{lrr}', r'\toprule', r'Model & Half-hourly & Spain \\', r'\midrule',
     r'\textbf{SAFE} & ' + fmtn(_pr['SAFE']['HH']) + ' & ' + fmtn(_pr['SAFE']['ES']) + r' \\', r'FARX, FARXG (anchor) & ' + fmtn(min(_ah)) + '--' + fmtn(max(_ah)) + ' & ' + fmtn(min(_ae)) + '--' + fmtn(max(_ae)) + r' \\', r'\midrule']
for mo in sorted([m_ for m_ in _pr if m_ != 'SAFE'], key=lambda m_: -_pr[m_]['HH']): L.append(f"{mo} & {fmtn(_pr[mo]['HH'])} & {fmtn(_pr[mo]['ES'])} \\\\")
L += [r'\bottomrule', r'\end{tabular}', r'\par\vspace{2pt}\parbox{\columnwidth}{\scriptsize\raggedright Half-hourly: NSW, QLD, SA, TAS and VIC ($m=48$); Spain: $m=24$. The anchor coefficients are estimated in closed form.}', r'\end{table}']
open('tab_params.tex', 'w').write('\n'.join(L))
prof = {k: {'holiday': [], 'regular': []} for k in ('anchor', 'net', 'SAFE')}; hc_s, hc_c = [], []
for lab in labs:
    b_ = R[lab]['b']; d_ = R[lab]; inv_ = lambda p: p * b_.sd + b_.mu; y_ = b_.y; m_ = y_.shape[1]
    up = (lambda a: a) if m_ == 48 else (lambda a: np.repeat(a, 2))
    ape = lambda p: np.abs(inv_(p) - y_) / np.abs(y_) * 100
    for ty in ('holiday', 'regular'):
        msk = b_.types[ty]; prof['anchor'][ty].append(up(ape(b_.load(d_['A']))[msk].mean(0))); prof['net'][ty].append(up(ape(b_.load(d_['bn']))[msk].mean(0)))
        prof['SAFE'][ty].append(up(np.mean([ape(p)[msk].mean(0) for p in seeds(b_, 'SAFE')], 0)))
    fe_, ve_ = b_.load(S[lab]['expert']), b_.load(S[lab]['expert'], 'vpred'); bst_ = None
    for X in ['TimeXer', 'SegRNN', 'iTransformer', 'DLinear', 'CycleNet']:
        fx_, vx_ = b_.load(X), b_.load(X, 'vpred')
        if fx_ is not None and vx_ is not None:
            v_ = float(((0.5 * (ve_ + vx_) - b_.yvz) ** 2).mean()); bst_ = (v_, 0.5 * (fe_ + fx_)) if bst_ is None or v_ < bst_[0] else bst_
    hm = b_.types['holiday']; hc_c.append(float(ape(bst_[1])[hm].mean())); hc_s.append(float(np.mean([ape(p)[hm].mean() for p in seeds(b_, 'SAFE')])))
P = {k: {ty: np.mean(v, 0) for ty, v in d.items()} for k, d in prof.items()}
blk = lambda a, i0: float(a[i0:i0 + 12].mean())
M5 = dict(HolMornRed=f"{100 * (1 - blk(P['SAFE']['holiday'], 12) / blk(P['anchor']['holiday'], 12)):.0f}", HolAftRed=f"{100 * (1 - blk(P['SAFE']['holiday'], 24) / blk(P['anchor']['holiday'], 24)):.0f}",
          HolComb=f'{np.mean(hc_c):.2f}', HolSafeSeed=f'{np.mean(hc_s):.2f}', NHolSafeBeatsComb=str(sum(a < c for a, c in zip(hc_s, hc_c))))
open('numbers.tex', 'a').write(''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k, v in M5.items())); print('HOLIDAY macros', M5)
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Liberation Serif', 'DejaVu Serif'], 'mathtext.fontset': 'stix', 'pdf.fonttype': 42, 'axes.unicode_minus': True})
fig, ax = plt.subplots(1, 2, figsize=(3.5, 1.6), sharey=True, gridspec_kw=dict(wspace=0.08, left=0.11, right=0.995, top=0.8, bottom=0.22)); hh = np.arange(48) / 2
for k, col, lw, lab_ in [('anchor', '#95a5a6', 1.2, 'anchor'), ('net', '#34495e', 1.0, 'best network'), ('SAFE', '#c0392b', 1.4, 'SAFE')]:
    for a_, ty in zip(ax, ('holiday', 'regular')): a_.plot(hh, P[k][ty], color=col, lw=lw, label=lab_ if ty == 'holiday' else None)
for a_, tt in zip(ax, ('(a) public holidays', '(b) regular days')):
    a_.set_title(tt, fontsize=6.3, loc='left', pad=2); a_.set_xticks([0, 6, 12, 18, 24]); a_.set_xlabel('hour of day', fontsize=5.8, labelpad=1); a_.tick_params(labelsize=5.4, length=1.5, pad=1)
    [a_.spines[s_].set_visible(False) for s_ in ('top', 'right')]
ax[0].set_ylabel('MAPE (%)', fontsize=5.8, labelpad=1); fig.legend(loc='upper center', ncol=3, fontsize=5.8, frameon=False, bbox_to_anchor=(0.55, 1.0), handlelength=1.4, columnspacing=1.3)
fig.savefig('fig_holiday.pdf'); plt.close(fig)

# ======================= post-review analyses (pre-submission review, 6 Dec 2026) =======================
import pandas as _pd
from scipy import stats as _ss
NETS5 = ['TimeXer', 'SegRNN', 'iTransformer', 'DLinear', 'CycleNet']; SH = {'Spain 2018': 'ES', 'NSW 2014': 'NSW', 'QLD 2014': 'QLD', 'SA 2014': 'SA', 'TAS 2014': 'TAS', 'VIC-L 2014': 'VIC'}
def _valnet(b_, base_f, base_v):
    best_ = None
    for X in NETS5:
        fx_, vx_ = b_.load(X), b_.load(X, 'vpred')
        if fx_ is None or vx_ is None: continue
        v_ = float(((0.5 * (base_v + vx_) - b_.yvz) ** 2).mean())
        if best_ is None or v_ < best_[0]: best_ = (v_, X, 0.5 * (base_f + fx_))
    return best_
ROWS = [('FARX', 'FARX'), ('FARXG', 'FARXG'), ('FARX14', 'FARX14'), ('FARX14G', 'FARX14G'), ('ANC', 'Anchor (validation choice)'), ('SAFE', r'\textbf{SAFE}'),
        ('CORR-lin', 'Anchor + linear corrector'), ('CORR-mlp', 'Anchor + MLP corrector'), ('CORR-lgbm', 'Anchor + LightGBM corrector')] + [(x, x) for x in NETS5] + \
       [('COMB', r'Expert $\oplus$ network'), ('SCOMB', r'SAFE $\oplus$ network'), ('SeasonalNaive', 'Seasonal naive')]
MAS, DLY, SDS = {}, {}, {}
for lab in labs:
    b_ = R[lab]['b']; d_ = R[lab]; MAS[lab], DLY[lab] = {}, {}
    sf_ = seeds(b_, 'SAFE'); ms_ = [b_.metrics(p)['mase'] for p in sf_]; MAS[lab]['SAFE'] = float(np.mean(ms_)); SDS[lab] = float(np.std(ms_, ddof=1)); DLY[lab]['SAFE'] = mdaily(b_, sf_)
    E_ = S[lab]['expert']; c1 = _valnet(b_, b_.load(E_), b_.load(E_, 'vpred')); sm_, svm_ = np.mean(sf_, 0), np.mean(seeds(b_, 'SAFE', 'vpred'), 0); c2 = _valnet(b_, sm_, svm_)
    preds = {'ANC': b_.load(d_['A']), 'COMB': c1[2], 'SCOMB': c2[2]}; R[lab]['valnet'] = c1[1]
    for k, _ in ROWS:
        if k == 'SAFE': continue
        p_ = preds.get(k, None) if k in preds else b_.load(k)
        if p_ is None: continue
        MAS[lab][k] = float(b_.metrics(p_)['mase']); DLY[lab][k] = b_.daily(p_)
CAND = [k for k, _ in ROWS if k != 'SeasonalNaive' and all(k in MAS[l] for l in labs)]
MCS_, INF_, RK_ = {k: 0 for k in CAND}, {k: 0 for k in CAND}, {k: [] for k in CAND}
for lab in labs:
    pv_ = _mcs(np.stack([DLY[lab][k] for k in CAND], 1)); rk_ = _st.rankdata([MAS[lab][k] for k in CAND])
    for i_, k in enumerate(CAND):
        MCS_[k] += int(pv_[i_] >= 0.10); RK_[k].append(rk_[i_])
        INF_[k] += int(any(dm_test(DLY[lab][o], DLY[lab][k])[1] < 0.05 and DLY[lab][o].mean() < DLY[lab][k].mean() for o in CAND if o != k))
cols = [l for l in ['Spain 2018', 'NSW 2014', 'QLD 2014', 'SA 2014', 'TAS 2014', 'VIC-L 2014'] if l in labs]
L = [r'\begin{table*}[t]\centering\caption{Day-ahead MASE on the test years}\label{tab:main}', r'\footnotesize\setlength{\tabcolsep}{4.5pt}', r'\begin{tabular}{l' + 'c' * len(cols) + 'cccc}', r'\toprule',
     'Model & ' + ' & '.join(SH[c] for c in cols) + r' & Mean & Rank & In MCS & Sig.\ inferior \\', r'\midrule']
for k, nmk in ROWS:
    if not all(k in MAS[l] for l in cols): continue
    cand_vals = {l: sorted(MAS[l][kk] for kk in CAND) for l in cols}
    cells = [(r'\textbf{%.3f}' % MAS[l][k]) if (k in CAND and MAS[l][k] == cand_vals[l][0]) else ('%.3f' % MAS[l][k]) for l in cols]
    tail = [f'{np.mean([MAS[l][k] for l in cols]):.3f}'] + ([f'{np.mean(RK_[k]):.2f}', f'{MCS_[k]}/{len(cols)}', f'{INF_[k]}/{len(cols)}'] if k in CAND else ['--', '--', '--'])
    L.append(nmk + ' & ' + ' & '.join(cells) + ' & ' + ' & '.join(tail) + r' \\')
    if k == 'SAFE': L.append(r'\quad seed SD & ' + ' & '.join(f'{SDS[l]:.3f}' for l in cols) + r' & & & & \\')
    if k in ('ANC', 'CORR-lgbm', 'CycleNet', 'SCOMB'): L.append(r'\midrule')
L += [r'\bottomrule', r'\end{tabular}', r'\par\vspace{2pt}\parbox{\textwidth}{\scriptsize\raggedright MASE: mean absolute scaled error (scale: in-sample weekly seasonal naive). SAFE: mean over three seeds; networks and correctors: one seed (seed 0). Correctors: linear, MLP or LightGBM fitted to the residual of the anchor with the inputs, selection and refit of SAFE. Expert $\oplus$ network and SAFE $\oplus$ network: equal-weight average with the network chosen on the validation year. Bold: lowest MASE among the candidates (all rows except the seasonal naive). Rank: average rank over the six systems. In MCS: number of systems on which the model is in the 10\% model confidence set of the candidates. Sig.\ inferior: number of systems on which another candidate is significantly more accurate (Diebold--Mariano, 5\%).}', r'\end{table*}']
open('tab_main.tex', 'w').write('\n'.join(L))
mm = lambda k: np.mean([MAS[l][k] for l in cols]); netm = [mm(x) for x in NETS5]
g_ = [100 * (1 - MAS[l]['SAFE'] / MAS[l]['ANC']) for l in cols]
sigb = sum(dm_test(DLY[l]['ANC'], DLY[l]['SAFE'])[1] < 0.05 and DLY[l]['SAFE'].mean() < DLY[l]['ANC'].mean() for l in cols)
sigw = sum(dm_test(DLY[l]['ANC'], DLY[l]['SAFE'])[1] < 0.05 and DLY[l]['SAFE'].mean() > DLY[l]['ANC'].mean() for l in cols)
corrb = sum(min(MAS[l][k] for k in ('CORR-lin', 'CORR-mlp', 'CORR-lgbm')) < MAS[l]['SAFE'] for l in cols); linb = sum(MAS[l]['CORR-lin'] < MAS[l]['SAFE'] for l in cols)
combb = sum(MAS[l]['COMB'] < MAS[l]['SAFE'] for l in cols); combs = sum(dm_test(DLY[l]['SAFE'], DLY[l]['COMB'])[1] < 0.05 and DLY[l]['COMB'].mean() < DLY[l]['SAFE'].mean() for l in cols)
imp, gains = 0, []
for l in cols:
    b_ = R[l]['b']; fe_ = b_.load(S[l]['expert'])
    for X in NETS5:
        fx_ = b_.load(X)
        if fx_ is None: continue
        av_ = 0.5 * (fe_ + fx_); la_, lx_ = b_.daily(av_), b_.daily(fx_); gains.append(100 * (1 - b_.metrics(av_)['mase'] / b_.metrics(fx_)['mase']))
        imp += dm_test(lx_, la_)[1] < 0.05 and la_.mean() < lx_.mean()
LS = {'SIPS': 'FARX', 'BH': 'FARX-BH', 'BY': 'FARX-BY', 'PACF': 'FARX-PACF', 'MULTI': 'FARX-MULTI', 'ALL14': 'FARX14'}
MASL = {l: {k: float(R[l]['b'].metrics(R[l]['b'].load(t))['mase']) for k, t in LS.items() if R[l]['b'].load(t) is not None} for l in cols}
L = [r'\begin{table}[t]\centering\caption{Lag selectors for the functional autoregression (MASE)}\label{tab:lags}', r'\footnotesize\setlength{\tabcolsep}{3.2pt}', r'\begin{tabular}{l' + 'c' * len(cols) + 'c}', r'\toprule', 'Lags & ' + ' & '.join(SH[c] for c in cols) + r' & Mean \\', r'\midrule']
NML = {'SIPS': 'SIPS (BH, mass rule)', 'BH': 'BH discoveries', 'BY': 'BY, mass rule', 'PACF': 'PACF of the mean', 'MULTI': 'SIPS on mean + 2 FPC scores', 'ALL14': 'All 14 lags'}
for k in LS:
    if all(k in MASL[l] for l in cols):
        best_ = {l: min(MASL[l].values()) for l in cols}
        L.append(NML[k] + ' & ' + ' & '.join((r'\textbf{%.3f}' if MASL[l][k] == best_[l] else '%.3f') % MASL[l][k] for l in cols) + f' & {np.mean([MASL[l][k] for l in cols]):.3f}' + r' \\')
L += [r'\bottomrule', r'\end{tabular}', r'\par\vspace{2pt}\parbox{\columnwidth}{\scriptsize\raggedright FARX with each lag set; calendar terms and ridge selection as in Section~IV. Bold: best per system. The lag sets are listed in the Supplement.}', r'\end{table}']
open('tab_lags.tex', 'w').write('\n'.join(L)); scr_beats14 = sum(MASL[l]['SIPS'] < MASL[l]['ALL14'] for l in cols); multi_best = sum(MASL[l]['MULTI'] == min(MASL[l].values()) for l in cols)
hcnt, hs_, ha_, hn_, afs, afa, dd = [], [], [], [], [], [], []
for l in cols:
    b_ = R[l]['b']; hm = b_.types['holiday']; am = np.r_[False, hm[:-1]] & ~hm; hcnt.append(int(hm.sum()))
    ape = lambda p: np.abs(p * b_.sd + b_.mu - b_.y) / np.abs(b_.y) * 100
    sa_ = np.mean([ape(p) for p in seeds(b_, 'SAFE')], 0).mean(1); an_ = ape(b_.load(R[l]['A'])).mean(1)
    hs_.append(sa_[hm].mean()); ha_.append(an_[hm].mean()); afs.append(sa_[am].mean() if am.any() else np.nan); afa.append(an_[am].mean() if am.any() else np.nan); dd += list(sa_[hm] - an_[hm])
hol_p = float(_ss.wilcoxon(dd).pvalue); hol_w = sum(a < b for a, b in zip(hs_, ha_))
ISr, cov_ = [], []
for l in cols:
    b_ = R[l]['b']; y_, yv_ = b_.y, b_.yvz * b_.sd + b_.mu; al = 0.2; sc_ = lambda lo, hi, y: ((hi - lo) + 2 / al * (lo - y) * (y < lo) + 2 / al * (y - hi) * (y > hi)).mean()
    vals = []
    for s_ in range(3):
        f = lambda k: np.load(f'{b_.dir}/{k}_SAFE_s{s_}.npy') * b_.sd + b_.mu
        try: lo, hi, vlo, vhi = f('qlo'), f('qhi'), f('vqlo'), f('vqhi')
        except FileNotFoundError: continue
        e_ = np.maximum(vlo - yv_, yv_ - vhi); nv = len(e_); q_ = np.quantile(e_, min(1, np.ceil((1 - al) * (nv + 1)) / nv), axis=0); vals.append(sc_(lo - q_, hi + q_, y_)); cov_.append(float(((y_ >= lo - q_) & (y_ <= hi + q_)).mean()))
    fe_, ve_ = b_.load(S[l]['expert']) * b_.sd + b_.mu, b_.load(S[l]['expert'], 'vpred') * b_.sd + b_.mu; r_ = yv_ - ve_
    ISr.append(float(np.mean(vals)) / float(sc_(fe_ + np.quantile(r_, 0.1, 0), fe_ + np.quantile(r_, 0.9, 0), y_)))
M6 = dict(AncNetLow=f'{100 * (1 - mm("ANC") / max(netm)):.0f}', AncNetHigh=f'{100 * (1 - mm("ANC") / min(netm)):.0f}', AncMean=f'{mm("ANC"):.3f}', NetMin=f'{min(netm):.3f}', NetMax=f'{max(netm):.3f}',
          SafeMean=f'{mm("SAFE"):.3f}', SafeAncWins=str(sum(x > 0 for x in g_)), SafeAncGain=f'{np.mean(g_):.1f}', SafeAncSig=str(sigb), SafeAncSigWorse=str(sigw), SeedSDlo=f'{min(SDS[l] for l in cols):.3f}', SeedSDhi=f'{max(SDS[l] for l in cols):.3f}',
          CorrBeatSafe=str(corrb), LinBeatSafe=str(linb), CombBeatsSafeM=str(combb), CombSigSafeM=str(combs), CombImp=str(imp), CombPairs=str(len(gains)), CombGainMedM=f'{np.median(gains):.1f}',
          MCSsafe=str(MCS_['SAFE']), MCScomb=str(MCS_['COMB']), MCSfarxg=str(MCS_['FARXG']), RankBest=min(CAND, key=lambda k: np.mean(RK_[k])), ScreenBeatsAll=str(scr_beats14), MultiBest=str(multi_best),
          HolMin=str(min(hcnt)), HolMax=str(max(hcnt)), HolTot=str(sum(hcnt)), HolSafeWins=str(hol_w), HolP=f'{hol_p:.2f}', AfterSafe=f'{np.nanmean(afs):.2f}', AfterAnc=f'{np.nanmean(afa):.2f}',
          ISmin=f'{min(ISr):.2f}', ISmax=f'{max(ISr):.2f}', NISworse=str(sum(x > 1 for x in ISr)))
open('numbers.tex', 'a').write(''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k, v in M6.items())); print('REVIEW', M6)
print('RANKS', {k: round(float(np.mean(RK_[k])), 2) for k in CAND}); print('MCS', MCS_); print('INF', INF_)

sw_ = sum(MAS[l]['SCOMB'] < MAS[l]['COMB'] for l in cols); ss_ = sum(dm_test(DLY[l]['COMB'], DLY[l]['SCOMB'])[1] < 0.05 and DLY[l]['SCOMB'].mean() < DLY[l]['COMB'].mean() for l in cols)
sa_w = sum(MAS[l]['SCOMB'] < MAS[l]['SAFE'] for l in cols); sa_s = sum(dm_test(DLY[l]['SAFE'], DLY[l]['SCOMB'])[1] < 0.05 and DLY[l]['SCOMB'].mean() < DLY[l]['SAFE'].mean() for l in cols)
g2 = [100 * (1 - MAS[l]['SCOMB'] / MAS[l]['COMB']) for l in cols]
open('numbers.tex', 'a').write(''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k, v in dict(SCombBeatsComb=str(sw_), SCombSigComb=str(ss_), SCombBeatsSafe=str(sa_w), SCombSigSafe=str(sa_s), SCombGain=f'{np.mean(g2):.1f}', SCombMean=f'{mm("SCOMB"):.3f}', CombMeanM=f'{mm("COMB"):.3f}').items()))
print('SCOMB', dict(beats_comb=sw_, sig=ss_, beats_safe=sa_w, sig_safe=sa_s, gain_vs_comb=np.round(g2, 1).tolist(), means={k: round(mm(k), 3) for k in ['ANC', 'SAFE', 'COMB', 'SCOMB', 'FARXG', 'FARX14G', 'CORR-lin']}))

# wrap tab_by and tab_abl to the column width of the Computer Society template
for _fn in ['tab_by.tex', 'tab_abl.tex']:
  _tb = open(_fn).read()
  if 'resizebox' not in _tb:
    _i, _j = _tb.find('\\begin{tabular}'), _tb.find('\\end{tabular}') + len('\\end{tabular}'); open(_fn, 'w').write(_tb[:_i] + '\\resizebox{\\columnwidth}{!}{' + _tb[_i:_j] + '}' + _tb[_j:])

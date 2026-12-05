"""All tables, macros and result figures of the SAFE manuscript, computed from the result files."""
import os, sys, json, glob, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, '/home/claude/code'); os.environ.setdefault('FLOAT_RES', '/home/claude/res')
from bench import Bench, NETS
from post import dm_test
RES = '/home/claude/res'; S = json.load(open(f'{RES}/summary.json')); M = {}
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
L.append(r'\midrule')
for tm, tn in [('Chronos2', r'Chronos-2$^\dagger$'), ('TimesFM25', r'TimesFM 2.5$^\dagger$')]:
    L.append(tn + ' & ' + ' & '.join((num(TSF[tm][LABSYS[l]]['mape']) if tm in TSF and LABSYS.get(l) in TSF[tm] else '--') for l in labs) + r' \\')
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
fig, ax = plt.subplots(1, 3, figsize=(3.5, 1.62), gridspec_kw=dict(width_ratios=[1.35, 1.0, 1.15], wspace=0.42, left=0.075, right=0.995, top=0.80, bottom=0.21))
cols = {'regular': '#64748b', 'holiday': '#b45309', 'festival': '#be123c'}; LB = {'festival': 'Christmas window', 'holiday': 'public holiday', 'regular': 'regular day'}
ty = {k: v for k, v in b.types.items() if k in cols}; w_ = 0.8 / len(ty)
for i, (k, v) in enumerate(ty.items()):
    ax[0].bar(np.arange(len(toks)) + i * w_, at[v].mean(0), w_, color=cols[k], label=LB[k])
    ax[1].bar(np.arange(ro.shape[1]) + i * w_, ro[v].mean(0), w_, color=cols[k])
    ax[2].plot(np.arange(ga.shape[1]) / 2, ga[v].mean(0), color=cols[k], lw=1.0)
ax[0].set_xticks(np.arange(len(toks)) + 0.4 - w_ / 2); ax[0].set_xticklabels([t_ if t_ == 'anchor' else '$d{-}' + t_[2:] + '$' for t_ in toks], fontsize=5.2, rotation=45, ha='right', rotation_mode='anchor'); ax[0].set_title('attention', fontsize=6.3, loc='left', pad=2)
ax[1].set_xticks(np.arange(ro.shape[1]) + 0.4 - w_ / 2); ax[1].set_xticklabels([str(e + 1) for e in range(ro.shape[1])]); ax[1].set_xlabel('expert', fontsize=5.7, labelpad=1); ax[1].set_title('routing', fontsize=6.3, loc='left', pad=2)
ax[2].set_xticks([0, 6, 12, 18, 24]); ax[2].set_xlabel('hour of day', fontsize=5.7, labelpad=1); ax[2].set_title('gate', fontsize=6.3, loc='left', pad=2)
for a in ax: [s.set_visible(False) for s in (a.spines['top'], a.spines['right'])]; a.tick_params(labelsize=5.3, length=1.5, pad=1)
fig.legend(loc='upper center', ncol=3, fontsize=5.7, frameon=False, bbox_to_anchor=(0.5, 1.0), handlelength=1.2, columnspacing=1.4)
fig.savefig('fig_interp.pdf'); fig.savefig('/home/claude/repo/docs/assets/safe_interpretation.png', dpi=220, facecolor='white')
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
import sys as _sys; _sys.path.insert(0, '/home/claude/code')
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
figr, axr = plt.subplots(1, 1, figsize=(3.5, 2.3), gridspec_kw=dict(left=0.27, right=0.99, top=0.92, bottom=0.03))
ordm = sorted(CM, key=lambda k_: np.mean([mase[l][k_] for l in alls])); Mx = np.array([[mase[l][mo] for l in alls] + [np.mean([mase[l][mo] for l in alls])] for mo in ordm]); rel = Mx / Mx.min(0, keepdims=True)
axr.imshow(np.clip(rel, 1, 1.25), cmap='YlOrRd', aspect='auto', vmin=1, vmax=1.25)
for i_ in range(len(ordm)):
    for j_ in range(Mx.shape[1]): axr.text(j_, i_, f'{Mx[i_, j_]:.2f}' if Mx[i_, j_] >= 1 else f'{Mx[i_, j_]:.3f}', ha='center', va='center', fontsize=5.4, color='k' if rel[i_, j_] < 1.2 else 'w', fontweight='bold' if rel[i_, j_] == 1 else 'normal')
axr.axvline(len(alls) - 0.5, color='white', lw=2.5)
lab2 = {'FARXG': 'FARXG (annual)', 'FARX14': 'FARX14 (all lags)', 'SeasonalNaive': 'Seasonal naive'}
axr.set_xticks(range(len(alls) + 1)); axr.set_xticklabels([short[l] for l in alls] + ['Mean'], fontsize=5.8); axr.xaxis.tick_top(); axr.set_yticks(range(len(ordm))); axr.set_yticklabels([lab2.get(mo, mo) for mo in ordm], fontsize=5.8)
for tl in axr.get_yticklabels():
    if tl.get_text() == 'SAFE': tl.set_color('#c0392b'); tl.set_fontweight('bold')
axr.tick_params(length=0, pad=1.5); [s_.set_visible(False) for s_ in axr.spines.values()]
figr.savefig('fig_rank.pdf'); figr.savefig('/home/claude/repo/docs/assets/ranks.png', dpi=220, facecolor='white')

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
cost = f"On Queensland the anchor is a ridge solve of under a second; SAFE has {fmtn(ci['SAFE']['n_params'])} parameters and needs {ci['SAFE']['time']:.0f}~s for both training stages and all forecasts on one processor core, against {min(nt):.0f}--{max(nt):.0f}~s and {fmtn(min(npar))}--{fmtn(max(npar))} parameters for the networks."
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
CAPN = {'tab_single.tex': ('Day-ahead MAPE (\\%)', 'FARX, FARX14, FARXG and SAFE are introduced in this paper. Bold: best; underlined: second. $^\\dagger$Test series in the pretraining corpus (Section~\\ref{sec:tsfm}); not ranked.'),
        'tab_rank.tex': ('Summary over the six systems', 'MASE: mean over systems. Rank: average rank. In MCS: systems (of six) on which the model is in the 10\\% model confidence set. Sig.\\ inferior: systems on which another model is significantly more accurate (DM test, 5\\%). $p$, $p_{\\rm Holm}$: Wilcoxon signed-rank test of SAFE against the model, raw and Holm-adjusted.'),
        'tab_comb.tex': ('Combining the screened expert with a network', 'Net$\\oplus$expert: equal-weight average of the best network and the expert. Gain: median MAPE reduction of the networks; Sig.: networks improved significantly (DM test, 5\\%).'),
        'tab_days.tex': ('MAPE (\\%) on rare days', 'Net: best network of the system. Christmas window: the 15 days around Christmas and New Year. Bold: lowest.'),
        'tab_horizon.tex': ('MAPE (\\%) one to seven days ahead', 'Mean over horizons of one to seven days, recursive forecasts.'),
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

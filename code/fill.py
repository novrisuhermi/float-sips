import json, sys, os, numpy as np
sys.path.insert(0, '/home/claude/code'); import post
P, R = '/home/claude/paper', '/home/claude/res'
D = post.DS_('EJ'); c = D.d['cal']; days = D.days
cat = np.where(c['spec'][days] > 0, 'Eid', np.where(c['hol'][days] == 1, 'Hol', np.where(c['ram'][days] == 1, 'Ram', 'Reg')))
def met(tag):
    g = D.get(tag); return None if g is None else D.metrics(*g)
def info(tag): return json.load(open(f'{R}/EJ/info_{tag}.json'))
def dayt(tag):
    g = D.get(tag); dm = D.daily(*g, 'ape'); return {k: float(dm[cat == k].mean()) for k in ['Reg', 'Ram', 'Hol', 'Eid']}
full, f14, pac = met('FLOAT_sips_s0'), met('FLOAT_full14_s0'), met('FLOAT_pacf_s0')
i14, ip, i0 = info('FLOAT_full14_s0'), info('FLOAT_pacf_s0'), info('FLOAT_sips_s0')
rm = 'slightly lower' if max(f14['rmse'], pac['rmse']) < full['rmse'] else ('higher' if min(f14['rmse'], pac['rmse']) > full['rmse'] else 'similar')
lags = (f"Reading all 14 days gives MAPE {f14['mape']:.2f}\\% and MAE {f14['mae']:.1f}\\,MW, and reading the {len(ip['lags'])} PACF lags gives {pac['mape']:.2f}\\% and {pac['mae']:.1f}\\,MW. "
        + (f"Both are worse than the {full['mape']:.2f}\\% and {full['mae']:.1f}\\,MW obtained with the five SIPS days. " if (min(f14['mape'], pac['mape']) > full['mape'] and min(f14['mae'], pac['mae']) > full['mae'])
           else f"Compared with the {full['mape']:.2f}\\% and {full['mae']:.1f}\\,MW obtained with the five SIPS days, the differences are mixed. ")
        + f"Their RMSE is {rm} ({f14['rmse']:.1f} and {pac['rmse']:.1f}\\,MW against {full['rmse']:.1f}\\,MW).")
sd = [met(f'FLOAT_sips_s{s}') for s in range(3)]; sd = [x for x in sd if x is not None]
if len(sd) > 1:
    a = np.array([[x['mape'], x['rmse']] for x in sd])
    seeds = f"over {len(sd)} seeds the full model has MAPE {a[:, 0].mean():.2f} $\\pm$ {a[:, 0].std(ddof=1):.2f}\\% and RMSE {a[:, 1].mean():.1f} $\\pm$ {a[:, 1].std(ddof=1):.1f}\\,MW"
else:
    seeds = 'seed-to-seed variation could not be estimated within our budget'
for v in ['noattn', 'nofko']:
    vv = [met(f'FLOAT_{v}_s{s}') for s in range(3)]; vv = [x for x in vv if x is not None]
    if len(vv) > 1: seeds += f"; {'static weights' if v == 'noattn' else 'pointwise layers'}: {np.mean([x['mape'] for x in vv]):.2f} $\\pm$ {np.std([x['mape'] for x in vv], ddof=1):.2f}\\%"
ds = {v: dayt(f'FLOAT_{v}_s0') for v in ['sips', 'nocal', 'noattn', 'nofko', 'nowarm']}
special = (f"The day-type breakdown makes the roles explicit. On holidays outside the Eid window the MAPE of the full model is {ds['sips']['Hol']:.2f}\\%; it rises to {ds['nocal']['Hol']:.2f}\\% without the calendar, "
           f"while the variants with static weights and pointwise layers reach {ds['noattn']['Hol']:.2f}\\% and {ds['nofko']['Hol']:.2f}\\%. Without the warm start the model is more accurate on regular days "
           f"({ds['nowarm']['Reg']:.2f}\\% against {ds['sips']['Reg']:.2f}\\%) but much worse on holidays ({ds['nowarm']['Hol']:.2f}\\%) and in the Eid window ({ds['nowarm']['Eid']:.2f}\\% against {ds['sips']['Eid']:.2f}\\%).")
abl = open(f'{P}/abl_template.tex').read().replace('%%LAGS%%', lags).replace('%%SEEDS%%', seeds).replace('%%SPECIAL%%', special)
open(f'{P}/sec5_results.tex', 'w').write(open(f'{P}/sec5_results_t.tex').read().replace('%%ABLATION%%', abl))
# simulation placeholders
s4 = open(f'{P}/sec4_sim_t.tex').read()
s3t = ''
fn = f'{R}/sim_screen_S3.jsonl'
if os.path.exists(fn):
    Rr = list({json.loads(l)['rep']: json.loads(l) for l in open(fn)}.values())
    agg14 = np.mean([14 in r['SIPS'] for r in Rr]); k14 = np.mean([14 in r.get('SIPS-K', []) for r in Rr if 'SIPS-K' in r])
    s3t = (f" In S3, where lag 14 acts only on the shape, aggregate SIPS selected lag 14 in {agg14 * 100:.0f}\\% of {len(Rr)} replications and SIPS-K, which also screens the leading principal-component scores, in {k14 * 100:.0f}\\%"
           + (", so screening the shape scores partly restores the lag that is invisible to the daily mean." if k14 > agg14 + 0.2 else "; in this design the shape scores did not restore the invisible lag, which remains an open problem for SIPS-K."))
s4 = s4.replace('%%S3%%', s3t)
fc = ''
fcs = [f'{R}/sim_forecast_{s}.jsonl' for s in ['S1', 'S2', 'S3'] if os.path.exists(f'{R}/sim_forecast_{s}.jsonl')]
if len(fcs) == 3:
    fc = ("\\subsection{Forecasting}\nTable~\\ref{tab:simfc} reports test RMSE relative to the Bayes predictor (the true conditional mean) for FLOAT and the ridge FAR with the SIPS lags, with all 14 lags and, for FAR, with the true lags. "
          "Because of our computational budget these runs use a single replication per scenario and are illustrative only.\n"
          "\\begin{table}[!t]\n\\centering\n\\caption{Forecasting in simulation: RMSE relative to the Bayes predictor (single replication per scenario)}\n\\label{tab:simfc}\n\\scriptsize\n\\input{tab_sim_fc}\n\\end{table}\n")
s4 = s4.replace('%%FC%%', fc)
open(f'{P}/sec4_sim.tex', 'w').write(s4)
# intro results paragraph
S = json.load(open(f'{R}/summary.json'))
ej, vic = S['EJ'], S['VIC']
base = [m for m in ej if m not in ('FLOAT', 'FAR', 'Persistence', 'SeasonalNaive')]
bm = min(base, key=lambda m: ej[m]['mape']); br = min(base, key=lambda m: ej[m]['rmse'])
para = (f"On the East Java grid, SIPS keeps 5 of 14 candidate days and FLOAT attains a MAPE of {ej['FLOAT']['mape']:.2f}\\%, against {ej[bm]['mape']:.2f}\\% for the best baseline ({bm}); "
        f"its RMSE is {100 * (1 - ej['FLOAT']['rmse'] / ej[br]['rmse']):.0f}\\% lower than the best baseline RMSE. Most of the gain comes from holidays. "
        f"On the Victorian grid FLOAT is again first on all metrics (MAPE {vic['FLOAT']['mape']:.2f}\\%), although its margins over TiDE and DLinear are not statistically significant. "
        "An ablation attributes the gains to lag screening, calendar conditioning and the warm-started functional autoregression. It does not attribute them to the attention or the integral kernels, whose role is interpretive.")
open(f'{P}/sec1_intro.tex', 'w').write(open(f'{P}/sec1_intro_t.tex').read().replace('%%RESULTS_PARAGRAPH%%', para))
print('filled; seeds:', seeds[:120])

both = min(f14['mape'], pac['mape']) > full['mape'] and min(f14['mae'], pac['mae']) > full['mae']
d6 = open(f'{P}/sec6_disc.tex').read()
if not both:
    d6 = d6.replace('In East Java the five SIPS days were more accurate in MAPE and MAE than all 14 days or the PACF lags, and in simulation', 'In East Java the five SIPS days were competitive with all 14 days and with the PACF lags at a fraction of the input size, and in simulation')
open(f'{P}/sec6_disc.tex', 'w').write(d6)
print('lags-claim-holds', both, 'f14', round(f14['mape'], 2), round(f14['mae'], 1), round(f14['rmse'], 1), 'pacf', round(pac['mape'], 2), round(pac['mae'], 1), round(pac['rmse'], 1), 'K_pacf', len(ip['lags']))

MS = S.get('multi', {})
LAB = lambda k: {'FAR': 'the FAR', 'SeasonalNaive': 'the seasonal naive forecast'}.get(k, k)
summ = {}
parts = []
for ds, nm in [('EJ', 'East Java'), ('VIC', 'Victoria')]:
    r = MS.get(ds)
    if not r or 'FLOAT' not in r: continue
    comp = {k: v for k, v in r.items() if k not in ('FLOAT', 'Persistence')}
    best = min(comp, key=lambda k: comp[k]['avg']); fl = r['FLOAT']; b = r[best]
    nb = sum(1 for h in range(7) if fl['mape'][h] <= min(v['mape'][h] for v in comp.values()))
    p = b.get('dm_avg', [0, 1])[1]; summ[ds] = (fl['avg'], b['avg'], best, nb, p)
    parts.append(f"In {nm}, FLOAT has the lowest MAPE at {nb} of the seven horizons; its MAPE grows from {fl['mape'][0]:.2f}\\% one day ahead to {fl['mape'][6]:.2f}\\% seven days ahead (mean {fl['avg']:.2f}\\%). "
                 f"The best competitor on average, {LAB(best)}, has a mean of {b['avg']:.2f}\\% ({b['mape'][6]:.2f}\\% seven days ahead); the Diebold--Mariano test on the origin-averaged errors gives $p={p:.3f}$.")
multi = ''
if parts:
    multi = ("\\subsection{Multi-day horizons}\\label{sec:multi}\nFig.~\\ref{fig:multi} and Table~\\ref{tab:multi} extend the evaluation to horizons of up to one week; panels (a) and (c) of the figure show seven-day forecast paths from one origin per system. Every model is applied recursively from each origin, so forecast errors propagate through the inputs in the same way for all models. "
             + ' '.join(parts) + " For FLOAT, lags 7, 8 and 14 still refer to observed curves seven days ahead, so only the two shortest lags carry forecast errors forward.\n\n"
             "\\begin{figure*}[!t]\n\\centering\n\\includegraphics[width=\\textwidth]{Fig_multi.pdf}\n\\caption{Multi-day forecasts with recursive application of every model. (a), (c) Seven-day forecast paths from one origin in a regular week: actual load, FLOAT, iTransformer and TiDE (the best competitors on average in East Java and Victoria). (b), (d) MAPE by horizon over all origins; persistence, the seasonal naive forecast and SparseTSF lie above the plotted range and are reported in Table~\\ref{tab:multi}.}\n\\label{fig:multi}\n\\end{figure*}\n\n"
             "\\begin{table}[!t]\n\\centering\n\\caption{MAPE (\\%) one and seven days ahead and mean over horizons 1--7}\n\\label{tab:multi}\n\\scriptsize\n\\setlength{\\tabcolsep}{3pt}\n\\input{tab_multi}\n\\end{table}\n")
res = open(f'{P}/sec5_results.tex').read().replace('%%MULTI%%', multi)
open(f'{P}/sec5_results.tex', 'w').write(res)
both = all(k in summ and summ[k][0] <= summ[k][1] for k in ['EJ', 'VIC'])
if summ:
    if both: ms = 'Applied recursively for up to seven days, FLOAT also has the lowest mean MAPE across horizons on both systems.'
    else: ms = 'Applied recursively for up to seven days, FLOAT has the lowest mean MAPE across horizons ' + ('in East Java' if summ.get('EJ', (1, 0))[0] <= summ.get('EJ', (1, 0))[1] else 'in Victoria') + ' but not on the other system.'
    ab = open(f'{P}/abstract.tex').read()
    if 'Applied recursively' not in ab:
        ab = ab.replace('On the Victorian grid FLOAT is again the most accurate model.', 'On the Victorian grid FLOAT is again the most accurate model. ' + ms)
    open(f'{P}/abstract.tex', 'w').write(ab)
    it = open(f'{P}/sec1_intro.tex').read().replace('An ablation attributes', ms + ' An ablation attributes')
    open(f'{P}/sec1_intro.tex', 'w').write(it)
    cc = open(f'{P}/sec6_disc.tex').read()
    if both and 'and multi-day horizons' not in cc:
        cc = cc.replace('On two power systems it was more accurate than nine recent deep forecasters, chiefly on holidays,', 'On two power systems it was more accurate than nine recent deep forecasters at day-ahead and multi-day horizons, chiefly on holidays,')
    open(f'{P}/sec6_disc.tex', 'w').write(cc)
print('multi summary', {k: (round(v[0], 2), round(v[1], 2), v[2], v[3], round(v[4], 3)) for k, v in summ.items()})

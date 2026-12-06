"""Fig. 1 in Cell style: functional data, structure screening, statistical anchor, the SAFE functional neural network,
and its safeguards. Real East Java data, fitted anchor and trained SAFE model."""
import sys, json, re, numpy as np, pandas as pd, torch, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyBboxPatch, FancyArrowPatch, Rectangle, Circle
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'code'))
import data
from exp import Task
from exp2 import FARXSkip
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Liberation Serif', 'DejaVu Serif'], 'font.size': 6.6, 'pdf.fonttype': 42, 'mathtext.fontset': 'stix', 'axes.unicode_minus': True})
NAVY, ORG, GRN, GREY, RED, TXT, AMB, VIO, TEAL, BLU = '#1f3b73', '#d35400', '#1e8449', '#b8bec4', '#c0392b', '#566573', '#b9770e', '#6c3483', '#117a65', '#2e86c1'
R = os.environ.get('FLOAT_RES', 'results'); D = f'{R}/QLD_p1'
d = data.load('QLD'); Yr = d['Y'][0]; Y = Yr / 1e3; dates = d['dates']; cal = d['cal']; tr, va, te = d['split']
Z, mu, sd = data.standardize(d); mu, sd = float(np.asarray(mu)[0]), float(np.asarray(sd)[0])
sp = json.load(open(f'{R}/sips_QLD.json')); pi = np.array(sp['per'][0]['pi']); se = np.array(sp['per'][0]['se']); lags = sp['lags'] + [364]
L = json.load(open(f'{R}/sips_long.json'))['QLD_2024']; keys = ['357', '364', '365', '371', '728']
days = np.arange(tr + va, tr + va + te); hol = (cal['hol'][days] > 0) & (cal['spec'][days] == 0)
A = np.load(f'{D}/pred_FARXG_s0.npy') * sd + mu; S = np.load(f'{D}/pred_SAFE_s0.npy') * sd + mu; yt = Yr[days]
k = int(np.argmax(np.where(hol, np.abs(A - yt).mean(1) - np.abs(S - yt).mean(1), -1e9))); tgt = days[k]
lo, hi = np.load(f'{D}/qlo_SAFE_s0.npy'), np.load(f'{D}/qhi_SAFE_s0.npy'); vlo, vhi = np.load(f'{D}/vqlo_SAFE_s0.npy'), np.load(f'{D}/vqhi_SAFE_s0.npy')
yv = Z[0, tr:tr + va]; scr = np.maximum(vlo - yv, yv - vhi); q = np.quantile(scr, min(1, 0.8 * (1 + 1 / len(scr))), axis=0)
LO, HI = (lo[k] - q) * sd + mu, (hi[k] + q) * sd + mu
at = np.load(f'{D}/attn_SAFE_s0.npy')[k].mean(-1); ro = np.load(f'{D}/route_SAFE_s0.npy')[k]; ga = np.load(f'{D}/gate_SAFE_s0.npy')[k]
st = torch.load(f'{D}/model_SAFE_s0.pt'); Bm = st['B'].numpy()
Kf = np.abs((Bm @ st['enc.0.op.Cphi'].numpy()) @ np.diag(np.linalg.norm(st['enc.0.op.A'].numpy().reshape(st['enc.0.op.Cphi'].shape[1], -1), axis=1)) @ (Bm @ st['enc.0.op.Cpsi'].numpy()).T)
info = json.load(open(f'{D}/info_SAFE_s0.json')); vc = [(0, float(((np.load(f'{D}/vpred_FARXG_s0.npy') - yv) ** 2).mean()))] + [tuple(h) for h in info['hist']]
t_ = Task('QLD'); t_.train = t_.train[t_.train[:, 1] >= 364]; fx = FARXSkip(t_, sp['lags'], annual=364); fx.select(t_.train, t_.val)
trv = np.concatenate([t_.train, t_.val]); W = fx.solve(fx.feats(trv), fx.Y(trv), fx.lam).numpy(); nb = 12; K5 = len(sp['lags'])
Bs = fx.B.numpy(); beta = lambda rows: (W[rows].T @ Bs.T)          # (t, s)
b1 = beta(slice(0, nb)); b364 = beta(slice(K5 * nb + 28, K5 * nb + 28 + nb)); c0 = K5 * nb
sc_ = lambda s: int(cal['spec'][np.where(dates == pd.Timestamp(s))[0][0]]); ce, cb, cn = sc_('2013-12-25'), sc_('2013-12-26'), sc_('2013-01-01')
gam = {'public holiday': W[c0 + 7] * sd / 1e3, 'Christmas Day': W[c0 + 8 + ce - 1] * sd / 1e3, 'Boxing Day': W[c0 + 8 + cb - 1] * sd / 1e3, "New Year's Day": W[c0 + 8 + cn - 1] * sd / 1e3}
S_EJ = json.load(open(f'{R}/summary.json'))['QLD 2014']['rows']; nums = dict(re.findall(r'\\newcommand\{\\(\w+)\}\{([^}]*)\}', (open('numbers.tex').read() if os.path.exists('numbers.tex') else '')))

fig = plt.figure(figsize=(7.16, 6.1)); TEXTS = []
ROW1, ROW2 = (0.512, 0.995), (0.008, 0.502)
PAN = {'I': (0.005, 0.318, ROW1), 'II': (0.326, 0.639, ROW1), 'III': (0.647, 0.995, ROW1), 'IV': (0.005, 0.703, ROW2), 'V': (0.711, 0.995, ROW2)}
COLS = {'I': '#eaf2fb', 'II': '#fdf2e9', 'III': '#e9f7ef', 'IV': '#f4ecf7', 'V': '#fef9e7'}
def panel(key, title, sub):
    x0, x1, (y0, y1) = PAN[key]
    fig.patches.append(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle='round,pad=0,rounding_size=0.012', transform=fig.transFigure, fc=COLS[key], ec='none', zorder=-5))
    fig.text(x0 + 0.012, y1 - 0.012, title, fontsize=9.13, weight='bold', color='#17202a', va='top'); fig.text(x0 + 0.012, y1 - 0.043, sub, fontsize=6.49, color=TXT, va='top')
def arrow(x0, y0, x1, y1, col=TXT, ls='-', lw=1.0):
    fig.patches.append(FancyArrowPatch((x0, y0), (x1, y1), transform=fig.transFigure, arrowstyle='-|>', mutation_scale=7, lw=lw, color=col, linestyle=ls))
def clean(ax, left=False):
    for s_ in ['top', 'right'] + ([] if left else ['left']): ax.spines[s_].set_visible(False)
    if not left: ax.set_yticks([])
    ax.patch.set_alpha(0); ax.tick_params(labelsize=5.3, length=1.5, pad=1)
panel('I', 'I   Functional data', 'a demand series folded into daily curves $X_d(t)$')
panel('II', 'II   Screen the structure', 'SIPS: short lags  \u00b7  SIPS-L: long lags')
panel('III', 'III   Statistical anchor', 'lag kernels and calendar functions, closed form')
panel('IV', 'IV   Functional neural network (SAFE)', 'anchor and lag curves \u2192 functional tokens \u2192 integral operators, attention, experts and gate')
panel('V', 'V   Selection and evaluation', 'anchor fallback, calibrated bands, fair tests')
# ---------------- I
i0 = np.where(dates == pd.Timestamp('2013-03-25'))[0][0]
ax = fig.add_axes([0.035, 0.84, 0.265, 0.075]); seg = Y[i0:i0 + 14].ravel()
for j in range(14):
    if cal['dow'][i0 + j] >= 5: ax.axvspan(j, j + 1, color='#fad7a0', lw=0, alpha=0.7)
    if cal['hol'][i0 + j] > 0: ax.axvspan(j, j + 1, color='#f5b7b1', lw=0, alpha=0.8)
ax.plot(np.arange(len(seg)) / 48, seg, color=NAVY, lw=0.55); clean(ax); ax.set_xlim(0, 14); ax.set_xticks([0, 7, 14]); ax.set_xticklabels(['Mon', 'Mon', 'Mon'])
ax.set_title('half-hourly load, two weeks (GW)', fontsize=6.38, color=NAVY, loc='left', pad=1.5)
arrow(0.16, 0.818, 0.16, 0.79); fig.text(0.168, 0.804, 'fold by day', fontsize=6.16, color=TXT, va='center')
ax = fig.add_axes([0.028, 0.52, 0.28, 0.265]); K = 12; lo_, hi_ = Y[i0:i0 + K].min(), Y[i0:i0 + K].max()
for j in range(K - 1, -1, -1):
    x = np.linspace(0, 1, 48) + 0.06 * j; y = (Y[i0 + j] - lo_) / (hi_ - lo_) + 0.17 * j
    col = RED if cal['hol'][i0 + j] > 0 else (ORG if cal['dow'][i0 + j] >= 5 else NAVY)
    ax.fill_between(x, y, 0.17 * j - 0.04, color='white', alpha=0.95, zorder=2 * (K - j), lw=0); ax.plot(x, y, color=col, lw=0.9, zorder=2 * (K - j) + 1)
ax.set_xlim(-0.25, 1.95); ax.set_ylim(-0.38, 0.17 * K + 1.05); ax.axis('off')
ax.annotate('', xy=(1.0, -0.17), xytext=(0, -0.17), arrowprops=dict(arrowstyle='->', color=TXT, lw=0.7)); ax.text(0.5, -0.33, 'time of day $t$', ha='center', fontsize=6.16, color=TXT)
ax.annotate('', xy=(0.06 * K, 0.17 * K - 0.1), xytext=(-0.08, -0.08), arrowprops=dict(arrowstyle='->', color=TXT, lw=0.7)); ax.text(-0.22, 0.6, 'day $d$', fontsize=6.16, rotation=63, color=TXT)
ax.text(1.45, 0.62, 'weekday', color=NAVY, fontsize=6.16); ax.text(1.45, 0.42, 'weekend', color=ORG, fontsize=6.16); ax.text(1.45, 0.22, 'holiday', color=RED, fontsize=6.16)
# ---------------- II
dm = Y.mean(1); yr = (dates >= '2012-11-05') & (dates < '2013-05-06')
ax = fig.add_axes([0.345, 0.85, 0.28, 0.06]); ax.plot(np.arange(yr.sum()), dm[yr], color=ORG, lw=0.6); clean(ax); ax.set_xticks([])
ax.set_title('daily aggregate $y_d$', fontsize=6.38, color=ORG, loc='left', pad=1.5)
arrow(0.4825, 0.835, 0.4825, 0.805)
ax = fig.add_axes([0.358, 0.595, 0.13, 0.185]); jj = np.arange(1, 15)
ax.bar(jj, pi, yerr=1.96 * se, width=0.72, color=[ORG if l in sp['lags'] else GREY for l in jj], error_kw=dict(lw=0.45, ecolor='#7f8c8d', capsize=0))
ax.axhline(0, color='k', lw=0.4); ax.set_xticks([1, 7, 14]); clean(ax, left=True); ax.set_yticks([0, 0.5, 1.0]); ax.set_title('SIPS: weights $\\bar\\pi_j$', fontsize=6.38, color=ORG, pad=1.5)
ax.set_xlabel('lag (days)', fontsize=6.05, labelpad=1)
ax = fig.add_axes([0.522, 0.595, 0.105, 0.185]); rr = [L[q_]['r'] for q_ in keys]
ax.bar(range(5), rr, width=0.7, color=[RED if L[q_]['selected'] else GREY for q_ in keys]); ax.axhline(0, color='k', lw=0.4)
ax.axhline(1.96 / np.sqrt(L['365']['n']), color=TXT, lw=0.5, ls='--'); ax.set_xticks(range(5)); ax.set_xticklabels(keys, fontsize=5.06, rotation=40, ha='right', rotation_mode='anchor')
clean(ax, left=True); ax.set_yticks([0, 0.1, 0.2]); ax.set_title('SIPS-L: resid. corr.', fontsize=6.38, color=RED, pad=1.5)
fig.text(0.4825, 0.548, 'red: lags kept by the screening', ha='center', fontsize=6.16, color='#17202a')
# ---------------- III
for j_, (bb, tt) in enumerate([(b1, '$\\beta_{1}(t,s)$'), (b364, '$\\beta_{364}(t,s)$')]):
    ax = fig.add_axes([0.678 + 0.1 * j_, 0.668, 0.08, 0.212]); v = np.abs(bb).max()
    ax.imshow(bb, cmap='RdBu_r', vmin=-v, vmax=v, origin='lower', aspect='auto', extent=(0, 24, 0, 24))
    ax.set_xticks([0, 12, 24]); ax.set_yticks([0, 12, 24] if j_ == 0 else []); ax.tick_params(labelsize=5, length=1.5, pad=1); ax.set_title(tt, fontsize=6.38, color=GRN, pad=3)
    ax.set_xlabel('$s$ (h)', fontsize=5.83, labelpad=0.5)
    if j_ == 0: ax.set_ylabel('$t$ (h)', fontsize=5.83); ax.yaxis.set_label_coords(-0.185, 0.5)
ax = fig.add_axes([0.888, 0.668, 0.095, 0.212]); tt_ = np.arange(48) / 2
for (nm, g_), col in zip(gam.items(), [RED, GRN, AMB, VIO]): ax.plot(tt_, g_, color=col, lw=0.9, label=nm)
ax.axhline(0, color='k', lw=0.4); clean(ax, left=True); ax.set_xticks([0, 12, 24]); ax.locator_params(axis='y', nbins=3); ax.set_title('$\\gamma(t)$ (GW)', fontsize=6.38, color=GRN, pad=3)
ax.set_xlabel('$t$ (h)', fontsize=5.83, labelpad=0.5)
fig.text(0.885, 0.615, '\u2014 holiday', color=RED, fontsize=5.72, ha='right'); fig.text(0.892, 0.615, '\u2014 Christmas', color=GRN, fontsize=5.72); fig.text(0.885, 0.598, '\u2014 Boxing Day', color=AMB, fontsize=5.72, ha='right'); fig.text(0.892, 0.598, '\u2014 New Year', color=VIO, fontsize=5.72)
fig.text(0.766, 0.574, '$A_d=\\alpha+\\sum_\\ell\\int\\beta_\\ell X_{d-\\ell}+\\gamma^{\\top}\\!\\kappa(c_d)$', ha='center', fontsize=6.38, color='#17202a')
fig.text(0.766, 0.543, 'ridge, cross-fitted', ha='center', fontsize=6.05, color=TXT)
# ---------------- IV
ax = fig.add_axes([0.012, 0.018, 0.684, 0.418]); ax.set_xlim(0, 100); ax.set_ylim(0, 40); ax.axis('off')
KY = (40 / (0.418 * fig.get_size_inches()[1])) / (100 / (0.684 * fig.get_size_inches()[0]))   # y units per x unit on paper
round_ = lambda xy, r, **kw: Ellipse(xy, 2 * r, 2 * r * KY, **kw)   # a circle that stays round on the page
def sparkd(c, x0, y0, w, h, lo=None, hi=None, **kw):
    lo = c.min() if lo is None else lo; hi = c.max() if hi is None else hi; ax.plot(x0 + w * np.linspace(0, 1, len(c)), y0 + h * (c - lo) / (hi - lo + 1e-9), **kw)
def calicon(x, y, s=1.0):
    ax.add_patch(Rectangle((x, y), 2.6 * s, 2.6 * s, fc='white', ec=TXT, lw=0.5, zorder=5)); ax.add_patch(Rectangle((x, y + 1.95 * s), 2.6 * s, 0.65 * s, fc=RED, ec=TXT, lw=0.5, zorder=6))
    for a_ in range(3):
        for b_ in range(2): ax.add_patch(Rectangle((x + 0.35 * s + 0.7 * s * a_, y + 0.3 * s + 0.75 * s * b_), 0.42 * s, 0.42 * s, fc=GREY, ec='none', zorder=6))
ys = list(np.linspace(33.5, 4.1, len(lags) + 1)); names = ['$A_d$'] + ['$d{-}' + str(l_) + '$' for l_ in lags]
curves = [A[k]] + [Yr[tgt - l] for l in lags]
cols = [AMB] + [RED if (cal['hol'][tgt - l] > 0 or cal['spec'][tgt - l] > 0) else GRN for l in lags]
ax.text(1.0, 38.9, 'functional tokens', ha='left', fontsize=6.6, weight='bold', color='#17202a')
for j, (yy, nm, cc, col) in enumerate(zip(ys, names, curves, cols)):
    ax.add_patch(FancyBboxPatch((6.2, yy - 1.9), 8.2, 3.8, boxstyle='round,pad=0,rounding_size=0.5', fc='white', ec=col, lw=0.7, zorder=3))
    sparkd(cc, 6.7, yy - 1.4, 7.2, 2.8, color=col, lw=0.8, ls='--' if j == 0 else '-', zorder=4); ax.text(5.6, yy, nm, ha='right', va='center', fontsize=6.38, color=col)
    ax.plot([14.4, 19.0], [yy, 21.0], color=GREY, lw=0.5, zorder=1)
ax.text(10.2, 1.2, 'FiLM by lag and calendar', ha='center', fontsize=5.83, color=TXT)
ax.imshow(Kf, cmap='Blues', extent=(19.2, 29.2, 14.0, 28.0), aspect='auto', zorder=2); ax.add_patch(Rectangle((19.2, 14.0), 10, 14, fc='none', ec=BLU, lw=0.7, zorder=3))
ax.text(24.2, 29.2, 'integral operator', ha='center', fontsize=6.16, color=BLU, weight='bold'); ax.text(24.2, 12.6, 'learned $|\\mathcal{K}(t,s)|$', ha='center', fontsize=5.94, color=BLU)
ax.text(24.2, 10.9, '2 blocks', ha='center', fontsize=5.72, color=TXT)
lane = np.linspace(31.0, 9.0, len(cols)); hub = (45.0, 20.0)
for j in range(len(cols)):
    ax.plot([29.2, 33.0], [21.0, lane[j]], color=GREY, lw=0.4, zorder=1); ax.scatter([33.6], [lane[j]], s=9, color=cols[j], zorder=4)
    ax.plot([33.6, hub[0]], [lane[j], hub[1]], color=ORG, lw=1.1, alpha=0.75, solid_capstyle='round', zorder=2)
ax.scatter([hub[0]], [hub[1]], s=70, color=ORG, zorder=5, edgecolor='white', lw=0.6)
ax.text(39.5, 33.6, 'time-of-day attention', ha='center', fontsize=6.16, color=ORG, weight='bold'); ax.text(39.5, 31.9, 'query: calendar $c_d$', ha='center', fontsize=5.61, color=TXT)
calicon(43.9, 23.0, 0.8)
lay = [(50.0, 5), (54.0, 6), (58.0, 5)]; P = [[(x, y) for y in np.linspace(13.5, 26.5, n)] for x, n in lay]
for a_, b_ in zip(P[:-1], P[1:]):
    for p in a_:
        for q_ in b_: ax.plot([p[0], q_[0]], [p[1], q_[1]], color=GREY, lw=0.25, zorder=1)
for p in P[0]: ax.plot([hub[0], p[0]], [hub[1], p[1]], color=GREY, lw=0.3, zorder=1)
for pp, col in zip(P, [BLU, VIO, BLU]): ax.scatter([p[0] for p in pp], [p[1] for p in pp], s=9, color=col, zorder=4)
ax.text(54.0, 10.8, 'functional decoder', ha='center', fontsize=5.94, color=TXT)
ex = [(65.0, y) for y in (29.0, 23.0, 17.0, 11.0)]; sig = (71.2, 20.0)
for j, (x, y) in enumerate(ex):
    for p in P[-1]: ax.plot([p[0], x], [p[1], y], color=GREY, lw=0.2, zorder=1)
    ax.add_patch(round_((x, y), 1.7, fc='white', ec=VIO, lw=0.8, zorder=4)); ax.text(x, y, f'$f_{j + 1}$', ha='center', va='center', fontsize=6.16, color=VIO, zorder=5)
    ax.plot([x + 1.7, sig[0]], [y, sig[1]], color=VIO, lw=1.1, alpha=0.8, zorder=2)
ax.scatter([sig[0]], [sig[1]], s=55, color=VIO, zorder=5, edgecolor='white', lw=0.6); ax.text(sig[0], sig[1], '$\\Sigma$', ha='center', va='center', fontsize=5.5, color='white', zorder=6)
ax.text(65.0, 33.6, 'calendar experts', ha='center', fontsize=6.16, color=VIO, weight='bold'); ax.text(65.0, 6.6, 'router $\\pi_e(c_d)$', ha='center', fontsize=5.72, color=TXT)
ax.add_patch(FancyBboxPatch((74.2, 14.5), 8.6, 11.0, boxstyle='round,pad=0,rounding_size=0.6', fc='white', ec=TEAL, lw=0.7, zorder=3))
sparkd(ga, 74.8, 15.5, 7.4, 9.0, 0.0, 1.0, color=TEAL, lw=0.9, zorder=4); ax.text(78.5, 26.6, 'gate $g(t,c_d)$', ha='center', fontsize=6.16, color=TEAL, weight='bold')
ax.text(78.5, 12.9, 'time of day', ha='center', fontsize=5.61, color=TXT)
for (x0, x1) in [(45.8, 49.3), (72.2, 74.0), (82.9, 85.0)]: ax.annotate('', xy=(x1, 20.0), xytext=(x0, 20.0), arrowprops=dict(arrowstyle='-|>', color=TXT, lw=0.6, mutation_scale=6))
ax.add_patch(round_((86.4, 20.0), 1.3, fc='white', ec='#17202a', lw=0.7, zorder=5)); ax.text(86.4, 20.0, '+', ha='center', va='center', fontsize=7.7, zorder=6)
ax.plot([14.4, 15.4, 15.4, 86.4, 86.4], [33.5, 33.5, 38.2, 38.2, 21.3], color=AMB, lw=1.0, ls='--', zorder=1)
ax.text(50.0, 38.9, 'anchor path:  $\\widehat X_d=A_d+g\\,\\sigma_d\\,r_d$   (update 0: $r\\equiv0$, SAFE = anchor)', ha='center', fontsize=6.05, color=AMB)
lo2, hi2 = min(LO.min(), yt[k].min(), A[k].min()), max(HI.max(), yt[k].max(), A[k].max()); xx = 88.2 + 10.6 * np.linspace(0, 1, 48); f_ = lambda c: 11.5 + 16.5 * (c - lo2) / (hi2 - lo2)
ax.fill_between(xx, f_(LO), f_(HI), color='#f5b7b1', alpha=0.8, lw=0, zorder=2)
ax.plot(xx, f_(A[k]), color=AMB, lw=0.8, ls='--', zorder=4); ax.plot(xx, f_(S[k]), color=RED, lw=0.9, zorder=5)
ax.annotate('', xy=(88.1, 20.0), xytext=(87.7, 20.0), arrowprops=dict(arrowstyle='-|>', color=TXT, lw=0.6, mutation_scale=6))
ax.text(93.5, 33.4, '$\\widehat X_d(t)$', ha='center', fontsize=6.6, weight='bold', color='#17202a')
ax.text(93.5, 31.6, pd.Timestamp(d['dates'][tgt]).strftime('%-d %b %Y'), ha='center', fontsize=5.83, color=RED); ax.text(93.5, 29.9, 'public holiday', ha='center', fontsize=5.61, color=RED)
for (x_, y_, s_, c_) in [(88.2, 7.3, 'anchor', AMB), (88.2, 5.6, 'SAFE', RED), (88.2, 3.9, '80% band', '#d98880')]:
    ax.text(x_, y_, '\u2014 ' + s_, fontsize=5.72, color=c_)
mae_a, mae_s = np.abs(A[k] - yt[k]).mean(), np.abs(S[k] - yt[k]).mean()

# ---------------- V
ax = fig.add_axes([0.762, 0.275, 0.214, 0.13]); xs = np.array([s_ for s_, _ in vc]); vs = np.array([v_ for _, v_ in vc])
ax.plot(xs, vs, color=BLU, lw=0.8, marker='o', ms=1.6); ax.scatter([0], [vs[0]], s=14, color=AMB, zorder=5); b_ = int(np.argmin(vs)); ax.scatter([xs[b_]], [vs[b_]], s=30, marker='*', color=RED, zorder=6)
ax.plot([0.03], [-0.415], 'o', ms=3.6, color=AMB, transform=ax.transAxes, clip_on=False); ax.text(0.07, -0.415, 'update 0 = anchor', transform=ax.transAxes, ha='left', va='center', fontsize=5.9, color=AMB); ax.plot([0.57], [-0.415], '*', ms=6, color=RED, transform=ax.transAxes, clip_on=False); ax.text(0.615, -0.415, 'selected update', transform=ax.transAxes, ha='left', va='center', fontsize=5.9, color=RED)
clean(ax, left=True); ax.set_xlim(-60, xs.max() + 60); ax.set_xticks([0]); ax.set_yticks([]); ax.set_xlabel('training updates', fontsize=5.94, labelpad=1); ax.set_ylabel('validation error', fontsize=5.94, labelpad=1); ax.set_title('anchor-fallback selection', fontsize=6.38, color=BLU, pad=1.5, loc='left')
for i_, (txt_, col_) in enumerate([('split-conformal calibration: 80% band', VIO), ('refit on training + validation years', AMB), ('rolling day-ahead forecasts of the test year', BLU), ('DM tests, model confidence set, Wilcoxon\u2013Holm', RED)]):
    y_ = 0.203 - 0.0495 * i_
    fig.text(0.853, y_, txt_, ha='center', va='center', fontsize=5.94, color='#17202a', bbox=dict(boxstyle='round,pad=0.38', fc='white', ec=col_, lw=0.8))
    if i_ > 0: arrow(0.853, y_ + 0.0335, 0.853, y_ + 0.016)


def check():
    fig.canvas.draw(); rr = fig.canvas.get_renderer(); Wp, Hp = fig.canvas.get_width_height(); bad = []
    T = [t for t in fig.texts] + [t for a_ in fig.axes for t in a_.texts] + [a_.title for a_ in fig.axes if a_.get_title()]
    T += [lbl for a_ in fig.axes if a_.axison for lbl in a_.get_xticklabels() + a_.get_yticklabels() if lbl.get_text()] + [a_.xaxis.label for a_ in fig.axes if a_.get_xlabel()] + [a_.yaxis.label for a_ in fig.axes if a_.get_ylabel()]
    T = [t for t in T if t.get_text().strip() and t.get_visible() and not (t.axes is not None and not t.axes.axison and t not in t.axes.texts)]; bb = [t.get_window_extent(rr) for t in T]
    for i in range(len(T)):
        for j in range(i + 1, len(T)):
            if bb[i].overlaps(bb[j]) and bb[i].width > 0 and bb[j].width > 0: bad.append(('overlap', T[i].get_text()[:22], T[j].get_text()[:22]))
    for t, b in zip(T, bb):
        cx, cy = (b.x0 + b.x1) / 2 / Wp, (b.y0 + b.y1) / 2 / Hp; ok = False
        for key, (x0, x1, (y0, y1)) in PAN.items():
            if x0 <= cx <= x1 and y0 <= cy <= y1: ok = b.x0 >= x0 * Wp - 1 and b.x1 <= x1 * Wp + 1 and b.y0 >= y0 * Hp - 1 and b.y1 <= y1 * Hp + 1
        if not ok: bad.append(('outside panel', t.get_text()[:30]))
    return bad
bad = check(); print('problems:', bad[:30], len(bad))
fig.savefig('fig1_safe.pdf'); fig.savefig('fig1_safe.png', dpi=260); print('day', pd.Timestamp(d['dates'][tgt]).date())

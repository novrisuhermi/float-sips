"""Cell-style overview figure (Fig. 1) from the East Java data and fitted outputs."""
import sys, json, os, numpy as np, pandas as pd
sys.path.insert(0, '/home/claude/code')
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import data, figcheck
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans'], 'font.size': 6.5, 'pdf.fonttype': 42, 'mathtext.fontset': 'dejavusans'})
NAVY, ORG, GRN, GREY, RED, TXT = '#1f3b73', '#d35400', '#1e8449', '#b8bec4', '#c0392b', '#566573'
R = '/home/claude/res'
d = data.load('EJ'); Y = d['Y'][0] / 1e3; dates = d['dates']; cal = d['cal']; tr, va, te = d['split']
s = json.load(open(f'{R}/sips_EJ.json')); pi = np.array(s['per'][0]['pi']); se = np.array(s['per'][0]['se']); lags = s['lags']
tgt = [k for k in range(tr + va + 14, len(dates) - 8) if cal['hol'][k - 1] == 1 and cal['hol'][k] == 0 and cal['spec'][k] == 0 and 1 <= cal['dow'][k] <= 4][0]
fig = plt.figure(figsize=(7.16, 3.6))
PAN = [(0.005, 0.318), (0.326, 0.639), (0.647, 0.995)]
def panel(k, col, title, sub):
    x0, x1 = PAN[k]
    fig.patches.append(FancyBboxPatch((x0, 0.015), x1 - x0, 0.97, boxstyle='round,pad=0,rounding_size=0.012', transform=fig.transFigure, fc=col, ec='none', zorder=-5))
    fig.text(x0 + 0.012, 0.965, title, fontsize=8.3, weight='bold', color='#17202a', va='top')
    fig.text(x0 + 0.012, 0.912, sub, fontsize=5.9, color=TXT, va='top')
def arrow(x0, y0, x1, y1, col=TXT, ls='-'):
    fig.patches.append(FancyArrowPatch((x0, y0), (x1, y1), transform=fig.transFigure, arrowstyle='-|>', mutation_scale=7, lw=1.0, color=col, linestyle=ls))
def clean(ax):
    for sp in ['top', 'right', 'left']: ax.spines[sp].set_visible(False)
    ax.set_yticks([]); ax.patch.set_alpha(0)
panel(0, '#eaf2fb', 'I   Fold the day', 'daily and weekly cycles \u2192 daily curves')
panel(1, '#fdf2e9', 'II   Screen the lags (SIPS)', 'daily aggregate \u2192 SARIMA \u2192 implied weights')
panel(2, '#e9f7ef', 'III   Learn the operator (FLOAT)', 'selected days \u2192 functional tokens \u2192 forecast')
# ---- I
i0 = np.where(dates == pd.Timestamp('2023-03-06'))[0][0]
ax = fig.add_axes([0.035, 0.655, 0.265, 0.17]); seg = Y[i0:i0 + 14].ravel()
for k in range(14):
    if cal['dow'][i0 + k] >= 5: ax.axvspan(k, k + 1, color='#fad7a0', lw=0, alpha=0.7)
ax.plot(np.arange(len(seg)) / 48, seg, color=NAVY, lw=0.55); clean(ax); ax.set_xlim(0, 14); ax.set_xticks([0, 7, 14]); ax.set_xticklabels(['Mon', 'Mon', 'Mon']); ax.tick_params(labelsize=5.5, length=1.5, pad=1)
ax.set_title('half-hourly load, two weeks', fontsize=6, color=NAVY, loc='left', pad=2)
arrow(0.16, 0.6, 0.16, 0.54); fig.text(0.168, 0.57, 'fold by day', fontsize=5.8, color=TXT, va='center')
ax = fig.add_axes([0.03, 0.06, 0.275, 0.45]); K = 12; lo, hi = Y[i0:i0 + K].min(), Y[i0:i0 + K].max()
for j in range(K - 1, -1, -1):
    x = np.linspace(0, 1, 48) + 0.06 * j; y = (Y[i0 + j] - lo) / (hi - lo) + 0.17 * j
    ax.fill_between(x, y, 0.17 * j - 0.04, color='white', alpha=0.95, zorder=2 * (K - j), lw=0)
    ax.plot(x, y, color=ORG if cal['dow'][i0 + j] >= 5 else NAVY, lw=0.9, zorder=2 * (K - j) + 1)
ax.set_xlim(-0.2, 1.9); ax.set_ylim(-0.35, 0.17 * K + 1.05); ax.axis('off')
ax.annotate('', xy=(1.0, -0.17), xytext=(0, -0.17), arrowprops=dict(arrowstyle='->', color=TXT, lw=0.7)); ax.text(0.5, -0.32, 'time of day $t$', ha='center', fontsize=5.8, color=TXT)
ax.annotate('', xy=(0.06 * K, 0.17 * K - 0.1), xytext=(-0.08, -0.08), arrowprops=dict(arrowstyle='->', color=TXT, lw=0.7)); ax.text(-0.19, 0.55, 'day $d$', fontsize=5.8, rotation=63, color=TXT)
ax.text(1.42, 0.42, 'weekday', color=NAVY, fontsize=5.8); ax.text(1.42, 0.22, 'weekend', color=ORG, fontsize=5.8)
# ---- II
dm = Y.mean(1); yr = (dates >= '2022-01-03') & (dates < '2022-06-27')
ax = fig.add_axes([0.35, 0.67, 0.27, 0.155]); ax.plot(np.arange(yr.sum()), dm[yr], color=ORG, lw=0.6); clean(ax); ax.set_xticks([])
ax.set_title('daily aggregate $y_d$ (weekly cycle)', fontsize=6, color=ORG, loc='left', pad=2)
arrow(0.4825, 0.66, 0.4825, 0.605)
fig.patches.append(FancyBboxPatch((0.343, 0.48), 0.279, 0.118, boxstyle='round,pad=0.002,rounding_size=0.01', transform=fig.transFigure, fc='white', ec=ORG, lw=0.9))
fig.text(0.4825, 0.539, 'regression-SARIMA, calendar-adjusted\nimplied weights $\\pi(B)=a(B)/b(B)$\ndelta-method s.e., BH-FDR, Akaike avg.', ha='center', va='center', fontsize=5.6, linespacing=1.4)
arrow(0.4825, 0.475, 0.4825, 0.425)
ax = fig.add_axes([0.392, 0.1, 0.232, 0.29]); jj = np.arange(1, 15)
ax.bar(jj, pi, yerr=1.96 * se, width=0.72, color=[ORG if l in lags else GREY for l in jj], error_kw=dict(lw=0.45, ecolor='#7f8c8d', capsize=0))
ax.axhline(0, color='k', lw=0.4); ax.set_xticks([1, 2, 7, 8, 14]); ax.set_xlabel('lag (days)', fontsize=5.8, labelpad=1); ax.set_ylabel('$\\bar\\pi_j$', fontsize=6.5, labelpad=1)
ax.tick_params(labelsize=5.5, length=1.5, pad=1)
for sp in ['top', 'right']: ax.spines[sp].set_visible(False)
ax.patch.set_alpha(0); ax.text(14.5, max(pi) * 0.98, 'selected:\n{1, 2, 7, 8, 14}\n5 of 14 days', ha='right', va='top', fontsize=5.8, color=ORG)
# ---- III
fig.text(0.66, 0.855, 'functional tokens', fontsize=6, color=GRN, weight='bold', va='center')
dn = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
for k, l in enumerate(lags):
    y0 = 0.7 - k * 0.135; dd = tgt - l; sp_ = cal['hol'][dd] == 1 or cal['spec'][dd] > 0
    ax = fig.add_axes([0.66, y0, 0.07, 0.095]); ax.plot(Y[dd], color=RED if sp_ else GRN, lw=0.8); ax.axis('off')
    fig.text(0.735, y0 + 0.062, f'$d{{-}}{l}$', fontsize=5.9, va='center')
    fig.text(0.735, y0 + 0.027, dn[cal['dow'][dd]] + (' (hol.)' if sp_ else ''), fontsize=5.1, color=RED if sp_ else TXT, va='center')
ax = fig.add_axes([0.79, 0.44, 0.085, 0.36]); ax.set_xlim(0, 3.4); ax.set_ylim(-0.3, 5.0); ax.axis('off')
pos = [[(x, y) for y in np.linspace(0.3, 4.7, n)] for x, n in zip([0.2, 1.1, 2.1, 3.1], [5, 6, 6, 4])]
for a_, b_ in zip(pos[:-1], pos[1:]):
    for p_ in a_:
        for q_ in b_: ax.plot([p_[0], q_[0]], [p_[1], q_[1]], color='#95a5a6', lw=0.25, alpha=0.7, zorder=1)
for pp, col in zip(pos, [GRN, NAVY, ORG, RED]): ax.scatter([p_[0] for p_ in pp], [p_[1] for p_ in pp], s=14, color=col, edgecolor='white', lw=0.4, zorder=3)
fig.text(0.8325, 0.82, 'integral kernels', fontsize=5.5, color=NAVY, ha='center', va='center')
fig.text(0.8325, 0.418, '+ lag attention', fontsize=5.5, color=ORG, ha='center', va='center')
fig.text(0.8325, 0.375, 'FLOAT (55 k param.)', ha='center', fontsize=5.8, weight='bold', color='#17202a', va='center')
arrow(0.772, 0.62, 0.788, 0.62)
fn = f'{R}/EJ/attn_FLOAT_sips_s0.npz'
if os.path.exists(fn):
    z = np.load(fn); surf = np.einsum('th,nkh->kt', z['G'], z['A'].astype(float)) / len(z['A'])
    ax = fig.add_axes([0.81, 0.075, 0.06, 0.2]); ax.imshow(surf, aspect='auto', cmap='magma', extent=[0, 24, len(lags) - .5, -.5])
    ax.set_yticks(range(len(lags))); ax.set_yticklabels(lags); ax.set_xticks([0, 24]); ax.tick_params(labelsize=4.8, length=1.2, pad=1)
    ax.set_title('lag attention', fontsize=5.5, pad=2)
    arrow(0.84, 0.355, 0.84, 0.3, ls='--')
pz = np.load(f'{R}/EJ/pred_FLOAT_sips_s0.npy'); Z, mu, sd = data.standardize(d)
ax = fig.add_axes([0.9, 0.56, 0.085, 0.24]); ax.plot(np.arange(48) / 2, Y[tgt], color='k', lw=0.8, label='actual')
ax.plot(np.arange(48) / 2, (pz[tgt - tr - va] * sd[0] + mu[0]) / 1e3, color=RED, lw=0.9, label='FLOAT'); clean(ax); ax.set_xticks([0, 24]); ax.tick_params(labelsize=4.8, length=1.2, pad=1)
ax.set_title('next day', fontsize=5.6, pad=2); ax.legend(frameon=False, fontsize=4.8, loc='lower right', handlelength=0.9, borderaxespad=0.1)
arrow(0.878, 0.62, 0.895, 0.62)
ax = fig.add_axes([0.9, 0.1, 0.085, 0.24]); o = tgt - tr - va; seg = Y[tgt:tgt + 7].ravel(); ax.plot(np.arange(len(seg)) / 48, seg, color='k', lw=0.5)
fm = f'{R}/EJ/mpred_FLOAT_sips_s0.npy'
if os.path.exists(fm): ax.plot(np.arange(7 * 48) / 48, (np.load(fm)[o].ravel() * sd[0] + mu[0]) / 1e3, color=RED, lw=0.6)
clean(ax); ax.set_xticks([0, 7]); ax.set_xticklabels(['$d$', '$d{+}7$']); ax.tick_params(labelsize=4.8, length=1.2, pad=1); ax.set_title('next seven days', fontsize=5.6, pad=2)
arrow(0.9425, 0.505, 0.9425, 0.4, col=RED); fig.text(0.948, 0.455, 'feed\nback', fontsize=5, color=RED, va='center', linespacing=1.1)
issues = figcheck.check(fig, panels=[(a, b, 0.015, 0.985) for a, b in PAN])
print('overview issues:', issues if issues else 'none')
fig.savefig('/home/claude/paper/Fig_overview.pdf'); fig.savefig('/home/claude/paper/Fig_overview.png', dpi=220)

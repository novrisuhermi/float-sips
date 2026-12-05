"""Architecture figure of SAFE (statistically anchored functional experts)."""
import os, sys, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, 'tools'))
from make_readme_figures import check
OUT = os.path.join(ROOT, 'docs', 'assets'); plt.rcParams.update({'font.family': 'DejaVu Sans'})
C = dict(stat='#b45309', tok='#0f766e', op='#6d28d9', att='#be123c', moe='#2563eb', out='#15803d', ink='#111827', sub='#4b5563')


def box(fig, x, y, w, h, title, body, col, fs=8.6, bfs=6.9):
    fig.patches.append(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.0,rounding_size=0.012', transform=fig.transFigure, fc=col, ec=col, alpha=0.09, lw=0, zorder=-2))
    fig.patches.append(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.0,rounding_size=0.012', transform=fig.transFigure, fc='none', ec=col, lw=1.3, zorder=-1))
    fig.text(x + 0.008, y + h - 0.03, title, color=col, fontsize=fs, fontweight='bold', va='top')
    fig.text(x + 0.008, y + h - 0.085, body, color=C['sub'], fontsize=bfs, va='top', linespacing=1.3)
    return (x, y, w, h)


def arrow(fig, p, q, col=None, ls='-'):
    fig.patches.append(FancyArrowPatch(p, q, transform=fig.transFigure, arrowstyle='-|>', mutation_scale=11, color=col or C['sub'], lw=1.1, linestyle=ls))


fig = plt.figure(figsize=(14, 6.2), dpi=200)
# row 1: statistical structure and anchor
r1y, r1h = 0.68, 0.27
b1 = box(fig, 0.01, r1y, 0.15, r1h, 'Daily curves', 'X_d(t), t = 1..m\ncalendar c_d: weekday,\nholiday, festival window,\nRamadan, annual phase', C['ink'])
b2 = box(fig, 0.19, r1y, 0.17, r1h, 'SIPS  (short lags)', 'weekly regression-SARIMA\nimplied AR weights pi_j\ndelta-method SE, Akaike\naveraging, BH-FDR, mass rule', C['stat'])
b3 = box(fig, 0.39, r1y, 0.17, r1h, 'SIPS-L  (long lags)', 'residual autocorrelation\nat 357..728 d and Hijri map\nBH-FDR, round to weeks,\nvalidation gate', C['stat'])
b4 = box(fig, 0.59, r1y, 0.19, r1h, 'Statistical anchor  A_d', 'functional AR on screened lags\n+ calendar coefficient functions\nridge, closed form; cross-fitted\non training days (5 blocks)', C['stat'])
b5 = box(fig, 0.81, r1y, 0.18, r1h, 'Screened structure', 'S = {1, 2, 7, 8, 14}\nS_L = {364}  (Queensland)\nprior weights w_l ~ |pi_l|', C['stat'])
for (pa, pb) in [(b1, b2), (b2, b3), (b3, b4)]: arrow(fig, (pa[0] + pa[2] + 0.004, r1y + r1h / 2), (pb[0] - 0.004, r1y + r1h / 2))
arrow(fig, (b3[0] + b3[2] / 2, r1y), (b5[0] + 0.03, r1y - 0.0), C['stat'], ':')
# row 2: neural correction
r2y, r2h = 0.29, 0.30
c1 = box(fig, 0.01, r2y, 0.15, r2h, 'Functional tokens', 'anchor token A_d\nlag tokens X_{d-l}, l in S u S_L\nlift [value, Fourier(t)]\nFiLM(lag, calendar of day)', C['tok'])
c2 = box(fig, 0.19, r2y, 0.15, r2h, 'Integral operators', '2 FLOAT blocks:\nlow-rank spline kernel\nk(t,s) = sum phi_r(t) A_r psi_r(s)\n+ pointwise GELU layer', C['op'])
c3 = box(fig, 0.37, r2y, 0.16, r2h, 'Daypart lag attention', 'H = 4 smooth daypart gates\nquery: target-day calendar\nkeys: token summaries + lag\nbias: beta_h log w_l (SIPS prior)', C['att'])
c4 = box(fig, 0.56, r2y, 0.14, r2h, 'Functional decoder', 'calendar FiLM of the\ntarget day, 1 FLOAT block,\nlayer normalisation', C['op'])
c5 = box(fig, 0.73, r2y, 0.13, r2h, 'Calendar MoE', '4 correction experts\nrouter: softmax over\nexperts from c_d\nmean + 2 quantile offsets', C['moe'])
c6 = box(fig, 0.88, r2y, 0.11, r2h, 'Gated output', 'g(t, c_d) in (0, 1)\nY = A + g * R * s\ninterval [L, U],\nconformal widening', C['out'])
for (pa, pb) in [(c1, c2), (c2, c3), (c3, c4), (c4, c5), (c5, c6)]: arrow(fig, (pa[0] + pa[2] + 0.004, r2y + r2h / 2), (pb[0] - 0.004, r2y + r2h / 2))
arrow(fig, (b4[0] + 0.02, r1y - 0.004), (c1[0] + c1[2] - 0.02, r2y + r2h + 0.004), C['stat'])
arrow(fig, (b4[0] + b4[2] - 0.01, r1y - 0.004), (c6[0] + 0.03, r2y + r2h + 0.004), C['stat'])
# row 3: training
r3y, r3h = 0.03, 0.18
d1 = box(fig, 0.01, r3y, 0.31, r3h, 'Training', 'loss: MSE + 0.5 (pinball_0.1 + pinball_0.9);  Adam, 2000 updates max\nresidual targets use cross-fitted anchors; early stopping on validation\nincludes update 0 (= the anchor): the network can only be kept if it helps', C['ink'], bfs=6.8)
d2 = box(fig, 0.35, r3y, 0.30, r3h, 'Refit and ensemble', 'refit anchor and network on training + validation data\nwith the selected number of updates; average 3 seeds;\nconformal widening from validation scores', C['ink'], bfs=6.8)
d3 = box(fig, 0.68, r3y, 0.31, r3h, 'Outputs and diagnostics', 'day-ahead and recursive 1-7 day curves; 80% intervals;\nattention over tokens, expert routing by calendar,\ncorrection gate by time of day and day type', C['ink'], bfs=6.8)
bad = check(fig); fig.savefig(os.path.join(OUT, 'safe_architecture.png'), dpi=200, facecolor='white'); print('overlaps/outside:', bad)

"""Figures for the README: framework overview and SIPS / SIPS-L screening (public data or aggregate statistics only)."""
import os, sys, json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, 'code'))
import data
RES = os.environ.get('FLOAT_RES', os.path.join(ROOT, 'results')); OUT = os.path.join(ROOT, 'docs', 'assets'); os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.linewidth': 0.6})
C = dict(ink='#111827', sub='#4b5563', blue='#2563eb', teal='#0f766e', amber='#b45309', rose='#be123c', violet='#6d28d9', green='#15803d', grey='#d1d5db')


def check(fig):
    """No text may overlap another text or leave its panel; returns the list of problems."""
    fig.canvas.draw(); r = fig.canvas.get_renderer(); bad = []
    T = [t for t in fig.texts if t.get_text().strip()] + [t for ax in fig.axes for t in ax.texts if t.get_text().strip()]
    bb = [t.get_window_extent(r) for t in T]
    for i in range(len(T)):
        for j in range(i + 1, len(T)):
            if bb[i].overlaps(bb[j]): bad.append(('overlap', T[i].get_text()[:20], T[j].get_text()[:20]))
    W, H = fig.canvas.get_width_height()
    for t, b in zip(T, bb):
        if b.x0 < 0 or b.y0 < 0 or b.x1 > W or b.y1 > H: bad.append(('outside', t.get_text()[:20]))
    return bad


def inside(fig, axes, rects):
    """Every mini plot, with its tick labels and axis labels, must lie inside its panel."""
    fig.canvas.draw(); r = fig.canvas.get_renderer(); W, H = fig.canvas.get_width_height(); bad = []
    for k, (a, (x, y, w, h)) in enumerate(zip(axes, rects)):
        b = a.get_tightbbox(r)
        if b.x0 < x * W or b.x1 > (x + w) * W or b.y0 < y * H or b.y1 > (y + h) * H: bad.append(('plot leaves panel', k + 1))
    return bad


def framework():
    fig = plt.figure(figsize=(13, 4.0), dpi=200); n = 6; m0, gap = 0.008, 0.026; w = (1 - 2 * m0 - (n - 1) * gap) / n; y0, h = 0.05, 0.9
    spec = [('Load series', C['blue'], 'half-hourly or hourly\ndemand with daily,\nweekly and annual cycles'),
            ('Daily curves', C['teal'], 'fold the series into\none curve per day\nX_d(t), t = 1..m'),
            ('SIPS', C['violet'], 'weekly regression-SARIMA\n-> implied AR weights\n-> FDR + mass rule'),
            ('SIPS-L', C['rose'], 'residual screening of\nlong and calendar lags\n(annual, Hijri, ...)'),
            ('Experts', C['amber'], 'functional AR + calendar\nfunctions (FARX), neural\nforecasters, FLOAT'),
            ('Combination', C['green'], 'weights estimated on\nout-of-sample validation\nforecasts')]
    axes, rects = [], []
    for k, (ti, col, sub) in enumerate(spec):
        x = m0 + k * (w + gap)
        fig.patches.append(FancyBboxPatch((x, y0), w, h, boxstyle='round,pad=0.0,rounding_size=0.015', transform=fig.transFigure, fc='white', ec=col, lw=1.5, zorder=-2))
        fig.patches.append(FancyBboxPatch((x, y0 + h - 0.11), w, 0.11, boxstyle='round,pad=0.0,rounding_size=0.015', transform=fig.transFigure, fc=col, ec=col, lw=1.5, alpha=0.12, zorder=-1))
        rects.append((x, y0, w, h))
        fig.text(x + 0.01, y0 + h - 0.055, f'{k + 1}  {ti}', color=col, fontsize=10.5, fontweight='bold', va='center')
        fig.text(x + 0.01, y0 + h - 0.14, sub, color=C['sub'], fontsize=7.4, va='top', linespacing=1.3)
        axes.append(fig.add_axes([x + 0.034, y0 + 0.12, w - 0.046, 0.33]))
        if k < n - 1:
            fig.patches.append(FancyArrowPatch((x + w + 0.003, y0 + h / 2), (x + w + gap - 0.003, y0 + h / 2), transform=fig.transFigure, arrowstyle='-|>', mutation_scale=13, color=C['sub'], lw=1.2))
    d = data.load('VIC'); Y = d['Y'][0] / 1000.0
    a = axes[0]; a.plot(np.arange(3 * 48) / 48, Y[400:403].ravel(), color=C['blue'], lw=1.0); a.set_xlabel('days', fontsize=7); a.set_ylabel('GW', fontsize=7)
    a = axes[1]; Z = Y[400:430]; Zn = (Z - Z.mean(1, keepdims=True)) / Z.std(1, keepdims=True); t = np.arange(48) / 2
    for z in Zn: a.plot(t, z, color=C['teal'], lw=0.5, alpha=0.35)
    a.plot(t, Zn.mean(0), color=C['teal'], lw=1.6); a.set_xlabel('hour of day', fontsize=7); a.set_yticks([])
    sp = json.load(open(f'{RES}/sips_QLD.json')); p = sp['per'][0]; pi = np.abs(np.array(p['pi'])); sel = set(sp['lags'])
    a = axes[2]; a.bar(np.arange(1, 15), pi, color=[C['violet'] if j in sel else C['grey'] for j in range(1, 15)], width=0.75)
    a.set_xticks([1, 7, 14]); a.set_xlabel('lag (days)', fontsize=7); a.set_ylabel('|weight|', fontsize=7)
    L = json.load(open(f'{RES}/sips_long.json'))['QLD_2024']; ks = ['357', '364', '365', '371', '728']
    a = axes[3]; a.bar(range(len(ks)), [L[k]['r'] for k in ks], color=[C['rose'] if L[k]['selected'] else C['grey'] for k in ks], width=0.7)
    a.axhline(1.96 / np.sqrt(L['365']['n']), color=C['sub'], lw=0.6, ls='--'); a.axhline(0, color=C['ink'], lw=0.5)
    a.set_xticks(range(len(ks))); a.set_xticklabels(['357', '364', '365', '371', 'Hij.'], fontsize=6.5); a.set_ylabel('resid. corr.', fontsize=7)
    tz, mu, sd = None, None, None
    pf = np.load(f'{RES}/VIC_p1/pred_FLOAT_s0.npy'); pr = np.load(f'{RES}/VIC_p1/pred_FARX_s0.npy')
    from exp import Task
    tk = Task('VIC'); tr, va, te = tk.split; k = 40; yy = tk.Z[0, tr + va + k].numpy() * tk.sd[0] + tk.mu[0]
    f1 = pf[k] * tk.sd[0] + tk.mu[0]; f2 = pr[k] * tk.sd[0] + tk.mu[0]
    a = axes[4]; a.plot(t, f2 / 1000, color=C['amber'], lw=1.2, label='FARX'); a.plot(t, f1 / 1000, color=C['violet'], lw=1.2, label='network')
    a.legend(fontsize=6.2, frameon=False, loc='upper left'); a.set_xlabel('hour of day', fontsize=7)
    a = axes[5]; a.plot(t, yy / 1000, color=C['ink'], lw=1.5, label='actual'); a.plot(t, (0.5 * (f1 + f2)) / 1000, color=C['green'], lw=1.2, ls='--', label='combined')
    a.legend(fontsize=6.2, frameon=False, loc='upper left'); a.set_xlabel('hour of day', fontsize=7)
    for a in axes:
        a.tick_params(labelsize=6.2, length=2); a.set_facecolor('none'); [s.set_visible(False) for s in (a.spines['top'], a.spines['right'])]
    bad = check(fig) + inside(fig, axes, rects); fig.savefig(f'{OUT}/framework.png', dpi=200, facecolor='white'); plt.close(fig); return bad


def screening():
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.3), dpi=200, gridspec_kw=dict(width_ratios=[1.25, 1]))
    for nm, col, off in [('QLD', C['violet'], -0.2), ('ES', C['teal'], 0.2)]:
        sp = json.load(open(f'{RES}/sips_{nm}.json')); p = sp['per'][0]; pi, se = np.array(p['pi']), np.array(p['se'])
        j = np.arange(1, 15); sel = np.isin(j, sp['lags'])
        ax[0].bar(j + off, pi, width=0.38, color=[col if s else C['grey'] for s in sel], label={'QLD': 'Queensland', 'ES': 'Spain'}[nm])
        ax[0].errorbar(j + off, pi, yerr=1.96 * se, fmt='none', ecolor=C['sub'], lw=0.6, capsize=1.5)
    ax[0].axhline(0, color=C['ink'], lw=0.5); ax[0].set_xticks(range(1, 15)); ax[0].set_xlabel('lag (days)'); ax[0].set_ylabel(r'implied AR weight $\pi_j$ (95% band)')
    ax[0].set_title('SIPS: short lags (coloured = selected)', fontsize=9, loc='left'); ax[0].legend(frameon=False, fontsize=7)
    Ls = json.load(open(f'{RES}/sips_long.json')); ks = ['357', '364', '365', '371', '728']
    for i, (key, lab, col) in enumerate([('QLD_2024', 'Queensland, train to 2022', C['rose']), ('EJ_2023', 'Queensland, train to 2021', C['amber'])]):
        v = Ls[key]; xs = np.arange(len(ks)) + (i - 0.5) * 0.36
        ax[1].bar(xs, [v[k]['r'] for k in ks], width=0.34, color=[col if v[k]['selected'] else C['grey'] for k in ks], label=lab)
    ax[1].axhline(0, color=C['ink'], lw=0.5); ax[1].set_xticks(range(len(ks))); ax[1].set_xticklabels(['357', '364', '365', '371', 'Hijri map'])
    ax[1].set_ylabel('residual autocorrelation'); ax[1].set_title('SIPS-L: long and calendar lags (coloured = selected)', fontsize=9, loc='left'); ax[1].legend(frameon=False, fontsize=7)
    for a in ax: [s.set_visible(False) for s in (a.spines['top'], a.spines['right'])]
    fig.tight_layout(); bad = check(fig); fig.savefig(f'{OUT}/screening.png', dpi=200, facecolor='white'); plt.close(fig); return bad


if __name__ == '__main__':
    print('framework', framework()); print('screening', screening())

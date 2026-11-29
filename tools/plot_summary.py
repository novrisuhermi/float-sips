"""Combination figure for the README from results/summary.json."""
import os, json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); S = json.load(open(os.path.join(ROOT, 'results', 'summary.json')))
order = [k for k in S if len(S[k]['combos']) >= 4]
fig, axs = plt.subplots(1, len(order), figsize=(3.1 * len(order), 2.9), dpi=200)
for ax, lab in zip(np.atleast_1d(axs), order):
    r = S[lab]; X = sorted(r['combos'], key=lambda k: r['rows'][k]['score']); x = np.arange(len(X))
    ax.bar(x - 0.2, [r['rows'][k]['score'] for k in X], 0.4, color='#cbd5e1', label='network alone')
    ax.bar(x + 0.2, [r['combos'][k]['avg']['score'] for k in X], 0.4, color='#0f766e', label=f"+ {r['expert']} (1/2 each)")
    ax.axhline(r['rows'][r['expert']]['score'], color='#b45309', lw=1.0, ls='--', label=f"{r['expert']} alone")
    lo = min(min(r['rows'][k]['score'] for k in X), min(r['combos'][k]['avg']['score'] for k in X)); ax.set_ylim(lo * 0.9, None)
    ax.set_xticks(x); ax.set_xticklabels(X, rotation=60, ha='right', fontsize=6.5); ax.set_title(lab, fontsize=8.5); ax.tick_params(labelsize=6.5)
    ax.set_ylabel(r['metric'] + ' (%)', fontsize=7); [s.set_visible(False) for s in (ax.spines['top'], ax.spines['right'])]; ax.legend(fontsize=5.5, frameon=False, loc='upper left')
fig.tight_layout(); fig.savefig(os.path.join(ROOT, 'docs', 'assets', 'combination.png'), facecolor='white')

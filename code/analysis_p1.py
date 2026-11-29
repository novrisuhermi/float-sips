"""SIPS sensitivity to (q, pi-mass, K_max) and attention faithfulness (attention-only masking) for FLOATX."""
import sys, json, numpy as np, torch
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from sips import bh
from exp import Task
from exp2 import FLOATX
RES = __import__('os').environ.get('FLOAT_RES', 'results')

def select(pi, pv, q, mass, kmax):
    pi = np.abs(np.array(pi)); cand = np.where(bh(np.array(pv), q))[0]
    if len(cand) == 0: cand = np.array([int(np.argmax(pi))])
    o = cand[np.argsort(-pi[cand])]; cm = np.cumsum(pi[o]) / pi[o].sum()
    return (np.sort(o[:min(int(np.searchsorted(cm, mass) + 1), kmax)]) + 1).tolist()

out = {}
for nm in ['EJ', 'VIC']:
    p = json.load(open(f'{RES}/sips_{nm}.json'))['per'][0]; rows = []
    for q in (0.01, 0.05, 0.10):
        for mass in (0.90, 0.95, 0.99):
            for kmax in (6, 8, 10):
                rows.append(dict(q=q, mass=mass, kmax=kmax, lags=select(p['pi'], p['pval'], q, mass, kmax)))
    sets = {}
    for r in rows: sets.setdefault(tuple(r['lags']), []).append((r['q'], r['mass'], r['kmax']))
    print(f'\n{nm}: {len(rows)} settings -> {len(sets)} distinct lag sets')
    for k, v in sorted(sets.items(), key=lambda kv: -len(kv[1])): print(f'  {list(k)}: {len(v)} settings', '(default)' if (0.05, 0.95, 8) in v else '')
    out[nm] = {str(list(k)): len(v) for k, v in sets.items()}

# attention faithfulness on the East Java test year
t = Task('EJ'); sp = json.load(open(f'{RES}/sips_EJ.json')); lags = sp['lags']; w = np.array(sp['weights'])
prior = torch.tensor(np.log(w / w.sum()), dtype=torch.float32); L = torch.tensor(lags); K = len(lags)
mdl = FLOATX(t.m); mdl.load_state_dict(torch.load(f'{RES}/EJ_p1/model_FLOATX_s0.pt')); mdl.eval()
P = t.test; xl, cl, ct, y = t.float_batch(P, lags); b = len(P)
args = (xl, L[None].expand(b, -1), prior[None].expand(b, -1), cl, ct)
with torch.no_grad():
    y0, a, g = mdl(*args, return_attn=True)
    imp = (a * g.mean(0)[None, None, :]).sum(-1) if a.dim() == 3 else a      # (b, K) day-level lag importance
    base = ((y0 - y) ** 2).mean(1)
    dl = torch.zeros(b, K)
    for k in range(K):
        msk = torch.zeros(b, K, dtype=torch.bool); msk[:, k] = True
        dl[:, k] = ((mdl(*args, mask=msk) - y) ** 2).mean(1) - base
top = imp.argmax(1); low = imp.argmin(1); ar = torch.arange(b)
d_top, d_low = dl[ar, top], dl[ar, low]; d_mean = dl.mean(1)
rho = np.mean([np.corrcoef(imp[i].numpy(), dl[i].numpy())[0, 1] for i in range(b)])
fa = dict(base_mse=float(base.mean()), d_top=float(d_top.mean()), d_low=float(d_low.mean()), d_avg=float(d_mean.mean()),
          share_top_largest=float((dl.argmax(1) == top).float().mean()), share_top_gt_avg=float((d_top > d_mean).float().mean()), corr_imp_dloss=float(rho),
          top_lag_freq={int(lags[k]): float((top == k).float().mean()) for k in range(K)})
print('\nattention faithfulness (EJ test, FLOATX):', json.dumps(fa, indent=1))
out['faithfulness_EJ'] = fa; json.dump(out, open(f'{RES}/analysis_p1.json', 'w'), indent=1)

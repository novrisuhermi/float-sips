"""Post-review job queue (one CPU core): runs pending jobs in priority order within a time budget; skips finished ones."""
import os, sys, json, time, subprocess, numpy as np
RES = os.environ.get('FLOAT_RES', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')); C = os.path.dirname(os.path.abspath(__file__)); PY = sys.executable
SYS = ['ES', 'NSW', 'QLD', 'SA', 'TAS', 'VICL']; NETS = ['DLinear', 'CycleNet', 'iTransformer', 'SegRNN', 'TimeXer']
def bh(p, q):
    p = np.asarray(p); n = len(p); o = np.argsort(p); ok = p[o] <= q * np.arange(1, n + 1) / n; k = np.where(ok)[0]
    r = np.zeros(n, bool); r[o[:k.max() + 1]] = True if len(k) else False; return r
def sel(pi, pv, q, mass=0.95, kmax=8):
    pi = np.abs(np.array(pi)); cand = np.where(bh(pv, q))[0]
    if len(cand) == 0: cand = np.array([int(np.argmax(pi))])
    o = cand[np.argsort(-pi[cand])]; cm = np.cumsum(pi[o]) / pi[o].sum(); return (np.sort(o[:min(int(np.searchsorted(cm, mass) + 1), kmax)]) + 1).tolist()
def lagsets(nm):
    sp = json.load(open(f'{RES}/sips_{nm}.json')); p = sp['per'][0]; J = len(p['pi']); cJ = sum(1 / i for i in range(1, J + 1))
    bhset = (np.where(bh(p['pval'], 0.05))[0] + 1).tolist() or [int(np.argmax(np.abs(p['pi']))) + 1]
    return {'BH': bhset, 'BY': sel(p['pi'], p['pval'], 0.05 / cJ), 'PACF': sorted(sp['pacf_lags']), 'MULTI': sorted(sp['multi_lags'])}
def anchor(nm):
    f = f'{RES}/{nm}_p1/anchor.json'
    return json.load(open(f))['anchor'] if os.path.exists(f) else json.load(open(f'{RES}/{nm}_p1/info_SAFE_s0.json'))['anchor']
def jobs():
    J = []
    for nm in SYS:
        d = f'{RES}/{nm}_p1'; anc = anchor(nm)
        for k in ['lin', 'lgbm', 'mlp']: J.append((f'{d}/info_CORR-{k}_s0.json', f'--data {nm} --model CORR --corr {k} --anchor {anc} --tagx {k}', {}))
        J.append((f'{d}/info_FARX14G_s0.json', f'--data {nm} --model FARX14G', {}))
        for k, L in lagsets(nm).items(): J.append((f'{d}/info_FARX-{k}_s0.json', f'--data {nm} --model FARX --tagx {k}', {'FLOAT_LAGS': json.dumps(L)}))
    for nm in SYS:
        anc = anchor(nm)
        for s in [1, 2]: J.append((f'{RES}/{nm}_p1/info_SAFE_s{s}.json', f'--data {nm} --model SAFE --anchor {anc} --seed {s}', {}))
    for s in [1, 2]:
        for nm in SYS:
            for m in NETS: J.append((f'{RES}/{nm}_p1/info_{m}_s{s}.json', f'--data {nm} --model {m} --seed {s}', {}))
    for nm in ['ES', 'NSW', 'SA', 'TAS']:
        anc = anchor(nm)
        for ab in ['noattn', 'nomoe', 'nogate', 'nocf']: J.append((f'{RES}/{nm}_p1/info_SAFE-{ab}_s0.json', f'--data {nm} --model SAFE --anchor {anc} --abl {ab}', {}))
    return J
if __name__ == '__main__':
    budget = float(sys.argv[1]) if len(sys.argv) > 1 else 280; t0 = time.time(); J = jobs(); todo = [j for j in J if not os.path.exists(j[0])]; ran = 0
    est = {'CORR': 60, 'FARX': 8, 'SAFE': 215, 'TimeXer': 120, 'SegRNN': 55, 'iTransformer': 45, 'DLinear': 20, 'CycleNet': 18}
    for chk, args, env in todo:
        m = args.split('--model ')[1].split()[0]; e = est.get(m, est.get(m[:4], 60))
        if time.time() - t0 + e > budget: continue
        t = time.time(); rem = budget - (time.time() - t0)
        try:
            r = subprocess.run(f'exec {PY} {C}/exp2.py {args}', shell=True, capture_output=True, text=True, env={**os.environ, **env, 'FLOAT_RES': RES}, timeout=max(5, rem))
            msg = f'{time.time() - t:5.0f}s rc={r.returncode} {args[:60]}' + ('' if not r.returncode else ' ERR ' + r.stderr[-200:].replace(chr(10), ' '))
        except subprocess.TimeoutExpired:
            msg = f'{time.time() - t:5.0f}s TIMEOUT {args[:60]}'
        ran += 1; print(msg, flush=True); open('/tmp/jobs.log', 'a').write(msg + chr(10))
    left = [j for j in J if not os.path.exists(j[0])]; print(f'ran {ran}; remaining {len(left)} of {len(J)}; elapsed {time.time() - t0:.0f}s')

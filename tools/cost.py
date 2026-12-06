"""Computational cost of SAFE and the neural baselines.

For every system and model: number of parameters, forward FLOPs for one forecast day (PyTorch FLOP counter), CPU latency
for one forecast day, and the time of one training update with a batch of 64, all measured with the training code of the
paper (code/exp.py and code/exp2.py, profiling hook switched on by COST_OUT). The wall-clock time of the full runs, when
they exist, is read from the run records. Results: $FLOAT_RES/cost/cost_summary.csv and cost_summary.json.
Usage:  python tools/cost.py [SYSTEMS ...]      (COST_THREADS sets the number of CPU threads, default 1)
"""
import os, sys, json, glob, subprocess, statistics, csv
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); CODE = os.path.join(ROOT, 'code')
RES = os.environ.get('FLOAT_RES', os.path.join(ROOT, 'results')); OUT = os.path.join(RES, os.environ.get('COST_DIR', 'cost')); os.makedirs(OUT, exist_ok=True)
SYSTEMS = sys.argv[1:] or ['NSW', 'QLD', 'SA', 'TAS', 'VICL', 'ES']
ANCHOR = dict(ES='FARX', NSW='FARX', QLD='FARXG', SA='FARXG', TAS='FARXG', VICL='FARX')
MODELS = ['SAFE', 'TimeXer', 'SegRNN', 'iTransformer', 'DLinear', 'CycleNet']
rows = []
for s in SYSTEMS:
    for mo in MODELS:
        f = os.path.join(OUT, f'{s}_{mo}.json')
        if not os.path.exists(f):
            cmd = [sys.executable, os.path.join(CODE, 'exp2.py'), '--data', s, '--model', mo] + (['--anchor', ANCHOR[s]] if mo == 'SAFE' else [])
            r = subprocess.run(cmd, env=dict(os.environ, COST_OUT=f, FLOAT_RES=RES), capture_output=True, text=True, cwd=CODE)
            if not os.path.exists(f):
                print('failed', s, mo, r.stderr[-400:]); continue
        rec = json.load(open(f)); info = os.path.join(RES, f'{s}_p1', f'info_{mo}_s0.json')
        rec.update(system=s, model=mo, run_s=json.load(open(info)).get('time') if os.path.exists(info) else None); rows.append(rec)
        print(f"{s:5s} {mo:13s} params {rec['n_params']:>8,d}  MFLOPs/day {rec['flops_per_day'] / 1e6:7.3f}  latency {rec['latency_ms']:6.2f} ms  update {rec['step_ms']:7.1f} ms  run {rec['run_s'] or float('nan'):6.1f} s", flush=True)
summ = []
for mo in MODELS:
    rr = [r for r in rows if r['model'] == mo]
    if not rr: continue
    med = lambda k: statistics.median([r[k] for r in rr if r.get(k) is not None]) if any(r.get(k) is not None for r in rr) else None
    summ.append(dict(model=mo, n_params=med('n_params'), mflops_per_day=med('flops_per_day') / 1e6, latency_ms=med('latency_ms'), update_ms=med('step_ms'), run_s=med('run_s'), systems=len(rr)))
json.dump(dict(rows=rows, median=summ), open(os.path.join(OUT, 'cost_summary.json'), 'w'), indent=1)
with open(os.path.join(OUT, 'cost_summary.csv'), 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(summ[0])); w.writeheader(); w.writerows(summ)
print('\nmedian over systems'); [print(f"{d['model']:13s} params {d['n_params']:>9,.0f}  MFLOPs/day {d['mflops_per_day']:7.3f}  latency {d['latency_ms']:6.2f} ms  update {d['update_ms']:7.1f} ms  run {d['run_s'] if d['run_s'] is None else round(d['run_s'], 1)} s") for d in summ]

"""Foreground, time-boxed job runner: runs pending jobs (in priority order) that fit in the remaining budget."""
import subprocess, time, os, sys, re
Q = '/home/claude/res/q'; budget = float(sys.argv[1]); t0 = time.time()
EST = dict(run_sips=110, FLOAT=95, FAR=12, Persistence=8, SeasonalNaive=8, DLinear=40, SparseTSF=20, CycleNet=20,
           iTransformer=35, SegRNN=50, TimeXer=100, TiDE=120, TimeMixer=210, PatchTST=170, screen=170, forecast=170)
def est(j):
    for k, v in EST.items():
        if k in j:
            v = v * (0.6 if 'ECLp' in j else 1.0)
            if 'S3' in j and 'screen' in j: v = 200
            if 'forecast' in j: v = 160
            if 'screen' in j and 'S3' not in j: v = 140
            return v
    return 120
while True:
    jobs = [l.strip() for l in open(f'{Q}/jobs.txt') if l.strip() and not l.startswith('#')]
    done = set(l.strip() for l in open(f'{Q}/done.txt')) if os.path.exists(f'{Q}/done.txt') else set()
    left = budget - (time.time() - t0)
    pend = [j for j in jobs if j not in done]
    blocked = set()
    for j in pend:
        if 'run_sips' in j:
            for ds in j.split('run_sips.py')[1].split():
                blocked |= {k for k in pend if f'--data {ds} ' in k and ('FLOAT' in k or 'FAR --variant sips' in k)}
    todo = [j for j in pend if j not in blocked and est(j) <= left]
    if not todo: break
    j = todo[0]; ts = time.time()
    r = subprocess.run(j, shell=True, capture_output=True, text=True)
    last = [l for l in (r.stdout + r.stderr).splitlines() if 'arning' not in l and 'detach' not in l and 'hist.append' not in l]
    with open(f'{Q}/log.txt', 'a') as f:
        f.write(f'[{time.strftime("%H:%M:%S")}] ({time.time()-ts:.0f}s rc={r.returncode}) {j[-80:]}\n   ' + ' | '.join(last[-2:])[:300] + '\n')
    if r.returncode == 0:
        with open(f'{Q}/done.txt', 'a') as f: f.write(j + '\n')
    else:
        with open(f'{Q}/failed.txt', 'a') as f: f.write(j + '\n')
        with open(f'{Q}/done.txt', 'a') as f: f.write(j + '\n')

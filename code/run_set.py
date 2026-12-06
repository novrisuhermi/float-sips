"""One data set end to end: SIPS, SIPS-L, experts, anchor chosen on validation, SAFE, networks (skips finished steps)."""
import sys, os, json, subprocess, time
import os, sys as _s
PY = _s.executable; C = os.path.dirname(os.path.abspath(__file__)); RES = os.environ.get('FLOAT_RES', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results'))
sys.path.insert(0, C)


def sh(cmd):
    t = time.time(); r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    print(time.strftime('%H:%M:%S'), f'({time.time() - t:.0f}s rc={r.returncode})', cmd.replace(PY, 'py').replace(C + '/', '')[:90], flush=True)
    if r.returncode: print(r.stderr[-400:], flush=True)


def done(name, tag, d=None):
    return os.path.exists(f"{RES}/{d or name + '_p1'}/pred_{tag}_s0.npy")


def run(name, nets):
    if not os.path.exists(f'{RES}/sips_{name}.json'): sh(f'{PY} {C}/run_sips.py {name}')
    L = json.load(open(f'{RES}/sips_long.json'))
    if f'{name}_2024' not in L:
        import sips_long
        L[f'{name}_2024'] = sips_long.screen_long(name); json.dump(L, open(f'{RES}/sips_long.json', 'w'), indent=1)
    for m in ['FARX', 'FARX14', 'FARXG', 'SeasonalNaive']:
        if not done(name, m): sh(f'{PY} {C}/exp2.py --data {name} --model {m}')
    v = {m: json.load(open(f'{RES}/{name}_p1/info_{m}_s0.json'))['best_val'] for m in ['FARX', 'FARXG']}; anc = min(v, key=v.get)
    json.dump({'anchor': anc, 'val': v}, open(f'{RES}/{name}_p1/anchor.json', 'w'))
    if not done(name, 'SAFE'): sh(f'{PY} {C}/exp2.py --data {name} --model SAFE --anchor {anc}')
    for m in nets:
        if not done(name, m): sh(f'{PY} {C}/exp2.py --data {name} --model {m}')


if __name__ == '__main__':
    for nm in sys.argv[1:]:
        run(nm, ['DLinear', 'CycleNet', 'iTransformer', 'SegRNN', 'TimeXer'])
    if not done('ES', 'CycleNet'): sh(f'{PY} {C}/exp2.py --data ES --model CycleNet')
    if not done('EJ', 'CycleNet', 'EJ_y2023'): sh(f'{PY} {C}/exp2.py --data EJ --model CycleNet --test_year 2023')
    if not done('EJ', 'iTransformer', 'EJ_y2023'): sh(f'{PY} {C}/exp2.py --data EJ --model iTransformer --test_year 2023')

"""Registered final stage: equal-budget tuning and five seeds for every neural model of the paper.

For every system and model, 20 configurations are drawn; the first is always the setting of the main runs (code/exp.py for the
networks, the defaults of code/safe_model.py for SAFE). Each configuration is trained once with seed 0 and the one with the lowest
validation error is kept; five seeds of that configuration are then refitted on the training and validation years and forecast
the test year. Results go to $FLOAT_RES/final/<SYSTEM>_p1/ with the usual file names, the search logs to
$FLOAT_RES/final/tuning_<SYSTEM>_<MODEL>.json and one line per run to $FLOAT_RES/final/runs.log. Finished runs are skipped, so an
interrupted job resumes where it stopped.

Usage:       python final_stage/run_final.py NSW QLD SA TAS VICL ES [--models M ...] [--seeds 0 1 2 3 4]
Smoke test:  FINAL_NCFG=2 FINAL_STEPS=30 FLOAT_RES=/tmp/smoke python final_stage/run_final.py QLD --models DLinear --seeds 0
             (use a separate FLOAT_RES: a smoke test must not leave logs in the real results folder)
"""
import os, sys, json, glob, shutil, random, subprocess, argparse, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); CODE = os.path.join(ROOT, 'code')
RES = os.environ.get('FLOAT_RES', os.path.join(ROOT, 'results'))
N_CFG = int(os.environ.get('FINAL_NCFG', 20)); STEPS = os.environ.get('FINAL_STEPS')   # both only for smoke tests
PAPER_MODELS = ['TimeXer', 'SegRNN', 'iTransformer', 'DLinear', 'CycleNet', 'SAFE']
SPACE = {
    'TimeXer': dict(d_model=[64, 128, 256], e_layers=[1, 2, 3], dropout=[0.0, 0.1, 0.2], lr=[1e-4, 5e-4, 1e-3]),
    'PatchTST': dict(d_model=[64, 128, 256], e_layers=[1, 2, 3], dropout=[0.0, 0.1, 0.2], lr=[1e-4, 5e-4, 1e-3]),
    'iTransformer': dict(d_model=[64, 128, 256], e_layers=[1, 2, 3], dropout=[0.0, 0.1, 0.2], lr=[1e-4, 5e-4, 1e-3]),
    'TimeMixer': dict(d_model=[16, 32, 64], e_layers=[1, 2], down_sampling_window=[2, 4], lr=[1e-4, 5e-4, 1e-3]),
    'SegRNN': dict(d_model=[256, 512], seg_len=[12, 24, 48], dropout=[0.0, 0.1, 0.2], lr=[1e-4, 5e-4, 1e-3]),
    'DLinear': dict(moving_avg=[13, 25, 49], lr=[1e-4, 5e-4, 1e-3, 5e-3]),
    'CycleNet': dict(model_type=['linear', 'mlp'], d_model=[256, 512], lr=[1e-4, 5e-4, 1e-3, 5e-3]),
    'SAFE': dict(c=[16, 32, 64], rank=[4, 8], heads=[2, 4], n_exp=[2, 4, 8], drop=[0.0, 0.1, 0.2], lr=[3e-4, 1e-3]),
}
ANCHOR = dict(ES='FARX', NSW='FARX', QLD='FARXG', SA='FARXG', TAS='FARXG', VICL='FARX')


def configs(model):
    rng = random.Random(0)   # same draws as the registered script
    return [{'lr': 1e-3}] + [{k: rng.choice(v) for k, v in SPACE[model].items()} for _ in range(N_CFG - 1)]


def run(system, model, cfg, seed, res):
    f = os.path.join(res, f'{system}_p1', f'info_{model}_s{seed}.json')
    if os.path.exists(f): return json.load(open(f))['best_val']          # finished runs are not repeated
    os.makedirs(res, exist_ok=True)
    for g in glob.glob(os.path.join(RES, 'sips_*.json')): shutil.copy(g, res)
    env = dict(os.environ, FLOAT_RES=res); cfg = dict(cfg); lr = cfg.pop('lr', 1e-3)
    env['FLOAT_SAFE_CFG' if model == 'SAFE' else 'FLOAT_CFG'] = json.dumps(cfg)
    cmd = [sys.executable, os.path.join(CODE, 'exp2.py'), '--data', system, '--model', model, '--seed', str(seed), '--lr', str(lr)]
    if model == 'SAFE': cmd += ['--anchor', ANCHOR[system]]
    if STEPS: cmd += ['--steps', STEPS]
    t = time.time(); r = subprocess.run(cmd, env=env, capture_output=True, text=True); ok = os.path.exists(f)
    os.makedirs(os.path.join(RES, 'final'), exist_ok=True)
    with open(os.path.join(RES, 'final', 'runs.log'), 'a') as lg:
        lg.write(json.dumps(dict(system=system, model=model, seed=seed, cfg=cfg, lr=lr, ok=ok, sec=round(time.time() - t, 1),
                                 dir=os.path.relpath(res, RES), err=None if ok else r.stderr[-1500:])) + '\n')
    if not ok: print(f'FAILED {system} {model} seed {seed} {cfg}: {r.stderr.strip().splitlines()[-1] if r.stderr.strip() else "no output"}', flush=True)
    return json.load(open(f))['best_val'] if ok else float('inf')


def main(systems, models, seeds):
    for system in systems:
        for model in models:
            cfgs = configs(model); log = os.path.join(RES, 'final', f'tuning_{system}_{model}.json')
            old = json.load(open(log)) if os.path.exists(log) else None
            if old and old.get('n_cfg') == len(cfgs): best = old['best']
            else:
                vals = [run(system, model, c, 0, os.path.join(RES, 'tuning', system, model, str(i))) for i, c in enumerate(cfgs)]
                if all(v == float('inf') for v in vals): print(f'{system} {model}: every configuration failed, see runs.log', flush=True); continue
                i_best = min(range(len(cfgs)), key=vals.__getitem__); best = cfgs[i_best]
                os.makedirs(os.path.dirname(log), exist_ok=True)
                json.dump(dict(n_cfg=len(cfgs), configs=cfgs, val=vals, best=best, best_index=i_best), open(log, 'w'), indent=1)
            i_best = old['best_index'] if old and 'best_index' in old else locals().get('i_best')
            src = os.path.join(RES, 'tuning', system, model, str(i_best), f'{system}_p1') if i_best is not None else None
            dst = os.path.join(RES, 'final', f'{system}_p1')
            if 0 in seeds and src and os.path.exists(os.path.join(src, f'info_{model}_s0.json')) and not os.path.exists(os.path.join(dst, f'info_{model}_s0.json')):
                os.makedirs(dst, exist_ok=True)                  # seed 0 of the best configuration is the selection run itself
                for g in glob.glob(os.path.join(src, f'*_{model}_s0.*')): shutil.copy(g, dst)
            for s in seeds: run(system, model, best, s, os.path.join(RES, 'final'))
            print(f'{system} {model}: done (best configuration {best})', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('systems', nargs='*', default=['NSW', 'QLD', 'SA', 'TAS', 'VICL', 'ES'])
    ap.add_argument('--models', nargs='+', default=PAPER_MODELS); ap.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2, 3, 4])
    a = ap.parse_args(); main(a.systems, a.models, a.seeds)

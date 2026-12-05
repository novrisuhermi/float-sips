"""Final stage of PROTOCOL section 6, to run on a multi-core or GPU machine.

For every system and model: draw 20 configurations (the official default is always one of them), train each with seed 0
and keep the one with the lowest validation error; then run five seeds of that configuration with refit and test
forecasts. Results go to $FLOAT_RES/final/<SYSTEM>_p1/ with the usual file names, so code/bench.py can read them.
Usage:  python final_stage/run_final.py NSW QLD SA TAS VICL ES EJ      (EJ needs the private workbook)
"""
import os, sys, json, glob, shutil, random, subprocess
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); CODE = os.path.join(ROOT, 'code')
RES = os.environ.get('FLOAT_RES', os.path.join(ROOT, 'results')); N_CFG, SEEDS = 20, [0, 1, 2, 3, 4]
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
ANCHOR = dict(EJ='FARXG', ES='FARX', NSW='FARX', QLD='FARXG', SA='FARXG', TAS='FARXG', VICL='FARX')


def run(system, model, cfg, seed, res):
    os.makedirs(res, exist_ok=True)
    for f in glob.glob(os.path.join(RES, 'sips_*.json')): shutil.copy(f, res)
    env = dict(os.environ, FLOAT_RES=res); cfg = dict(cfg); lr = cfg.pop('lr', 1e-3)
    env['FLOAT_SAFE_CFG' if model == 'SAFE' else 'FLOAT_CFG'] = json.dumps(cfg)
    cmd = [sys.executable, os.path.join(CODE, 'exp2.py'), '--data', system, '--model', model, '--seed', str(seed), '--lr', str(lr)]
    if model == 'SAFE': cmd += ['--anchor', ANCHOR[system]]
    subprocess.run(cmd, env=env, check=False)
    f = os.path.join(res, f'{system}_p1', f'info_{model}_s{seed}.json')
    return json.load(open(f))['best_val'] if os.path.exists(f) else float('inf')


def main(systems):
    for system in systems:
        for model, space in SPACE.items():
            rng = random.Random(0); cfgs = [{'lr': 1e-3}] + [{k: rng.choice(v) for k, v in space.items()} for _ in range(N_CFG - 1)]
            log = os.path.join(RES, 'final', f'tuning_{system}_{model}.json')
            if os.path.exists(log): best = json.load(open(log))['best']
            else:
                vals = [run(system, model, c, 0, os.path.join(RES, 'tuning', system, model, str(i))) for i, c in enumerate(cfgs)]
                best = cfgs[min(range(len(cfgs)), key=vals.__getitem__)]
                os.makedirs(os.path.dirname(log), exist_ok=True); json.dump(dict(configs=cfgs, val=vals, best=best), open(log, 'w'), indent=1)
            for s in SEEDS: run(system, model, best, s, os.path.join(RES, 'final'))


if __name__ == '__main__':
    main(sys.argv[1:] or ['NSW', 'QLD', 'SA', 'TAS', 'VICL', 'ES'])

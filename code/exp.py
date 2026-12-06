"""Unified day-ahead experiment protocol.

Every model forecasts the m-point curve of day d from information available at the end of day d-1.
Deep models: Adam, batch 64, MSE on per-series standardised data, gradient clipping, early stopping on a
fixed validation subset (checked every `eval_every` steps), at most `steps` updates; the checkpoint with
the lowest validation loss is evaluated on every (series, day) pair of the test period.
"""
import sys, os, json, time, math, argparse, importlib
from types import SimpleNamespace
import numpy as np, torch, torch.nn as nn

_HERE = os.path.dirname(os.path.abspath(__file__)); _ROOT = os.path.dirname(_HERE)
TSLIB = os.environ.get('FLOAT_TSLIB', os.path.join(_ROOT, 'tslib')); CYCLENET = os.environ.get('FLOAT_CYCLENET', os.path.join(_ROOT, 'cyclenet'))
sys.path.insert(0, _HERE); sys.path.insert(0, TSLIB); sys.path.insert(0, CYCLENET)
import data
from float_model import FLOAT, n_params

torch.set_num_threads(1)
RES = os.environ.get('FLOAT_RES', os.path.join(_ROOT, 'results'))


class Task:
    def __init__(self, name, J=14, max_train_pairs=None):
        d = data.load(name)
        self.dates = d['dates']
        Z, self.mu, self.sd = data.standardize(d)
        self.name, self.m, self.J = name, d['m'], J
        self.Z = torch.tensor(Z)
        n, N, m = Z.shape
        tr, va, te = d['split']
        self.split = (tr, va, te)
        c = d['cal']
        self.cal = dict(dow=torch.tensor(c['dow']), hol=torch.tensor(c['hol']), spec=torch.tensor(c['spec']),
                        ram=torch.tensor(c['ram']), doy=torch.tensor(c['doy'], dtype=torch.float32))
        off = c['spec'] - 8; ins = c['spec'] > 0
        dm = np.c_[c['dow'] / 6 - .5, c['doy'] - .5, c['hol'] - .5, np.where(ins, (8 - np.abs(off)) / 8, 0),
                   np.where(ins, off / 8, 0), c['ram'] - .5].astype(np.float32)
        self.daymark = torch.tensor(dm)                                     # (N,3)
        self.tod = torch.tensor(((np.arange(m) + .5) / m - .5).astype(np.float32))

        def pairs(d0, d1):
            ii, dd = np.meshgrid(np.arange(n), np.arange(d0, d1), indexing='ij')
            return np.c_[ii.ravel(), dd.ravel()]
        trp = pairs(J, tr)
        active = (np.abs(Z[trp[:, 0], trp[:, 1]]).sum(1) > 0) & (d['Y'][trp[:, 0], trp[:, 1]].std(1) > 0)
        self.train = trp[active]
        self.val = pairs(tr, tr + va); self.test = pairs(tr + va, N)
        rng = np.random.default_rng(123)
        self.val_sub = self.val[rng.choice(len(self.val), min(4096, len(self.val)), replace=False)]

    # ---- FLOAT inputs
    def curves(self, i, days, D0=None, Pred=None):
        """Curves of days `days` (b,K); with a recursive forecast state, days >= D0 come from Pred (b,H,m)."""
        X = self.Z[i[:, None], days]
        if Pred is not None:
            fut = days >= D0[:, None]
            if bool(fut.any()):
                o, k = torch.nonzero(fut, as_tuple=True)
                X[o, k] = Pred[o, (days - D0[:, None])[o, k]]
        return X

    def float_batch(self, P, lags, D0=None, Pred=None):
        i = torch.as_tensor(P[:, 0]); dd = torch.as_tensor(P[:, 1]); L = torch.as_tensor(lags)
        di = dd[:, None] - L[None]
        xl = self.curves(i, di, D0, Pred)
        cal_l = {k: v[di] for k, v in self.cal.items()}
        cal_t = {k: v[dd] for k, v in self.cal.items()}
        return xl, cal_l, cal_t, self.Z[i, dd]

    # ---- window inputs for sequence baselines
    def win_batch(self, P, D0=None, Pred=None):
        J, m = self.J, self.m
        i = torch.as_tensor(P[:, 0]); dd = torch.as_tensor(P[:, 1])
        days = dd[:, None] - J + torch.arange(J)[None]                    # (b,J)
        x = self.curves(i, days, D0, Pred).reshape(len(P), J * m, 1)
        dmk = self.daymark[days]; D = dmk.shape[-1]                         # (b,J,D)
        me = torch.cat([self.tod.repeat(J)[None, :, None].expand(len(P), J * m, 1),
                        dmk[:, :, None, :].expand(len(P), J, m, D).reshape(len(P), J * m, D)], -1)
        fut = torch.cat([self.tod[None, :, None].expand(len(P), m, 1), self.daymark[dd][:, None, :].expand(len(P), m, D)], -1)
        md = torch.cat([me[:, -m:], fut], 1)
        xd = torch.cat([x[:, -m:], torch.zeros(len(P), m, 1)], 1)
        cyc = (self.cal['dow'][dd - J] * m)
        return x, me, xd, md, cyc, self.Z[i, dd]


# ------------------------------------------------------------------ baselines
BASE = dict(task_name='long_term_forecast', features='S', enc_in=1, dec_in=1, c_out=1, embed='timeF', freq='c',
            activation='gelu', dropout=0.1, factor=3, n_heads=4, e_layers=2, d_layers=1, d_model=64, d_ff=128,
            moving_avg=25, top_k=3, num_kernels=4, use_norm=1, channel_independence=1, decomp_method='moving_avg',
            down_sampling_layers=2, down_sampling_window=2, down_sampling_method='avg', num_class=1,
            output_attention=False, distil=True, expand=2, d_conv=4)

CFG = {
    'DLinear': dict(),
    'PatchTST': dict(d_model=64, d_ff=128, e_layers=2, n_heads=4),
    'iTransformer': dict(d_model=64, d_ff=128, e_layers=2, n_heads=4),
    'TimeXer': dict(d_model=64, d_ff=128, e_layers=2, n_heads=4),
    'TimeMixer': dict(d_model=16, d_ff=32, e_layers=1, down_sampling_window=4, down_sampling_layers=2),
    'TiDE': dict(d_model=128, d_ff=128, e_layers=2, d_layers=2),
    'SegRNN': dict(d_model=128),
    'TimesNet': dict(d_model=32, d_ff=64, e_layers=2, top_k=3, num_kernels=4),
}


class Seq(nn.Module):
    def __init__(self, name, task):
        super().__init__()
        self.name, m, J = name, task.m, task.J
        args = SimpleNamespace(**{**BASE, **CFG.get(name, {}), **__import__('json').loads(__import__('os').environ.get('FLOAT_CFG', '{}')), 'seq_len': J * m, 'label_len': m, 'pred_len': m,
                                  'patch_len': m // 2 if name == 'TimeXer' else 16, 'seg_len': m // 2,
                                  'cycle': 7 * m, 'model_type': 'mlp', 'use_revin': True, 'period_len': m})
        if name in ('CycleNet', 'SparseTSF'):
            import importlib.util as iu
            spec = iu.spec_from_file_location(name, os.path.join(CYCLENET, 'models', f'{name}.py'))
            mod = iu.module_from_spec(spec); spec.loader.exec_module(mod)
            if name == 'CycleNet':
                args.d_model = 256
            self.net = mod.Model(args)
        elif name == 'PatchTST':
            self.net = importlib.import_module('models.PatchTST').Model(args, patch_len=16 if m == 24 else 32, stride=8 if m == 24 else 16)
        else:
            self.net = importlib.import_module('models.' + name).Model(args)
        self.m = m

    def forward(self, x, me, xd, md, cyc):
        if self.name == 'CycleNet':
            out = self.net(x, cyc)
        elif self.name == 'SparseTSF':
            out = self.net(x)
        else:
            out = self.net(x, me, xd, md)
        return out[:, -self.m:, 0]


# ------------------------------------------------------------------ generic trainer
def cost_profile(model, fwd, pairs, step_fn):
    """Measure parameters, forward FLOPs and CPU latency for one forecast day, and the time of one training update,
    then stop the run. Active only when the environment variable COST_OUT names the output file."""
    import json, os, platform, time
    from torch.utils.flop_counter import FlopCounterMode
    torch.set_num_threads(int(os.environ.get('COST_THREADS', '1'))); model.eval(); P1 = pairs[:1]
    with torch.no_grad():
        fc = FlopCounterMode(display=False)
        with fc:
            fwd(P1)
        flops = int(fc.get_total_flops())
        for _ in range(3): fwd(P1)
        t0 = time.perf_counter(); n_ = 30
        for _ in range(n_): fwd(P1)
        lat = (time.perf_counter() - t0) / n_
    ts = []
    for i in range(18):
        t0 = time.perf_counter(); step_fn(); ts.append(time.perf_counter() - t0)
    rec = dict(flops_per_day=flops, latency_ms=lat * 1e3, step_ms=float(np.median(ts[3:])) * 1e3, n_params=int(sum(p.numel() for p in model.parameters())),
               threads=torch.get_num_threads(), cpu=platform.processor() or platform.machine(), torch=torch.__version__)
    json.dump(rec, open(os.environ['COST_OUT'], 'w'), indent=1); print('COST', rec, flush=True); raise SystemExit(0)


def fit(model, fwd, task, train, steps, lr, bs=64, eval_every=150, patience=6, seed=0, log=None):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    if __import__('os').environ.get('COST_OUT'):
        def _step():
            model.train(); P = train[rng.integers(0, len(train), bs)]; pred, y = fwd(P); loss = ((pred - y) ** 2).mean()
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        cost_profile(model, fwd, train, _step)
    best, best_state, bad, hist = np.inf, None, 0, []
    t0 = time.time(); step = 0
    v0 = evaluate(model, fwd, task.val_sub)[1]          # step-0 checkpoint (FAR warm start for FLOAT)
    best, best_state = v0, {k: v.detach().clone() for k, v in model.state_dict().items()}; hist.append((0, np.nan, v0))
    for step in range(1, steps + 1):
        model.train()
        P = train[rng.integers(0, len(train), bs)]
        pred, y = fwd(P)
        loss = ((pred - y) ** 2).mean()
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if step % eval_every == 0:
            vl = evaluate(model, fwd, task.val_sub)[1]
            hist.append((step, float(loss.detach()), vl))
            if vl < best - 1e-5:
                best, bad = vl, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
            if log: print(f'  step {step} train {float(loss):.4f} val {vl:.4f}', flush=True)
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return dict(train_time=time.time() - t0, steps=step, best_val=best, hist=hist)


@torch.no_grad()
def evaluate(model, fwd, P, bs=1024, return_pred=False):
    model.eval(); preds, se = [], 0.0
    for k in range(0, len(P), bs):
        p, y = fwd(P[k:k + bs]); se += float(((p - y) ** 2).sum()); preds.append(p)
    out = torch.cat(preds).numpy() if return_pred else None
    return out, se / (len(P) * preds[0].shape[1])


# ------------------------------------------------------------------ classical references
def classical(task, kind, lags=None, lam_grid=(1e-2, 1e-1, 1, 10, 100)):
    Z = task.Z.numpy(); m = task.m
    get = lambda P, l: Z[P[:, 0], P[:, 1] - l]
    if kind == 'Persistence':
        return get(task.test, 1), {}, None
    if kind == 'SeasonalNaive':
        return get(task.test, 7), {}, None
    from float_model import bspline_basis
    B = bspline_basis(m, 12)
    feats = lambda P: np.concatenate([get(P, l) @ B / m for l in lags] + [np.ones((len(P), 1))], 1)
    rng = np.random.default_rng(0)
    tr = task.train if len(task.train) < 200000 else task.train[rng.choice(len(task.train), 200000, replace=False)]
    Xtr, Ytr = feats(tr), Z[tr[:, 0], tr[:, 1]]
    Xva, Yva = feats(task.val_sub), Z[task.val_sub[:, 0], task.val_sub[:, 1]]
    G = Xtr.T @ Xtr; R = Xtr.T @ Ytr
    best = None
    for lam in lam_grid:
        W = np.linalg.solve(G + lam * len(tr) * 1e-3 * np.eye(G.shape[0]), R)
        v = ((Xva @ W - Yva) ** 2).mean()
        if best is None or v < best[0]:
            best = (v, lam, W)
    return feats(task.test) @ best[2], dict(lam=best[1], val=float(best[0])), (best[2], B)


@torch.no_grad()
def rollout(task, model, kind, H=7, lags=None, prior=None, far=None):
    """Recursive multi-day forecasts from every test origin: forecasts of days D0..D0+k-1 replace the
    unobserved curves when day D0+k is forecast; the calendar is known."""
    tr, va, te = task.split; n, N, m = task.Z.shape
    ii, oo = np.meshgrid(np.arange(n), np.arange(tr + va, N - H + 1), indexing='ij')
    S = torch.as_tensor(ii.ravel()); D0 = torch.as_tensor(oo.ravel())
    Pred = torch.zeros(len(S), H, m)
    if model is not None: model.eval()
    for k in range(H):
        P = np.c_[S.numpy(), (D0 + k).numpy()]; outs = []
        for a in range(0, len(P), 1024):
            sl = slice(a, a + 1024); Pb, d0b, prb = P[sl], D0[sl], Pred[sl]
            if kind == 'FLOAT':
                xl, cl, ct, _ = task.float_batch(Pb, lags, d0b, prb); L = torch.as_tensor(lags)
                outs.append(model(xl, L[None].expand(len(Pb), -1), prior[None].expand(len(Pb), -1), cl, ct))
            elif kind == 'FAR':
                W, B = far; xl, _, _, _ = task.float_batch(Pb, lags, d0b, prb)
                F = torch.cat([(torch.einsum('bkm,mn->bkn', xl, torch.as_tensor(B, dtype=torch.float32)) / m).reshape(len(Pb), -1), torch.ones(len(Pb), 1)], 1)
                outs.append(F @ torch.as_tensor(W, dtype=torch.float32))
            elif kind == 'Persistence':
                outs.append(task.Z[S[sl], d0b - 1])
            elif kind == 'SeasonalNaive':
                xl, _, _, _ = task.float_batch(Pb, [7], d0b, prb); outs.append(xl[:, 0])
            else:
                x, me, xd, md, cyc, _ = task.win_batch(Pb, d0b, prb); outs.append(model(x, me, xd, md, cyc))
        Pred[:, k] = torch.cat(outs)
    return Pred.numpy()


# ------------------------------------------------------------------ main
def run(args):
    task = Task(args.data)
    out_dir = os.path.join(RES, args.data); os.makedirs(out_dir, exist_ok=True)
    tag = f'{args.model}_{args.variant}_s{args.seed}'
    info = dict(data=args.data, model=args.model, variant=args.variant, seed=args.seed)
    if args.model in ('Persistence', 'SeasonalNaive', 'FAR'):
        lags = json.loads(args.lags) if args.lags else (json.load(open(os.path.join(RES, f'sips_{args.data}.json')))['lags']
                                                       if args.variant == 'sips' else list(range(1, 15)))
        t0 = time.time(); pred, extra, far = classical(task, args.model, lags); info.update(extra); model = None
        info.update(train_time=time.time() - t0, n_params=(len(lags) * 12 + 1) * task.m if args.model == 'FAR' else 0, lags=lags)
    else:
        torch.manual_seed(args.seed)
        if args.model == 'FLOAT':
            sp = json.load(open(os.path.join(RES, f'sips_{args.data}.json')))
            v = args.variant
            sp.setdefault('mass', sp.get('freq'))
            if v.startswith('full'):
                lags = list(range(1, 15)); w = np.ones(14)
            elif v.startswith('pacf'):
                lags = sp['pacf_lags']; w = np.maximum(np.array(sp['mass'])[np.array(lags) - 1], 1e-3)
            elif v.startswith('multi'):
                lags = sp['multi_lags']; w = np.maximum(np.array(sp['mass'])[np.array(lags) - 1], 1e-3)
            elif v.startswith('lags='):
                lags = json.loads(v.split('=')[1].split('|')[0]); w = np.ones(len(lags))
            else:
                lags = sp['lags']; w = np.array(sp['weights'])
            prior = torch.tensor(np.log(w / w.sum()), dtype=torch.float32)
            kw = dict(use_cal='nocal' not in v, use_attn='noattn' not in v, use_fko='nofko' not in v,
                      use_lin='nolin' not in v, use_prior='noprior' not in v and not v.startswith('lags='))
            model = FLOAT(task.m, c=args.width, heads=args.heads, **kw)
            L = torch.tensor(lags)

            def fwd(P, return_attn=False):
                xl, cl, ct, y = task.float_batch(P, L)
                lg = L[None].expand(len(P), -1); pr = prior[None].expand(len(P), -1)
                if return_attn:
                    return model(xl, lg, pr, cl, ct, return_attn=True), y
                return model(xl, lg, pr, cl, ct), y
            info.update(lags=lags, **kw)
            if kw['use_lin'] and 'nowarm' not in v:
                rng = np.random.default_rng(args.seed)
                Ptr = task.train[rng.choice(len(task.train), min(20000, len(task.train)), replace=False)]
                xl, _, _, y = task.float_batch(Ptr, L); xv, _, _, yv = task.float_batch(task.val_sub, L)
                info['far_lam'], info['far_val'] = model.far_init(xl, y, lags, xv, yv)
        else:
            model = Seq(args.model, task)

            def fwd(P):
                x, me, xd, md, cyc, y = task.win_batch(P)
                return model(x, me, xd, md, cyc), y
        info['n_params'] = n_params(model)
        res = fit(model, fwd, task, task.train, args.steps, args.lr, eval_every=args.eval_every,
                  patience=args.patience, seed=args.seed, log=args.verbose)
        info.update(res)
        t0 = time.time(); pred, _ = evaluate(model, fwd, task.test, return_pred=True)
        info['infer_time'] = time.time() - t0
        if args.model == 'FLOAT' and 'noattn' not in args.variant:
            with torch.no_grad():
                model.eval(); A = []
                for k in range(0, len(task.test), 1024):
                    (yp, a, G), _ = fwd(task.test[k:k + 1024], return_attn=True); A.append(a.numpy())
                A = np.concatenate(A); G = G.numpy()
                np.savez_compressed(os.path.join(out_dir, f'attn_{tag}.npz'), A=A.astype(np.float16) if len(A) > 50000 else A, G=G,
                                    beta=model.beta.detach().numpy())
            if args.save_model:
                torch.save(model.state_dict(), os.path.join(out_dir, f'model_{tag}.pt'))
    if args.multi:
        t0 = time.time()
        if args.model == 'FLOAT': MP = rollout(task, model, 'FLOAT', lags=lags, prior=prior)
        elif args.model in ('Persistence', 'SeasonalNaive'): MP = rollout(task, None, args.model)
        elif args.model == 'FAR': MP = rollout(task, None, 'FAR', lags=lags, far=far)
        else: MP = rollout(task, model, 'seq')
        np.save(os.path.join(out_dir, f'mpred_{tag}.npy'), MP.astype(np.float32)); info['multi_time'] = time.time() - t0
    y = task.Z.numpy()[task.test[:, 0], task.test[:, 1]]
    info['test_mse'] = float(((pred - y) ** 2).mean()); info['test_mae'] = float(np.abs(pred - y).mean())
    np.save(os.path.join(out_dir, f'pred_{tag}.npy'), pred.astype(np.float32))
    json.dump(info, open(os.path.join(out_dir, f'info_{tag}.json'), 'w'), default=float)
    print(f"{args.data} {tag}: mse {info['test_mse']:.4f} mae {info['test_mae']:.4f} "
          f"params {info.get('n_params')} time {info.get('train_time', 0):.0f}s steps {info.get('steps')}", flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='VIC'); ap.add_argument('--model', default='FLOAT')
    ap.add_argument('--variant', default='sips'); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--steps', type=int, default=2000); ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--eval_every', type=int, default=100); ap.add_argument('--patience', type=int, default=6)
    ap.add_argument('--width', type=int, default=32); ap.add_argument('--heads', type=int, default=4)
    ap.add_argument('--lags', default=''); ap.add_argument('--verbose', action='store_true')
    ap.add_argument('--save_model', action='store_true'); ap.add_argument('--multi', action='store_true')
    run(ap.parse_args())

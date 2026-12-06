"""Zero-shot day-ahead forecasts from time-series foundation models on the test years (UNTESTED in the authoring
environment: verify the package calls against the current documentation before use).

Context: the last CONTEXT_DAYS of readings before each test day; horizon: one day (m readings). Output:
$FLOAT_RES/tsfm/<SYSTEM>_<MODEL>.npy with shape (test days, m), in the original units.
"""
import os, sys, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, os.path.join(ROOT, 'code'))
import data
RES = os.environ.get('FLOAT_RES', os.path.join(ROOT, 'results')); CONTEXT_DAYS = 28


def contexts(system):
    d = data.load(system); Y = d['Y'][0]; tr, va, te = d['split']; m = Y.shape[1]
    days = range(tr + va, tr + va + te); flat = Y.reshape(-1)
    return [flat[(t - CONTEXT_DAYS) * m: t * m].astype('float32') for t in days], m


def chronos2(ctx, m):
    import torch
    from chronos import BaseChronosPipeline            # pip install chronos-forecasting
    pipe = BaseChronosPipeline.from_pretrained('amazon/chronos-2', device_map='cuda' if torch.cuda.is_available() else 'cpu')
    out = []
    for c in ctx:
        q, mean = pipe.predict_quantiles([torch.tensor(c)], prediction_length=m, quantile_levels=[0.5])
        out.append(np.asarray(mean[0]).reshape(-1)[:m])
    return np.stack(out)


def timesfm25(ctx, m):
    import timesfm                                     # pip install timesfm (version 2.5)
    model = timesfm.TimesFM_2p5_200M_torch.from_pretrained('google/timesfm-2.5-200m-pytorch')
    model.compile(timesfm.ForecastConfig(max_context=len(ctx[0]), max_horizon=m, normalize_inputs=True))
    point, _ = model.forecast(horizon=m, inputs=ctx)
    return np.asarray(point)[:, :m]


if __name__ == '__main__':
    os.makedirs(os.path.join(RES, 'tsfm'), exist_ok=True)
    for system in sys.argv[1:] or ['NSW', 'QLD', 'SA', 'TAS', 'VICL', 'ES']:
        ctx, m = contexts(system)
        for name, fn in [('Chronos2', chronos2), ('TimesFM25', timesfm25)]:
            try:
                np.save(os.path.join(RES, 'tsfm', f'{system}_{name}.npy'), fn(ctx, m)); print(system, name, 'done')
            except Exception as ex:
                print(system, name, 'failed:', ex)

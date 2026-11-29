"""Effect of the one-year-back lag token (+L) per network and test year: single-model accuracy, DM test, day types,
and the equal-weight combination with the annual-lag linear expert FARXG."""
import sys, numpy as np
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from stack2 import Ev
from post import dm_test
NETS = ['FLOATX', 'FLOAT', 'TimeXer', 'SegRNN', 'TimeMixer', 'PatchTST', 'DLinear', 'iTransformer', 'CycleNet', 'TiDE']
for Y in (2024, 2023):
    ev = Ev('EJ', Y); F = ev.load('FARXG_s0'); print(f'\n=== East Java, test {Y}: network -> network + one-year-back token (+L);  FARXG alone {ev.s(F)["mape"]:.2f}')
    print(f"{'network':12s} {'MAPE':>5s} -> {'+L':>5s}  RMSE        DM p   " + ' '.join(f'{k:>11s}' for k in ev.types) + "   | (1/2)(+L + FARXG)")
    for X in NETS:
        a, b = ev.load(f'{X}_s0'), ev.load(f'{X}+L_s0')
        if a is None or b is None: continue
        ra, rb = ev.s(a), ev.s(b); p = dm_test(ev.se_d(b), ev.se_d(a))[1]; c = ev.s(0.5 * (b + F)); pc = dm_test(ev.se_d(0.5 * (b + F)), ev.se_d(b))[1]
        print(f"{X:12s} {ra['mape']:5.2f} -> {rb['mape']:5.2f}  {ra['rmse']:5.1f}->{rb['rmse']:5.1f}  {p:.3f}   " +
              ' '.join(f"{ra[k]:5.2f}->{rb[k]:5.2f}" for k in ev.types) + f"   | {c['mape']:.2f} (p vs +L {pc:.3f}), fest {c['fest']:.2f}")

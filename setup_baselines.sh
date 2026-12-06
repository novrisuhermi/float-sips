#!/usr/bin/env bash
# Official baseline implementations used in the paper, pinned to the commits of the experiments.
set -e
git clone -q https://github.com/thuml/Time-Series-Library.git tslib
git -C tslib checkout -q 4e938a1767106324dd753b2a44832bf870a0252e
git clone -q https://github.com/ACAT-SCUT/CycleNet.git cyclenet
git -C cyclenet checkout -q d807e51fc2dcd143885ee639d97965a7ab0926f4
# seven calendar time marks ('c' frequency) used by the calendar head of every network
sed -i "s/freq_map = {'h': 4, 't': 5, 's': 6,/freq_map = {'c': 7, 'h': 4, 't': 5, 's': 6,/" tslib/layers/Embed.py tslib/models/TiDE.py tslib/models/TemporalFusionTransformer.py

#!/usr/bin/env bash
# Official baseline implementations used in the paper.
set -e
git clone --depth 1 https://github.com/thuml/Time-Series-Library.git tslib
git clone --depth 1 https://github.com/ACAT-SCUT/CycleNet.git cyclenet
# seven calendar time marks ('c' frequency): time of day, day of week, day of year, holiday, festival proximity, festival sign, Ramadan
sed -i "s/freq_map = {'h': 4, 't': 5, 's': 6,/freq_map = {'c': 7, 'h': 4, 't': 5, 's': 6,/" tslib/layers/Embed.py tslib/models/TiDE.py tslib/models/TemporalFusionTransformer.py

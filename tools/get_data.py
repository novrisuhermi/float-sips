"""Download the public data used in the paper into $FLOAT_DATA (default: data/).
AEMO state demand and holidays from the tsibbledata repository, Spanish load from the darts repository."""
import os, urllib.request, hashlib
DATA = os.environ.get('FLOAT_DATA', 'data')
TS = 'https://raw.githubusercontent.com/tidyverts/tsibbledata/master/data-raw/vic_elec/{}2015/{}'
URLS = {f'aemo/{s}_{f}': TS.format(s, f) for s in ['NSW', 'QLD', 'SA', 'TAS', 'VIC'] for f in ['demand.csv', 'holidays.txt']}
URLS['spain/energy_dataset.csv'] = 'https://raw.githubusercontent.com/unit8co/darts/master/datasets/energy_dataset.csv'
for rel, url in URLS.items():
    f = os.path.join(DATA, rel); os.makedirs(os.path.dirname(f), exist_ok=True)
    if not os.path.exists(f): urllib.request.urlretrieve(url, f)
    print(rel, hashlib.md5(open(f, 'rb').read()).hexdigest())

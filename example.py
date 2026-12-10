"""
Synthetic example: one made-up cohort, from parcel time series to Figures 1-3.

No real data is used. Each participant mixes seven random signals into the seven Yeo-7 network signals;
the mixing weights vary along a few random patterns, patients are shifted along some of them, and age
and sex move them too. Parcels are noisy copies of their network signal. Some runs are too short, some
parcels have no signal and one participant has a network without signal.

    python example.py --out example_output
"""
import argparse
import csv
from pathlib import Path

import numpy as np

import experiments
import features
import figures
import stage1
import stage2
import toolbox as tb
import verify

ap = argparse.ArgumentParser()
ap.add_argument('--out', default='example_output')
ap.add_argument('--draws', default='1000', help='Monte Carlo references and bootstrap samples')
a = ap.parse_args()
out = Path(a.out)

N_CONTROLS, N_PATIENTS, TR, SEED = 420, 140, 0.8, 11
SCALE = [0.8, 0.7, 0.5, 0.35, 0.25, 0.15, 0.1]
SHIFT = [0, 0, 0.1, 0.35, 0, 0.2, 0]
PARCELS = [6, 6, 5, 5, 3, 5, 8]
labels = [net for net, n in zip(tb.YEO7, PARCELS) for _ in range(n)]
A0 = np.linalg.cholesky(0.6 * np.eye(7) + 0.4 * np.ones((7, 7)))

rng = np.random.default_rng(SEED)
(out / 'timeseries').mkdir(parents=True, exist_ok=True)
patterns = [rng.standard_normal((7, 7)) for _ in SCALE]
rows = []
for i in range(N_CONTROLS + N_PATIENTS):
    patient = i >= N_CONTROLS
    age = rng.normal(70 if patient else 64, 6)
    sex = rng.choice(['F', 'M'])
    g = rng.standard_t(5, len(SCALE)) * SCALE + (np.array(SHIFT) if patient else 0)
    g[0] += 0.03 * (age - 66)
    g[2] += 0.15 * (sex == 'F')
    A = A0 + 0.3 * sum(gk * Bk for gk, Bk in zip(g, patterns)) + 0.03 * rng.standard_normal((7, 7))
    T = int((5.0 if i % 60 == 17 else 7.0) * 60 / TR)
    nets = rng.standard_normal((T, 7)) @ A.T
    x = np.column_stack([nets[:, tb.YEO7.index(n)] for n in labels]) + rng.standard_normal((T, len(labels)))
    x[:, rng.random(len(labels)) < 0.04] = np.nan
    if i == 5:
        x[:, [j for j, n in enumerate(labels) if n == 'Limbic']] = np.nan
    path = out / 'timeseries' / ('sub-%03d.npy' % i)
    np.save(path, x.astype(np.float32))
    rows.append(['sub-%03d' % i, str(path), TR, 'patients' if patient else 'controls', '%.1f' % age, sex])
with open(out / 'runs.csv', 'w', newline='') as fh:
    csv.writer(fh).writerows([['participant', 'path', 'tr', 'group', 'age', 'sex']] + rows)
with open(out / 'parcels.csv', 'w', newline='') as fh:
    csv.writer(fh).writerows([['network']] + [[n] for n in labels])

f, p = str(out / 'features' / 'features.csv'), str(out / 'features' / 'participants.csv')
ctl = ['--participants', p, '--group', 'controls']
print('== Stage 0')
features.main(['--list', str(out / 'runs.csv'), '--labels', str(out / 'parcels.csv'), '--out', str(out / 'features')])
print('\n== Stage 1')
stage1.main(['--features', f] + ctl + ['--out', str(out / 'stage1')])
print('\n== Stage 1 check (Monte Carlo)')
verify.main(['--features', f] + ctl + ['--draws', a.draws, '--out', str(out / 'verify')])
print('\n== Stage 2')
stage2.main(['--stage1', str(out / 'stage1'), '--bootstrap', a.draws, '--features', f] + ctl
            + ['--out', str(out / 'stage2')])
print('\n== Figures 1-2')
figures.main(['--folder', str(out), '--name', 'Synthetic cohort', '--out', str(out / 'figures')])
print('\n== Stage 3A and Figure 3')
experiments.main(['--features', f, '--participants', p, '--controls', 'controls', '--patients', 'patients',
                  '--stage1', str(out / 'stage1'), '--verify', str(out / 'verify'), '--stage2', str(out / 'stage2'),
                  '--bootstrap', a.draws, '--name', 'Synthetic cohort', '--out', str(out / 'stage3a'),
                  '--figures', str(out / 'figures')])

"""
Stage 0: parcel time series -> network connectivity features (Section 2).

    python features.py --list runs.csv --labels parcels.csv --out features

runs.csv    participant, path, tr, and any other columns (group, age, sex, ...), copied to participants.csv
path        time x parcels (.npy, .csv, .tsv or .txt), NaN where a parcel has no signal
parcels.csv one row per parcel column: a `network` column, or Schaefer names (`name` or `ROI Name`)

Writes features.csv (included participants, p features), participants.csv (every run and its status)
and parcels.csv (the parcels used).
"""
import argparse
from pathlib import Path

import numpy as np

import toolbox as tb


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--list', required=True, help='runs.csv')
    ap.add_argument('--labels', required=True, help='parcels.csv')
    ap.add_argument('--keep-column', help='column of parcels.csv marking the parcels to use')
    ap.add_argument('--limit', type=float, default=0.5, help='largest share of runs without signal in a used parcel')
    ap.add_argument('--networks', default='yeo7', help='yeo7, yeo17, or comma-separated names')
    ap.add_argument('--minutes', type=float, default=6.0)
    ap.add_argument('--min-minutes', type=float, default=5.5)
    ap.add_argument('--out', default='features')
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    networks = {'yeo7': tb.YEO7, 'yeo17': tb.YEO17}.get(a.networks.lower(), a.networks.split(','))
    labels, keep = tb.read_labels(a.labels, a.keep_column)
    runs = tb.read_csv(a.list)
    other = [h for h in runs[0] if h not in ('participant', 'path', 'tr')]
    xs = [tb.first_minutes(tb.read_timeseries(r['path'])[:, :len(labels)], float(r['tr']), a.minutes, a.min_minutes)
          for r in runs]
    if all(x is None for x in xs):
        raise SystemExit('no run lasts %g minutes' % a.min_minutes)
    if keep is None:
        keep = tb.common_parcels([x for x in xs if x is not None], a.limit)
    groups = tb.network_groups(labels, networks, keep)

    rows, status = [], []
    for r, x in zip(runs, xs):
        f = None if x is None else tb.features(x, groups)
        if x is None:
            s = 'excluded: run too short'
        elif not np.isfinite(f).all():
            s = 'excluded: network without signal'
        else:
            s = 'included'
            rows.append([r['participant']] + ['%.10g' % v for v in f])
        missing = '' if x is None else int((~tb.has_signal(x)).sum())
        used = 0 if x is None else len(x)
        status.append([r['participant']] + [r[h] for h in other] + [float(r['tr']), used, missing, s])
    tb.write_csv(out / 'features.csv', ['participant'] + tb.feature_names(networks), rows)
    tb.write_csv(out / 'participants.csv',
                 ['participant'] + other + ['tr', 'volumes_used', 'parcels_without_signal', 'status'], status)
    tb.write_csv(out / 'parcels.csv', ['column', 'network', 'used'],
                 [[j, n, bool(keep[j]) and n in networks] for j, n in enumerate(labels)])

    print('%d of %d participants included' % (len(rows), len(runs)))
    print('volumes used (TR, volumes):', sorted({(float(r['tr']), len(x)) for r, x in zip(runs, xs) if x is not None}))
    print('parcels per network:', dict(zip(networks, map(len, groups))))
    print('saved to', out)


if __name__ == '__main__':
    main()

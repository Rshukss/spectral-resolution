"""
Stage 2: spectral resolution (Eq. 3, Section 3.3, App. B-C).

    python stage2.py --stage1 stage1 --out stage2
    python stage2.py --stage1 stage1 --bootstrap 1000 --features features.csv
                     --participants participants.csv --group CN --out stage2

Writes stage2_counts.csv (hard and soft K_axis, K_boundary, K_block and the partition, for each method
and N) and, with --bootstrap, stage2_bootstrap.csv (2.5-97.5% range of the F count, reselection rates).
"""
import argparse
from pathlib import Path

import numpy as np

import toolbox as tb


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--stage1', default='stage1')
    ap.add_argument('--methods', default='F,A,DK')
    ap.add_argument('--t', type=float, default=0.25, help='tolerance')
    ap.add_argument('--bootstrap', type=int, default=0, help='input bootstrap samples (0: none)')
    ap.add_argument('--features', help='for --bootstrap')
    ap.add_argument('--participants', help='for --bootstrap')
    ap.add_argument('--group', help='for --bootstrap')
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--out', default='stage2')
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    q = tb.read_losses(a.stage1)
    rows = []
    for m in a.methods.split(','):
        for N in sorted(q):
            c = tb.counts(q[N][m], a.t)
            rows.append([m, N, c['K_axis'], c['K_boundary'], c['K_block'], '%.4f' % c['soft_axis'],
                         '%.4f' % c['soft_boundary'], '%.4f' % c['soft_block'], tb.partition_text(c['partition'])])
    header = ['method', 'N', 'K_axis', 'K_boundary', 'K_block', 'soft_axis', 'soft_boundary', 'soft_block', 'partition']
    tb.write_csv(out / 'stage2_counts.csv', header, rows)
    print('F:  N  K_axis  K_boundary  K_block  partition')
    for r in rows:
        if r[0] == 'F':
            print(*r[1:5], r[8])

    if a.bootstrap:
        _, X, _ = tb.read_features(a.features, a.participants, a.group)
        bs = tb.input_bootstrap(X, sorted(q), a.bootstrap, a.t, a.seed)
        rows = []
        for N, o in bs.items():
            lo, hi = np.percentile(o['K'], [2.5, 97.5], method='inverted_cdf')
            rows.append([N, '%g' % lo, '%g' % np.median(o['K']), '%g' % hi,
                         '%.3f' % o['reselected'], '%.3f' % o['all_pass']])
        tb.write_csv(out / 'stage2_bootstrap.csv', ['N', 'K_2.5', 'K_median', 'K_97.5', 'reselected', 'all_pass'], rows)
        print('bootstrap of F:  N  K_2.5  K_97.5  reselected')
        for r in rows:
            print(r[0], r[1], r[3], r[4])
    print('saved to', out)


if __name__ == '__main__':
    main()

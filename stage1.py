"""
Stage 1: reference spectrum and predicted recovery losses (Sections 3.1-3.2, Eq. 2, App. B).

    python stage1.py --features features.csv --participants participants.csv --group CN --out stage1

Writes stage1_reference.npz (lam, U, m, mu, M, D, F), stage1_losses.csv (A, F, DK for every N and block)
and stage1_spectrum.csv (eigenvalues and axis losses).
"""
import argparse
from pathlib import Path

import numpy as np

import toolbox as tb


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--features', required=True)
    ap.add_argument('--participants', help='CSV with a group column')
    ap.add_argument('--group', help='group of the controls, e.g. CN (default: every row)')
    ap.add_argument('--sizes', help='reference sizes N, comma-separated')
    ap.add_argument('--out', default='stage1')
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    _, X, names = tb.read_features(a.features, a.participants, a.group)
    M, p = X.shape
    sizes = tb.reference_sizes(M, a.sizes)
    ref = tb.reference(X)
    D, F = tb.coefficients(ref)
    q = {N: tb.losses(ref, N, (D, F)) for N in sizes}

    np.savez(out / 'stage1_reference.npz', **ref, D=D, F=F, names=np.array(names), sizes=np.array(sizes),
             group=a.group or 'controls')
    tb.write_csv(out / 'stage1_losses.csv', ['N', 'a', 'b', 'size', 'q_A', 'q_F', 'q_DK'],
                 [[N, i, j, j - i + 1] + ['%.6g' % q[N][m][i - 1, j - 1] for m in ('A', 'F', 'DK')]
                  for N in sizes for i, j in tb.blocks(p)])
    share = ref['lam'] / ref['lam'].sum()
    tb.write_csv(out / 'stage1_spectrum.csv', ['k', 'lam', 'variance_share'] + ['q_F_N%d' % N for N in sizes],
                 [[k + 1, '%.6g' % ref['lam'][k], '%.4f' % share[k]] + ['%.4g' % q[N]['F'][k, k] for N in sizes]
                  for k in range(p)])

    print('M = %d controls, p = %d features, %d blocks' % (M, p, len(tb.blocks(p))))
    if np.isinf(D).any():
        print('tied eigenvalues: some losses are infinite')
    print('N  axes with q_F <= 0.25')
    for N in sizes:
        print(N, tb.axis_count(q[N]['F']))
    print('saved to', out)


if __name__ == '__main__':
    main()

"""
Check of Stage 1: A, F and DK against the empirical recovery loss (MC) of Eq. 1 (Section 4.1).

    python verify.py --features features.csv --participants participants.csv --group CN --out verify

MC at N: mean of q_G over B references of N controls drawn with replacement.
Writes verify_losses.csv (MC, its standard error, A, F, DK for every N and block) and verify_summary.csv
(median ratios, false and missed admissions, and the counts from MC and F).
"""
import argparse
from pathlib import Path

import numpy as np

import toolbox as tb


def compare(mc, pred, t=0.25):
    """Median ratio to MC over 0.05 <= MC < 0.25, false and missed admissions, for each predicted loss."""
    p = len(mc)
    a, b = np.triu_indices(p)
    proper = ~((a == 0) & (b == p - 1))
    m = mc[a, b][proper]
    band = (m >= 0.05) & (m < 0.25)
    out = dict(mc_admitted=int(np.sum(m <= t)), band=int(band.sum()))
    for name, Q in pred.items():
        v = Q[a, b][proper]
        with np.errstate(invalid='ignore'):
            adm = np.isfinite(v) & (v <= t)
        out['false_' + name] = int(np.sum(adm & (m > t)))
        out['missed_' + name] = int(np.sum(~adm & (m <= t)))
        out['admitted_' + name] = int(adm.sum())
        if name != 'DK':
            out['ratio_' + name] = float(np.median(v[band] / m[band])) if band.any() else np.nan
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--features', required=True)
    ap.add_argument('--participants', help='CSV with a group column')
    ap.add_argument('--group', help='group of the controls, e.g. CN (default: every row)')
    ap.add_argument('--sizes', help='reference sizes N, comma-separated')
    ap.add_argument('--draws', type=int, default=1000, help='Monte Carlo references per N')
    ap.add_argument('--t', type=float, default=0.25, help='tolerance')
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--out', default='verify')
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    _, X, _ = tb.read_features(a.features, a.participants, a.group)
    p = X.shape[1]
    ref = tb.reference(X)
    coef = tb.coefficients(ref)
    rows, summary = [], []
    for N in tb.reference_sizes(len(X), a.sizes):
        mc, se = tb.empirical_loss(X, N, a.draws, a.seed)
        pred = tb.losses(ref, N, coef)
        for i, j in zip(*np.triu_indices(p)):
            rows.append([N, i + 1, j + 1, '%.6g' % mc[i, j], '%.3g' % se[i, j]]
                        + ['%.6g' % pred[m][i, j] for m in ('A', 'F', 'DK')])
        s = dict(N=N, **compare(mc, pred, a.t), max_se=float(np.nanmax(se)))
        for src, Q in (('MC', mc), ('F', pred['F'])):
            c = tb.counts(Q, a.t)
            s.update({'%s_%s' % (k, src): c[k] for k in ('K_axis', 'K_boundary', 'K_block', 'soft_block')})
        summary.append(s)
    tb.write_csv(out / 'verify_losses.csv', ['N', 'a', 'b', 'q_MC', 'se_MC', 'q_A', 'q_F', 'q_DK'], rows)
    tb.write_csv(out / 'verify_summary.csv', list(summary[0]), [list(s.values()) for s in summary])

    print('N  K_block(MC)  K_block(F)  median F/MC')
    for s in summary:
        print(s['N'], s['K_block_MC'], s['K_block_F'], '%.2f' % s['ratio_F'])
    print('largest MC standard error: %.4f' % max(s['max_se'] for s in summary))
    print('saved to', out)


if __name__ == '__main__':
    main()

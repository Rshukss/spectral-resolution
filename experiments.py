"""
Additional analysis: Stage 3A and Figure 3 (Section 3.4, Eq. 4).

In the paper, Stage 3 relates a resolved reference to a clinical contrast in three parts:
  3A  the contrast on one cohort's own reference spectrum
  3B  the same contrast compared between two cohorts
  3C  the variability of the reference against that of the contrast, using another cohort's contrast
This repository uses one cohort to show the main method, spectral recovery (Stages 1 and 2). 3B and 3C are
additional steps that depend on the cohorts at hand and can be implemented or modified to suit them, so they are
not included. 3A is included to show the disease signal on the axes that the reference recovers.

    python experiments.py --features features.csv --participants participants.csv --controls CN --patients AD
                          --stage1 stage1 --verify verify --stage2 stage2 --out stage3a --figures figures

Writes stage3a_contrast.npz (d, V_d), stage3a_axes.csv (alpha, e, f, noise level per axis), with --stage2
stage3a_partitions.csv and stage3a_attribution.csv (F_clinical(N)), and fig3_native in --figures.
"""
import argparse
from pathlib import Path

import numpy as np

import toolbox as tb


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--features', required=True)
    ap.add_argument('--participants', required=True, help='CSV with group and covariate columns')
    ap.add_argument('--controls', required=True, help='group of the controls, e.g. CN')
    ap.add_argument('--patients', required=True, help='group of the patients, e.g. AD')
    ap.add_argument('--column', default='group')
    ap.add_argument('--covariates', default='age,sex', help="comma-separated, or '' for none")
    ap.add_argument('--stage1', default='stage1')
    ap.add_argument('--verify', default='verify', help='for the MC loss in Figure 3 (optional)')
    ap.add_argument('--stage2', help='for the partitions and F_clinical(N)')
    ap.add_argument('--bootstrap', type=int, default=1000, help='bootstrap samples for V_d')
    ap.add_argument('--t', type=float, default=0.25, help='tolerance')
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--name', default='Cohort', help='title of Figure 3')
    ap.add_argument('--out', default='stage3a')
    ap.add_argument('--figures', default='figures', help="folder for Figure 3, or '' for none")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    info = {r['participant']: r for r in tb.read_csv(a.participants)}
    ids_c, Xc, _ = tb.read_features(a.features, a.participants, a.controls, a.column)
    ids_p, Xp, _ = tb.read_features(a.features, a.participants, a.patients, a.column)
    names = [n for n in a.covariates.split(',') if n]
    Zc = tb.covariate_matrix([info[i] for i in ids_c], names) if names else np.zeros((len(Xc), 0))
    Zp = tb.covariate_matrix([info[i] for i in ids_p], names) if names else np.zeros((len(Xp), 0))
    ref = dict(np.load(Path(a.stage1) / 'stage1_reference.npz'))
    lam, U, M = ref['lam'], ref['U'], int(ref['M'])
    if M != len(Xc) or not np.allclose(ref['mu'], Xc.mean(0)):
        raise SystemExit('the controls differ from those of Stage 1')
    p = len(lam)

    d = tb.adjusted_contrast(Xp, Xc, Zp, Zc)
    Vd = tb.contrast_covariance(Xp, Xc, Zp, Zc, a.bootstrap, a.seed)
    E = tb.energy(lam, U, d, Vd)
    qF = np.diag(tb.losses(ref, M)['F'])
    np.savez(out / 'stage3a_contrast.npz', d=d, Vd=Vd, n_patients=len(Xp), n_controls=len(Xc),
             patients=a.patients, controls=a.controls, covariates=np.array(names))
    header = ['k', 'lam', 'alpha', 'raw_share_pct', 'e', 'f_pct', 'nu', 'noise_pct', 'q_F_at_M']
    tb.write_csv(out / 'stage3a_axes.csv', header,
                 [[k + 1, '%.6g' % lam[k], '%.6g' % E['alpha'][k], '%.4f' % (100 * E['alpha'][k] ** 2 / (d @ d)),
                   '%.6g' % E['e'][k], '%.4f' % (100 * E['f'][k]), '%.6g' % E['nu'][k],
                   '%.4f' % (100 * E['nu'][k] / E['e'].sum()), '%.6g' % qF[k]] for k in range(p)])
    print('%s %d, %s %d, covariates: %s' % (a.patients, len(Xp), a.controls, len(Xc), ', '.join(names) or 'none'))
    print('sum e / sum nu = %.2f' % (E['e'].sum() / E['nu'].sum()))
    adm = qF <= a.t
    print('F admits %d axes at N = %d, with %.1f%% of the energy' % (adm.sum(), M, 100 * E['f'][adm].sum()))

    if a.stage2:
        q = tb.read_losses(a.stage1)
        rows, attr = [], []
        for r in tb.read_csv(Path(a.stage2) / 'stage2_counts.csv'):
            if r['method'] != 'F':
                continue
            N = int(r['N'])
            for blk in r['partition'].split():
                i, j = (int(v) for v in (blk.split('-') if '-' in blk else (blk, blk)))
                G = slice(i - 1, j)
                rows.append([N, blk, '%.4f' % (100 * E['f'][G].sum()), '%.4f' % (E['e'][G].sum() / E['nu'][G].sum())])
            adm = np.diag(q[N]['F']) <= a.t
            attr.append([N, int(adm.sum()), '%.2f' % (100 * adm.sum() / p), '%.2f' % (100 * E['f'][adm].sum())])
        tb.write_csv(out / 'stage3a_partitions.csv', ['N', 'block', 'f_pct', 'e_over_nu'], rows)
        tb.write_csv(out / 'stage3a_attribution.csv', ['N', 'K_axis', 'F_spectral_pct', 'F_clinical_pct'], attr)
        print('N  K_axis  F_spectral(%)  F_clinical(%)')
        for r in attr:
            print(*r)
    print('saved to', out)

    if a.figures:
        import figures
        qMC = None
        if (Path(a.verify) / 'verify_losses.csv').exists():
            loss = figures.verify_losses(a.verify)
            if (M, 1, 1) in loss:
                qMC = np.array([loss[M, k, k]['MC'] for k in range(1, p + 1)])
        Path(a.figures).mkdir(parents=True, exist_ok=True)
        title = '%s (%s %d, %s %d)' % (a.name, a.patients, len(Xp), a.controls, len(Xc))
        figures.fig3(title, a.controls, lam, qF, qMC, E, a.t, a.figures)


if __name__ == '__main__':
    main()

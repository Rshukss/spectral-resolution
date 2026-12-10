"""
Figures 1-3 of the paper for one cohort.

    python figures.py --folder <folder with stage1, verify, stage2> --name "Cohort" --out figures

Draws Figure 1 (recovery loss against N for the closest pair, the best-separated axis and the block of
the closest pair) and Figure 2 (K_block against N with the bootstrap range of the F count).
Figure 3 is drawn by experiments.py through fig3().
"""
import argparse
import logging
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FixedLocator, LogLocator, NullFormatter

import toolbox as tb

STYLE = {'font.family': 'serif', 'font.serif': ['cmr10'], 'mathtext.fontset': 'cm', 'mathtext.fallback': 'stix',
         'axes.formatter.use_mathtext': True, 'axes.unicode_minus': False, 'font.size': 8, 'axes.labelsize': 8,
         'axes.titlesize': 8, 'axes.titlepad': 4, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7,
         'legend.frameon': False, 'legend.handlelength': 1.8, 'legend.columnspacing': 1.2,
         'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6, 'axes.edgecolor': '#333333',
         'axes.grid': True, 'axes.grid.axis': 'y', 'axes.axisbelow': True, 'grid.color': '#E6E6E6',
         'grid.linewidth': 0.5, 'lines.linewidth': 1.2, 'lines.markersize': 3.5, 'lines.markeredgewidth': 0.8,
         'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
         'xtick.color': '#333333', 'ytick.color': '#333333', 'savefig.dpi': 300, 'savefig.bbox': 'tight',
         'savefig.pad_inches': 0.02, 'pdf.fonttype': 42}
METHOD = {'MC': dict(color='#000000', marker='o', mfc='white', ls='-', label='Empirical MC'),
          'F': dict(color='#CC79A7', marker='s', ls='-', label='Fourth moment (F)'),
          'A': dict(color='#E69F00', marker='^', ls='-', label='Gaussian (A)'),
          'DK': dict(color='#999999', marker=None, ls='--', label=r'Davis$\endash$Kahan bound')}
GREEN, PURPLE, GREY, TAU = '#009E73', '#CC79A7', '#D9D9D9', 0.25


def use_style():
    plt.rcParams.update(STYLE)
    logging.getLogger('fontTools').setLevel(logging.ERROR)


def tau_line(ax):
    ax.axhline(TAU, color='black', lw=0.7, ls=':', zorder=1)
    ax.annotate(r'$\tau$', (1.0, TAU), xycoords=('axes fraction', 'data'), xytext=(2, 0),
                textcoords='offset points', va='center', fontsize=7)


def save(fig, out, name):
    for ext in ('pdf', 'png'):
        fig.savefig(Path(out) / ('%s.%s' % (name, ext)))
    plt.close(fig)
    print('wrote', Path(out) / name)


def verify_losses(folder):
    """{(N, a, b): {MC, A, F, DK}} from verify_losses.csv."""
    return {(int(r['N']), int(r['a']), int(r['b'])): {m: float(r['q_' + m]) for m in ('MC', 'A', 'F', 'DK')}
            for r in tb.read_csv(Path(folder) / 'verify_losses.csv')}


def load(folder):
    f = Path(folder)
    ref = np.load(f / 'stage1' / 'stage1_reference.npz')
    loss = verify_losses(f / 'verify')
    counts = {(r['method'], int(r['N'])): int(r['K_block']) for r in tb.read_csv(f / 'stage2' / 'stage2_counts.csv')}
    for r in tb.read_csv(f / 'verify' / 'verify_summary.csv'):
        counts['MC', int(r['N'])] = int(r['K_block_MC'])
    boot = f / 'stage2' / 'stage2_bootstrap.csv'
    boot = {int(r['N']): (float(r['K_2.5']), float(r['K_97.5'])) for r in tb.read_csv(boot)} if boot.exists() else {}
    group = str(ref['group']) if 'group' in ref else 'controls'
    return dict(lam=ref['lam'], M=int(ref['M']), group=group, loss=loss, sizes=sorted({k[0] for k in loss}),
                counts=counts, boot=boot)


def fig1(c, out):
    lam, M = c['lam'], c['M']
    p = len(lam)
    ratio = lam[:-1] / lam[1:]
    k1 = int(np.argmin(ratio)) + 1
    k2 = int(np.argmax(np.minimum(np.r_[np.inf, ratio], np.r_[ratio, np.inf]))) + 1
    j2 = k2 + 1 if k2 == 1 or (k2 < p and ratio[k2 - 1] <= ratio[k2 - 2]) else k2 - 1
    hi, lo = min(k2, j2), max(k2, j2)
    outer = min(([ratio[k1 - 2]] if k1 > 1 else []) + ([ratio[k1]] if k1 + 1 < p else []))
    panels = [((k1, k1), r'PC%d, $\lambda_{%d}/\lambda_{%d}=%.3f$' % (k1, k1, k1 + 1, ratio[k1 - 1])),
              ((k2, k2), r'PC%d, $\lambda_{%d}/\lambda_{%d}=%.2f$' % (k2, hi, lo, lam[hi - 1] / lam[lo - 1])),
              ((k1, k1 + 1), r'PCs %d$\endash$%d, outer gap %.2f' % (k1, k1 + 1, outer))]
    ticks = [n for n in (30, 50, 100, 200, 400, 1000, 2000) if n < 0.8 * M] + [M]
    fig, axes = plt.subplots(1, 3, figsize=(6.0, 1.95))
    for ax, ((a, b), title) in zip(axes, panels):
        for m in ('DK', 'A', 'F', 'MC'):
            kw = dict(METHOD[m], ms=2.6) if m in ('A', 'F') else METHOD[m]
            ax.plot(c['sizes'], [c['loss'][N, a, b][m] for N in c['sizes']], **kw, zorder=3 if m == 'MC' else 2)
        tau_line(ax)
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_minor_locator(FixedLocator([]))
        ax.set_xticklabels([str(n) for n in ticks])
        ax.yaxis.set_major_locator(LogLocator(base=10, numticks=10))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_title(title)
        ax.set_xlabel(r'reference size $N$')
    axes[0].set_ylabel(r'recovery loss $q_G(N)$')
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h[::-1], l[::-1], loc='lower center', ncol=4, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(w_pad=1.2)
    save(fig, out, 'fig1_recovery')


def fig2(name, c, out):
    M, sizes = c['M'], c['sizes']
    fig, ax = plt.subplots(figsize=(3.0, 2.1))
    top = 0
    for n, (lo, hi) in c['boot'].items():
        ax.add_patch(Rectangle((n - 0.009 * M, lo), 0.018 * M, hi - lo, color=PURPLE, alpha=0.25, lw=0, zorder=1))
        top = max(top, hi)
    for m in ('DK', 'F', 'MC'):
        kw = dict(METHOD[m], ls='--' if m == 'DK' else 'none')
        if m == 'F':
            kw['ms'] = 3.0
        y = [c['counts'][m, n] for n in sizes]
        top = max(top, max(y))
        ax.plot(sizes, y, **kw, zorder=3 if m == 'MC' else 2)
    ax.set_title('%s (%d %s)' % (name, M, c['group']))
    ax.set_xlim(0, 1.04 * M)
    ax.set_xticks([0] + [n for n in (50, 100, 200, 400, 1000) if n < 0.75 * M][-2:] + [M])
    ax.set_xlabel(r'reference size $N$')
    ax.set_ylim(0, top + 1)
    ax.set_yticks(range(0, int(top) + 2, 2 if top > 8 else 1))
    ax.set_ylabel(r'block resolution $K(N)$')
    h, l = ax.get_legend_handles_labels()
    h, l = h[::-1] + [Patch(color=PURPLE, alpha=0.25, lw=0)], l[::-1] + ['F, 95% bootstrap range']
    fig.legend(h, l, loc='lower center', ncol=2, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    save(fig, out, 'fig2_resolution')


def fig3(title, controls, lam, qF, qMC, E, t, out):
    """lambda_k, q_k, alpha_k and 100 f_k at N = all controls; qMC may be None."""
    use_style()
    p = len(lam)
    k = np.arange(1, p + 1)
    aF = qF <= t
    aMC = aF if qMC is None else qMC <= t
    fonly, mconly = aF & ~aMC, aMC & ~aF
    f, noise = 100 * E['f'], 100 * E['nu'] / E['e'].sum()
    fig, axes = plt.subplots(4, 1, figsize=(3.2, 4.6), sharex=True,
                             gridspec_kw=dict(height_ratios=[0.8, 1.0, 0.9, 1.25]))

    def bars(ax, y):
        ax.bar(k, y, width=0.75, color=[GREEN if v else GREY for v in aF | aMC], lw=0, zorder=2)
        for sel, edge, hatch in ((fonly, PURPLE, '//////'), (mconly, 'black', '\\\\\\\\\\\\')):
            if sel.any():
                ax.bar(k[sel], y[sel], width=0.75, facecolor='none', edgecolor=edge, hatch=hatch, lw=0.8, zorder=3)

    axes[0].plot(k, lam, color='#4D4D4D', marker='o', ms=2.2, lw=0.9)
    axes[0].set_yscale('log')
    axes[0].set_title(title)
    axes[1].plot(k, qF, ls='none', marker='s', color=PURPLE, ms=2.8)
    if qMC is not None:
        axes[1].plot(k, qMC, ls='none', marker='o', mfc='white', mec='black', ms=3.4, mew=0.8)
    tau_line(axes[1])
    axes[1].set_yscale('log')
    bars(axes[2], E['alpha'])
    axes[2].axhline(0, color='#333333', lw=0.5)
    bars(axes[3], f)
    axes[3].plot(k, noise, ls='none', marker='_', ms=5.5, mew=1.2, color='black', zorder=4)
    axes[3].text(0.97, 0.95, r'$\Sigma_k e_k/\Sigma_k \nu_k = %.1f$' % (E['e'].sum() / E['nu'].sum()),
                 transform=axes[3].transAxes, ha='right', va='top', fontsize=7)
    axes[3].set_ylim(0, 1.3 * max(f.max(), noise.max()))
    axes[3].set_xlabel(r'component $k$')
    axes[3].set_xticks([1] + list(range(5, p + 1, 5)))
    axes[3].set_xticks(k, minor=True)
    axes[3].set_xlim(0.3, p + 0.7)
    for ax, lab in zip(axes, (r'$\lambda_k$', r'$q_k$ at $N=$ all %s' % controls, r'$\alpha_k$', r'$100\,f_k$ (%)')):
        ax.set_ylabel(lab)
        ax.yaxis.set_label_coords(-0.16, 0.5)

    h = [Patch(color=GREEN), Patch(color=GREY), Line2D([], [], ls='none', marker='s', color=PURPLE, ms=2.8),
         Line2D([], [], ls='none', marker='_', ms=5.5, mew=1.2, color='black')]
    l = [r'admitted ($q_k\leq %g$, %s)' % (t, 'F' if qMC is None else 'MC and F'), 'not admitted', r'F $q_k$',
         r'noise level $100\,\nu_k/\Sigma_j e_j$']
    if qMC is not None:
        h.insert(3, Line2D([], [], ls='none', marker='o', mfc='white', mec='black', ms=3.4))
        l.insert(3, r'MC $q_k$')
    if fonly.any():
        h.append(Patch(facecolor=GREEN, edgecolor=PURPLE, hatch='//////', lw=0.8))
        l.append('admitted by F, not by MC')
    if mconly.any():
        h.append(Patch(facecolor=GREEN, edgecolor='black', hatch='\\\\\\\\\\\\', lw=0.8))
        l.append('admitted by MC, not by F')
    fig.tight_layout(h_pad=0.4)
    fig.legend(h, l, loc='upper center', ncol=2, bbox_to_anchor=(0.5, 0.0))
    save(fig, out, 'fig3_native')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--folder', default='.', help='folder with stage1, verify and stage2')
    ap.add_argument('--name', default='Cohort', help='title of Figure 2')
    ap.add_argument('--out', default='figures')
    a = ap.parse_args(argv)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    use_style()
    c = load(a.folder)
    fig1(c, a.out)
    fig2(a.name, c, a.out)


if __name__ == '__main__':
    main()

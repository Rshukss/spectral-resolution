# Spectral resolution

Code for *Explained Variance, Recoverability and Reproducibility: Spectral Resolution of Disease
Effects in Resting-State fMRI* (MIDL 2027 submission).

From the Yeo-7 connectivity features of healthy controls, the code predicts how well each part of
their spectrum is recovered from a reference of $N$ controls (Stage 1). It then counts how many parts
are resolved (Stage 2) and places a clinical contrast on that spectrum (Stage 3A). It draws Figures 1–3
of the paper for one cohort.

## Setup

```
python -m venv .venv
.venv\Scripts\activate            # Windows
source .venv/bin/activate         # macOS and Linux
pip install -r requirements.txt
```

Needs Python 3.9 or later. Tested with Python 3.12, numpy 2.1 and matplotlib 3.9.

## Files

**Main files**

| File | Paper | Contents |
|---|---|---|
| `toolbox.py` | Secs. 2–3.4 | every function, grouped by stage |
| `stage1.py` | Secs. 3.1–3.2, Eq. 2, App. B | Stage 1: reference spectrum, fourth moments, predicted losses A, F, DK for every block and $N$ |
| `stage2.py` | Eq. 3, Sec. 3.3, App. B–C | Stage 2: $K_{\mathrm{axis}}$, $K_{\mathrm{boundary}}$, $K_{\mathrm{block}}$ and the partition, hard and soft; input bootstrap |
| `experiments.py` | Sec. 3.4, Eq. 4, Fig. 3 | additional analysis: Stage 3A and Figure 3 |

**Supplementary files**

| File | Paper | Contents |
|---|---|---|
| `features.py` | Sec. 2 | Stage 0: parcel time series → Yeo-7 features |
| `verify.py` | Eq. 1, Sec. 4.1 | empirical (Monte Carlo) recovery loss, against A, F and DK |
| `figures.py` | Figs. 1–3 | draws Figures 1–2; also draws Figure 3 for `experiments.py` |
| `example.py` | | the synthetic example |
| `example_figures/` | | Figures 1–3 of the synthetic example |

## Synthetic example

The study data cannot be shared. `example.py` instead builds one synthetic cohort from random parcel
time series: 412 controls and 137 patients after exclusions. It then runs every step on that cohort.
The cohort is made up and shares no participant, statistic or spectrum with the study cohorts.

```
python example.py --out example_output
```

The run takes about 2 minutes. The figures it draws are in `example_figures/`.

## Your own data

Start from what you have.

**A. Parcel time series**

- **`runs.csv`:** one row per participant, with columns `participant, path, tr` and any others you
  need, such as `group, age, sex`.
- **Each `path`:** a time × parcels array (`.npy`, `.csv`, `.tsv` or `.txt`), with NaN where a parcel
  has no signal.
- **`parcels.csv`:** one row per parcel column. Give the parcel's Yeo-7 network in a `network` column
  (`Vis`, `SomMot`, `DorsAttn`, `SalVentAttn`, `Limbic`, `Cont`, `Default`). Alternatively, give
  Schaefer names in a `name` column, such as `7Networks_LH_Vis_1`.

```
python features.py --list runs.csv --labels parcels.csv --out features
```

`features.py` does the following:

1. Keeps the first 6 minutes of each run (`--minutes`) and drops runs shorter than 5.5 minutes.
2. Drops parcels without signal, then z-scores each parcel and averages the parcels of each network.
3. Correlates the 7 network signals and keeps the 21 Fisher-z values above the diagonal.
4. Excludes a participant whose network has no signal.

**B. Yeo-7 network time series** (time × 7): as in A, with a `parcels.csv` of 7 rows, one per column.

**C. Yeo-7 features already computed:** write these two files and skip `features.py`.

- **`features/features.csv`:** `participant` and the 21 Fisher-z correlations, in any column order
  that is the same for everyone.
- **`features/participants.csv`:** `participant` and `group`, plus `age` and `sex` for Stage 3A.

Then run the stages. The commands below use controls `CN` and patients `AD`:

```
python stage1.py --features features/features.csv --participants features/participants.csv --group CN --out stage1
python verify.py --features features/features.csv --participants features/participants.csv --group CN --out verify
python stage2.py --stage1 stage1 --bootstrap 1000 --features features/features.csv --participants features/participants.csv --group CN --out stage2
python figures.py --folder . --name "My cohort" --out figures
python experiments.py --features features/features.csv --participants features/participants.csv --controls CN --patients AD --stage1 stage1 --verify verify --stage2 stage2 --name "My cohort" --out stage3a --figures figures
```

- **`verify.py`:** needed for Figures 1–2. Without it, Figure 3 shows F only.
- **Run time:** for about 400 controls, the bootstrap of `stage2.py` takes about 1.5 minutes,
  `verify.py` about 10 seconds, and the other steps a few seconds each.
- **Reference sizes:** both run at the paper's sizes below $M$ and at $M$ itself. Use `--sizes` to
  choose others.

## What each stage computes

**Stage 1.** The controls' covariance is $\Sigma = U\Lambda U^\top$, with scores $y_k = u_k^\top(x-\mu)$
and fourth moments $m_{k\ell} = \overline{y_k^2 y_\ell^2}$. Each contiguous block of ranks $G = [a, b]$
gets a recovery loss at reference size $N$:

- $q^A_G = D_G/(N-1)$, with $D_G=\sum_{k\in G,\ell\notin G}\lambda_k\lambda_\ell/(\lambda_k-\lambda_\ell)^2$
- $q^F_G = F_G/N + D_G/(N(N-1))$, with $F_G=\sum_{k\in G,\ell\notin G}m_{k\ell}/(\lambda_k-\lambda_\ell)^2$ (primary)
- DK, the Davis–Kahan bound: $4\,\mathbb E\lVert S_N-\Sigma\rVert_F^2/\delta_G^2$

There are $p(p+1)/2$ blocks, 231 for $p = 21$. `verify.py` computes the empirical loss of Eq. 1 that
these predict.

**Stage 2.** At tolerance $t = 0.25$:

- **$K_{\mathrm{axis}}$:** the axes with $q_k \le t$.
- **$K_{\mathrm{boundary}}$:** 1 + the number of boundaries with $q_{[1,j]} \le t/2$.
- **$K_{\mathrm{block}}$:** the most blocks in a partition whose blocks all pass.

Soft counts average each count over tolerances in $[t/2, 3t/2]$. The input bootstrap gives the range
of the F count over resamples of the controls.

**Stage 3A.** The contrast is
$d = \bar x_{\mathrm{AD}} - \bar x_{\mathrm{CN}} - \Gamma(\bar z_{\mathrm{AD}} - \bar z_{\mathrm{CN}})$,
adjusted for age and sex. $V_d$ comes from a bootstrap within each group. For each axis:

- $\alpha_k = u_k^\top d$, $e_k = \alpha_k^2/\lambda_k$ and $f_k = e_k/\sum_j e_j$.
- The noise level is $\nu_k = u_k^\top V_d u_k/\lambda_k$.
- $F_{\mathrm{clinical}}(N)$ is the share of the energy on the axes admitted at $N$.

## Stage 3 in the paper

In the paper, Stage 3 has three parts:

- **3A:** the contrast on one cohort's own spectrum.
- **3B:** the same contrast compared between two cohorts.
- **3C:** the variability of the reference against that of the contrast, using another cohort's
  contrast.

This repository uses one cohort to show the main method, spectral recovery (Stages 1 and 2). In the
paper, 3B and 3C are additional steps that depend on the cohorts at hand and can be implemented or
modified to suit them, so they are not included here. `experiments.py` hence implements 3A only, which shows the
disease signal on the axes that the reference recovers.

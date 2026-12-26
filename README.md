# Rotation periods of asteroids from Gaia DR4 photometry

Rotation periods for 110,520 numbered asteroids, fitted to the epoch photometry of Gaia Data Release 4 (DR4).
**25,299 of them are high-confidence (tier A).**

**[Download the list of the 25,299 high-confidence periods (CSV)](https://github.com/olegtropinin/gaia-dr4-periods/raw/main/data/high_confidence_periods.csv)**

They divide into three groups:

| Tier-A periods | Asteroids |
|---|---|
| agree with the period published in DR4 (within 3 %) | 19,372 |
| **differ from the period published in DR4** | **1,688** |
| no period published in DR4 | 4,239, of which 1,680 were found in no earlier catalogue checked |

Author: Oleg Tropynin, independent researcher, Kazakhstan (ORCID 0009-0006-5431-4285).
Status: v1.0.1, DOI [10.5281/zenodo.25656767](https://doi.org/10.5281/zenodo.25656767) (all versions). A paper describing the catalogue is in preparation; nothing here has been peer reviewed.
"Reviews" and "referees" in the commit messages are checks by AI agents during the work, not journal peer review.
The catalogue supersedes the periods of the [DR3 catalogue](https://github.com/olegtropinin/gaia-dr3-rotation-catalog).

## How reliable the periods are

The Asteroid Lightcurve Database (LCDB) was split by a hash of the asteroid number. One half trained the classifier; the
other half (TEST) measures the result.

| Check | Result |
|---|---|
| Tier A against LCDB, TEST | 4,391 of 4,915 agree within 3 % (89.3 %) |
| Same, LCDB quality U >= 3- | 1,145 of 1,192 (96.1 %) |
| The 1,688 conflicts with DR4, LCDB TEST | 254 of 294 support this work, none DR4 (86 of 88 for U >= 3-) |
| Conflicts without an LCDB period, TESS photometry | 164 of the 178 measurable (of 1,066) support this work, 1 DR4 |
| Candidates without any earlier period, TESS photometry | 74 of the 77 measurable (of 1,680) agree |
| Conflicts under a reimplementation of the DR4 objective function | lower residual at our period in 1,600 of 1,688 |

Read this before use:

- About one replacement in seven may be wrong, less any errors of the LCDB. For (39899) our tier-A period is probably wrong.
- Of the 1,680 candidates, 200 to 450 may be wrong. The faint ones are untested. They are candidates, not discoveries.
- 396 of the 1,688 conflicts have no usable outside period.
- The selection rule fixed in advance failed its acceptance condition (precision not below that of the earlier method). A
  stricter threshold still misses it by 0.3 percentage points, and the quoted precision is a second reading of TEST. See
  `PROTOCOL.md`.
- Outside tier A, prefer the DR4 period when the two differ. Periods without a tier should not be used individually.
- A body with one brightness maximum per rotation is fitted at twice its period. Periods below 2 h are not searched.

## Files

| Path | Content |
|---|---|
| **`data/high_confidence_periods.csv`** | **the 25,299 high-confidence (tier A) periods; start here** |
| `data/gaia_dr4_periods.csv` | all 110,520 solved asteroids, reliable or not |
| `data/conflicts_with_esa.csv` | the 1,688 conflicts, with the residuals of the DR4 objective at both periods |
| `data/candidates_new.csv` | the 1,680 candidates |
| `PROTOCOL.md`, `PROTOCOL_TESS.md` | analysis rules, with the times at which they were written |
| `protocols/PROTOCOL_history.patch` | every change of `PROTOCOL.md` in the original working repository |
| `tables/` | results behind the numbers above; `tess_*.csv` hold the TESS targets, fits and comparison |
| `figures/` | figures |
| `code/` | period search, selection and catalogue; `code/analysis/` checks, `code/check/` recounts, `code/tess/` TESS photometry |

The protocols were dated in a local repository. They were not registered with a third party.

### Columns

| Column | Meaning |
|---|---|
| `period_h`, `period_err_h` | sidereal period and its error (h); the error is given for tiers A and B and does not include the risk of a wrong minimum |
| `prob_correct`, `tier` | probability q that the period is right; A: q >= 0.833 and P < 100 h, B: 0.70 <= q < 0.833 and P < 100 h |
| `group` | `high_confidence_periods.csv` only: `agrees_with_dr4` (19,372), `differs_from_dr4` (1,688), `new_candidate` (1,680), `not_in_dr4_published_elsewhere` (2,559; the earlier period may differ from ours) |
| `spin_sense` | 1 prograde, -1 retrograde |
| `unphysical_axes` | 1 if no ellipsoid with a >= b >= c > 0 gives the fitted coefficients; the period is still valid |
| `amplitude_mag` | peak-to-peak model amplitude; empty for 202 tier-A rows, do not use above 2 mag |
| `n_transits`, `span_d`, `rchi2` | transits used, time span (d), reduced chi2 |
| `second_period_h`, `chi2_ratio_second` | second-best period and the ratio of its chi2 to the best |
| `H` | absolute magnitude (JPL) |
| `fourier_period_h` | period from the auxiliary Fourier method |
| `esa_period_h`, `esa_flags`, `esa_residual_mag` | solution published in DR4; a negative period means retrograde |
| `durech2026_period_h` | period of Durech & Hanus (2026) |
| `lcdb_period_h` | LCDB V4.0 period, U >= 2- |
| `published_before_dr4` | 1 if an earlier period was found in the sources checked |
| `rho_ours`, `rho_esa`, `esa_objective_prefers_ours` | conflicts only: residual (mag) at both periods; 1 if ours is lower by more than 2 % |

## Method in brief

One point per transit; geometry from an own integration of JPL elements. The squared brightness is a quadratic form in the
phase-angle bisector, which contains the triaxial ellipsoid. It is linear at a fixed pole and frequency, so every frequency
between 2 h and 1000 h is evaluated for 24 poles, and the 12 best minima are refined with 200 poles. A gradient-boosted
classifier turns 21 quantities of this fit and of a Fourier fit into the probability q. No quantity of the DR4 solution is used.

## Repeat the checks

From the root of the repository, with the packages in `requirements.txt` (Python 3.10):

```bash
python code/analysis/11_tess_check.py tess_check_new.csv   # TESS comparison; reproduces tables/tess_check.csv
python code/analysis/13_outside_counts.py                  # outside evidence for the conflicts
```

The full run needs a work directory with the scripts of `code/` and the inputs below, which are not redistributed here:
`fetch_dr4.sh`, `prep_dr4.py`, `pipeline.py` (Fourier method), `ell_run.py` (real data and shuffled nulls), `select4.py`, then
`code/analysis/07`, `08`, `09`. The other scripts document the analysis; they read the same work directory. The search
took about 35 minutes on 12 threads.

| Input | Source |
|---|---|
| DR4 `sso_observation`, `sso_source` | Gaia archive |
| Osculating elements, planet vectors | JPL Solar System Dynamics |
| LCDB V4.0 | PDS Small Bodies Node, doi:10.26033/j3xc-3359 |
| Durech & Hanus (2026) | doi:10.5281/zenodo.22812438 (CC BY 4.0) |
| Reliability score of Chawla (2026) | doi:10.5281/zenodo.25573171 |
| Other period tables | VizieR; named in `literature/data/independent_tables_vs_conflicts.csv` |
| TESS image cubes | MAST, public cloud copy |

## Licence and credits

Code: MIT. Tables and figures: CC BY 4.0. Columns copied from other catalogues belong to their sources: Gaia (ESA/Gaia/DPAC),
Durech & Hanus (2026, CC BY 4.0; only the period is copied) and the LCDB (Warner, Harris & Pravec). Please cite them as well.

This work has made use of data from the European Space Agency (ESA) mission Gaia, processed by the Gaia Data Processing and
Analysis Consortium (DPAC), and of data collected by the TESS mission, obtained from MAST.

The code, the tables and this text were made with an AI assistant (Claude, Anthropic) under the direction of the author.

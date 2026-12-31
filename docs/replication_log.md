# DAGGER replication log

Paper: Upendran et al. 2022 (DAGGER). Add new entries at the top of Entries, newest first. Don't rewrite old ones; if something turns out wrong, say so in a new entry.

RANDOM SEED: 14

## Practices

1. Define success first.
2. Read skeptically. Mark each choice as stated, ambiguous or missing.
3. Gather what exists: published version, supplements, errata, code, models.
4. Log data download dates, versions, seeds, assumptions and why.
5. Check the data against the paper before modeling.
6. Reproduce baselines and metrics first.
7. Build in small steps. Confirm a tiny version can learn before a long run.
8. Change one thing at a time. Keep test data out of those decisions.
9. Contact the authors once I have specific questions.
10. Report what matched, what didn't, deviations and run-to-run variation.

Keep the faithful replication separate from my own improvements, and label those.

## Improvements

My own changes, to try after the faithful replication, one at a time. Suggested with Claude; none tested.

- **OMNI gaps** (paper fills 0): standardize using valid values only; hold the last reading for short gaps, use the average for long ones; add a filled-value flag.
- **Speed with torch-harmonics** (Vishal's request): time each step first; cache Legendre values by station colatitude; batch the contraction; use `InverseRealSHT` for grid maps.
- **Vector spherical harmonics:** predict east and north as one vector field.
- **GRU hidden size:** compare 8, 16 and 32.
- **Station coverage:** weight the loss by station density; hold out stations to test spatial skill.

## Entries

### 2026-12-31: loading a sample and building the 21 inputs

- **Code:** `src/dec2026/load_data.py` (`DAGGERDataset`), not yet committed. I wrote the loader with Claude reviewing.
- **One sample:** `omni` (120, 21), `colat_rad` (175,), `mlt_rad` (175,), `target` (175, 2) as east then north in nT, `valid_stations` (175,).
- **Station mask:** valid means position and both target values are present. Empty rows are then filled with 0. Sample 0 has 141 valid stations.
- **Inputs:** the 21 features of §2.2, built from the file's 15 columns. `vx`, `vy`, `vz`, `density`, `psw` and position are not inputs themselves.
- **Order:** interpolate (`lerp` only), build features, zero-fill what is left (standardizing will go before the zero fill).
- **OMNI gaps:** two modes. `zero` follows the arXiv v1 §2.3 and is what I'm using for now. `lerp` follows Vishal's Jun 29 email: linear per column, end values held, `clock_angle` recomputed from the filled `by` and `bz`.
- **Standardization:** not done yet, for `omni` or the targets.

| Assumption | Why it needs checking |
|---|---|
| `BT = sqrt(by^2 + bz^2)`, `VSW = sqrt(vx^2 + vy^2 + vz^2)` | Definitions not checked against the paper |
| `f107` unscaled with `scalers.p`, read as (mean, std) | Stored value is negative, so it was scaled; gives 98.8 for sample 0 |
| `t` = unscaled `dipole` | Constant at about -25.48 in every row sampled (every 120th); units unverified, paper says radians. Carries no information. Ask Vishal |

### 2026-12-30: my understanding of the problem, checked against the paper

Checked with Claude against the arXiv v1 manuscript (`notes/DAGGER.pdf`); OMNI facts against NASA's OMNI documentation.

- **Task:** from 120 one-minute OMNI samples, predict the east and north magnetic perturbations (not the total field) 30 minutes after the last input, at MAGLAT 40 and above.
- **Model:** GRU (hidden 8), FC 16, FC 440 x 2 (real and imaginary), then a fixed spherical harmonic basis at each station's colatitude and MLT. MAE loss.
- **Training settings:** lr 5e-3, L2 5e-5, dropout 0.7, batch 8500, Adam.
- **Data source:** OMNI comes from several spacecraft (ACE and Wind at L1), time-shifted to the bow shock nose.
- **Missing values:** all filled with 0. Missing targets are masked from the loss; there is no station-count threshold. OMNI gaps are not masked.
- **Corrections to what I first said:** spacecraft are not all near-Earth; n is the number of samples (60T); no offline-station tolerance exists in the paper.

| Choice | Status | Note |
|---|---|---|
| Input list | stated, but my data differs | Paper lists 21 features; `val_data_2010.p` has 15 |
| Model output size | ambiguous | Max degree 20 gives 441 functions; 440 implies n = 0 is dropped (inference). How east and north share the output is unclear |
| Zero fill before or after standardizing | ambiguous | |
| Mask at test time and in persistence | missing | p. 5 names training and validation only |

- **`past_supermag` (resolves the open question below):** identical to the target from 150 minutes earlier in all 49,560 comparable samples.
- **Next:** find out whether the paper's inputs can be built from this file. `dipole` is near zero and `f107` appears already scaled.

### 2026-12-30: restart, reading the validation data and first station plot

- **Restart:** working again from an old starting point, in `src/dec2026/me.ipynb` (not yet committed).
- **Why:** mainly to see the data.
- **Loaded:** `val_data_2010.p` as a DataFrame, one row per sample (51,060), and the six SuperMAG feature names.
- **Read one sample:** `future_supermag[0]` of the first row, as a (175, 6) DataFrame with named columns. Rows with no station are NaN.
- **Converted:** `MAGLAT` to colatitude in radians (90 - MAGLAT) and `MLT` to radians (MLT x pi/12).
- **Plotted:** station positions on a polar plot, MLT as angle (midnight at bottom), degrees from the magnetic pole as radius. First attempt had angle and radius swapped; fixed.
- **Coordinates (checked with Claude, all samples):** `coords_radians` is (pi/2 - MLT x pi/12, colatitude) at the target time, to rounding error. The notebook uses `MAGLAT` and `MLT`, so `coords_radians` is not read.
- **Timing (checked with Claude, a few samples):** `past_supermag` MLT trails the target's by about 2.4 to 2.6 hours, consistent with a snapshot from the start of the input window. This bears on the open question in the entry below.

### 2026-12-30: 30-minute persistence baseline

- **Code:** `src/dec2026/main.py`, commit `e77d56b`.
- **Data:** `val_data_2010.p` (download date: not recorded; copied to choplab 2026-12-30; SHA-256 starts `af946b60b9eb`). Ten windows of 5,106 minutes each, from 2010-01-26 to 2010-12-06.
- **Method:** stations matched by MAGLAT and MLT, not by row (99.2% matched).
- **Rerun:** on choplab, same MAE, RMSE (to two decimals) and match rate. `seaborn` added for the run only.

| nT | MAE east | MAE north | RMSE east | RMSE north |
|---|---|---|---|---|
| Ours, 2010 | 7.09 | 9.17 | 18.85 | 26.73 |
| Paper §4.1 (p. 10), checked against the PDF | 13.63 | 10.39 | 35.88 | 26.46 |

- **Verdict:** not a reproduction. The data is a different slice.
- **Column labels:** checked with the dusk/dawn and low-latitude sign test; `dbn_nez` behaves as north.
- **Open:** are east and north swapped in §4.1? In Table 3, persistence error is lower for east than north in both storms, as in our 2010 run; §4.1 has the reverse. This is an inference, since different test data could also explain it. The paper's evaluation code has not been read.
- **Open:** is `past_supermag` a single snapshot from the start of the input window? Inferred, to confirm with Vishal.

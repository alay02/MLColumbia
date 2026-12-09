# Slices, H = 5

Command: `uv run python -m member_e.pipeline --stage2` (run from the repo root). Stage 2 total runtime 17.6 min, peak memory (max RSS) 4.14 GB. python 3.12.3, scikit-learn 1.9.1, numpy 2.5.5, scipy 1.18.1.  
Variants run: H = 5: main, hist_cal; H = 15: main, tod, tod_close, cal, hist, hist_cal, hist_cal_ix, hist_cal_minus_history, hist_cal_minus_tod, hist_cal_minus_close, hist_cal_minus_fomc, hist_cal_rawdummies; H = 30: main, hist_cal. At H = 5 and H = 30 only main and hist_cal were run (as planned).  
All numbers are validation months (folds 1-4), every variant and main on the same common rows (target and every hist_cal_ix column present). k grid 1..p for every variant and both models (k = p is OLS and selectable); k chosen on the inner holdout only. Columns that are constant on a fold's training rows are left out (only cal_tod_1530 and ix_tod_1530 at H = 30, where no row after 15:29 has a target), so p is 62 for hist_cal at H = 30 (cal_tod_1530 dropped).

## Caveats

- Sparse and 0/1 columns are standardized like every other column (except in `hist_cal_rawdummies`), which gives a
  rare dummy a full unit of variance and changes PCA's ordering of components. Per-column nonzero shares and scale
  factors: `sparsity.md`. Effect of not standardizing the dummies: `hist_cal` vs `hist_cal_rawdummies` in
  `practical_k.md` and `variants_H15.md`.
- FOMC effects rest on very few events (one statement day per validation month at most): `fomc.md`. Every comparison
  that adds or removes the fomc group is annotated with the validation FOMC days and rows it rests on.
- `cal_close_overlap_H` is nonzero only in the last minutes before the close (`sparsity.md`): judge it on slice (a)
  in `slices_H*.md`, not on overall RMSE.
- History features drop each stock's first trading day: all variants and main are scored on the same common rows
  (per-stock rows lost: `rows.md`).
- Validation numbers are for reporting only; no variant or k was chosen on them.

bias = mean of (y_true - y_pred): positive = forecasts too low. days = distinct trading days in the slice.

## (a) window reaches 15:50 (t >= 15:45)

| model | variant | n | days | bias | rmse |
|---|---|---|---|---|---|
| baseline | - | 12,562 | 86 | 0.1004 | 0.5852 |
| pls | main | 12,562 | 86 | 0.1411 | 0.4691 |
| pcr | main | 12,562 | 86 | 0.1422 | 0.4695 |
| ols | main | 12,562 | 86 | 0.1411 | 0.4693 |
| pls | hist_cal | 12,562 | 86 | 0.0303 | 0.4479 |
| pcr | hist_cal | 12,562 | 86 | 0.0332 | 0.4485 |
| ols | hist_cal | 12,562 | 86 | 0.0335 | 0.4485 |

## (b) FOMC release in window (cal_fomc_in_window_5 = 1)

| model | variant | n | days | bias | rmse |
|---|---|---|---|---|---|
| baseline | - | 210 | 3 | 1.1315 | 1.3026 |
| pls | main | 210 | 3 | 1.1938 | 1.3464 |
| pcr | main | 210 | 3 | 1.1956 | 1.3475 |
| ols | main | 210 | 3 | 1.1952 | 1.3474 |
| pls | hist_cal | 210 | 3 | 0.4438 | 0.9207 |
| pcr | hist_cal | 210 | 3 | 0.4309 | 0.9097 |
| ols | hist_cal | 210 | 3 | 0.4296 | 0.9072 |

## (c) forecasts made 10:00-10:59

| model | variant | n | days | bias | rmse |
|---|---|---|---|---|---|
| baseline | - | 75,210 | 86 | -0.0321 | 0.5372 |
| pls | main | 75,210 | 86 | -0.0264 | 0.4087 |
| pcr | main | 75,210 | 86 | -0.0263 | 0.4089 |
| ols | main | 75,210 | 86 | -0.0268 | 0.4090 |
| pls | hist_cal | 75,210 | 86 | -0.0078 | 0.4020 |
| pcr | hist_cal | 75,210 | 86 | -0.0059 | 0.4021 |
| ols | hist_cal | 75,210 | 86 | -0.0092 | 0.4019 |

# Slices, H = 30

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

## (a) window reaches 15:50 (t >= 15:20)

| model | variant | n | days | bias | rmse |
|---|---|---|---|---|---|
| baseline | - | 12,477 | 86 | 0.1036 | 0.3012 |
| pls | main | 12,477 | 86 | 0.0921 | 0.2639 |
| pcr | main | 12,477 | 86 | 0.0913 | 0.2637 |
| ols | main | 12,477 | 86 | 0.0912 | 0.2638 |
| pls | hist_cal | 12,477 | 86 | 0.0042 | 0.2369 |
| pcr | hist_cal | 12,477 | 86 | 0.0038 | 0.2372 |
| ols | hist_cal | 12,477 | 86 | 0.0037 | 0.2372 |

## (b) FOMC release in window (cal_fomc_in_window_30 = 1)

| model | variant | n | days | bias | rmse |
|---|---|---|---|---|---|
| baseline | - | 1,260 | 3 | 0.7613 | 0.8698 |
| pls | main | 1,260 | 3 | 0.7299 | 0.8484 |
| pcr | main | 1,260 | 3 | 0.7311 | 0.8494 |
| ols | main | 1,260 | 3 | 0.7313 | 0.8498 |
| pls | hist_cal | 1,260 | 3 | 0.2992 | 0.6017 |
| pcr | hist_cal | 1,260 | 3 | 0.3038 | 0.6092 |
| ols | hist_cal | 1,260 | 3 | 0.3039 | 0.6091 |

## (c) forecasts made 10:00-10:59

| model | variant | n | days | bias | rmse |
|---|---|---|---|---|---|
| baseline | - | 74,907 | 86 | -0.2116 | 0.3250 |
| pls | main | 74,907 | 86 | -0.0631 | 0.2377 |
| pcr | main | 74,907 | 86 | -0.0630 | 0.2380 |
| ols | main | 74,907 | 86 | -0.0631 | 0.2380 |
| pls | hist_cal | 74,907 | 86 | -0.0146 | 0.2113 |
| pcr | hist_cal | 74,907 | 86 | -0.0147 | 0.2114 |
| ols | hist_cal | 74,907 | 86 | -0.0147 | 0.2114 |

# Slices, H = 15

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

## (a) window reaches 15:50 (t >= 15:35)

| model | variant | n | days | bias | rmse |
|---|---|---|---|---|---|
| baseline | - | 12,534 | 86 | 0.1280 | 0.3774 |
| pls | main | 12,534 | 86 | 0.1144 | 0.3230 |
| pcr | main | 12,534 | 86 | 0.1144 | 0.3227 |
| ols | main | 12,534 | 86 | 0.1132 | 0.3222 |
| pls | cal | 12,534 | 86 | 0.0105 | 0.3007 |
| pcr | cal | 12,534 | 86 | 0.0104 | 0.3004 |
| ols | cal | 12,534 | 86 | 0.0102 | 0.3004 |
| pls | hist_cal | 12,534 | 86 | 0.0170 | 0.2928 |
| pcr | hist_cal | 12,534 | 86 | 0.0171 | 0.2926 |
| ols | hist_cal | 12,534 | 86 | 0.0171 | 0.2926 |
| pls | hist_cal_ix | 12,534 | 86 | 0.0065 | 0.2910 |
| pcr | hist_cal_ix | 12,534 | 86 | 0.0078 | 0.2904 |
| ols | hist_cal_ix | 12,534 | 86 | 0.0078 | 0.2904 |

## (b) FOMC release in window (cal_fomc_in_window_15 = 1)

| model | variant | n | days | bias | rmse |
|---|---|---|---|---|---|
| baseline | - | 630 | 3 | 0.9073 | 1.0262 |
| pls | main | 630 | 3 | 0.9067 | 1.0259 |
| pcr | main | 630 | 3 | 0.9073 | 1.0262 |
| ols | main | 630 | 3 | 0.9083 | 1.0275 |
| pls | cal | 630 | 3 | 0.3242 | 0.6958 |
| pcr | cal | 630 | 3 | 0.3334 | 0.7094 |
| ols | cal | 630 | 3 | 0.3355 | 0.7115 |
| pls | hist_cal | 630 | 3 | 0.3348 | 0.6884 |
| pcr | hist_cal | 630 | 3 | 0.3377 | 0.6930 |
| ols | hist_cal | 630 | 3 | 0.3384 | 0.6936 |
| pls | hist_cal_ix | 630 | 3 | 0.3459 | 0.6927 |
| pcr | hist_cal_ix | 630 | 3 | 0.3428 | 0.6948 |
| ols | hist_cal_ix | 630 | 3 | 0.3433 | 0.6949 |

## (c) forecasts made 10:00-10:59

| model | variant | n | days | bias | rmse |
|---|---|---|---|---|---|
| baseline | - | 75,109 | 86 | -0.0998 | 0.3232 |
| pls | main | 75,109 | 86 | -0.0429 | 0.2693 |
| pcr | main | 75,109 | 86 | -0.0430 | 0.2695 |
| ols | main | 75,109 | 86 | -0.0431 | 0.2697 |
| pls | cal | 75,109 | 86 | -0.0156 | 0.2641 |
| pcr | cal | 75,109 | 86 | -0.0153 | 0.2642 |
| ols | cal | 75,109 | 86 | -0.0153 | 0.2644 |
| pls | hist_cal | 75,109 | 86 | -0.0110 | 0.2538 |
| pcr | hist_cal | 75,109 | 86 | -0.0113 | 0.2538 |
| ols | hist_cal | 75,109 | 86 | -0.0112 | 0.2540 |
| pls | hist_cal_ix | 75,109 | 86 | -0.0158 | 0.2543 |
| pcr | hist_cal_ix | 75,109 | 86 | -0.0147 | 0.2542 |
| ols | hist_cal_ix | 75,109 | 86 | -0.0169 | 0.2548 |

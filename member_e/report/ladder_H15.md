# Ladder and leave-one-out, H = 15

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

delta_rmse = RMSE(variant) - RMSE(vs), negative = variant better. folds_better = folds where the variant's RMSE is lower. dm_t = Diebold-Mariano t on daily mean squared-error differences (member_b.metrics.dm_test, Newey-West, 5 day lags), negative = variant better; left empty where the two forecasts are identical up to rounding (OLS does not depend on column scaling). hist_cal vs main is the full step at every horizon. hist_cal_minus_history has the same columns as cal (in another order), so their results coincide.

## Ladder (each rung vs the rung before it)

| model | variant | vs | rmse | rmse_vs | delta_rmse | folds_better | dm_t | dm_days |
|---|---|---|---|---|---|---|---|---|
| pls | tod | main | 0.2923 | 0.2945 | -0.0022 | 4/4 | -7.5962 | 86 |
| pcr | tod | main | 0.2922 | 0.2944 | -0.0022 | 4/4 | -7.7533 | 86 |
| ols | tod | main | 0.2923 | 0.2945 | -0.0022 | 4/4 | -7.5445 | 86 |
| pls | tod_close | tod | 0.2921 | 0.2923 | -0.0002 | 4/4 | -6.2234 | 86 |
| pcr | tod_close | tod | 0.2920 | 0.2922 | -0.0002 | 4/4 | -5.8028 | 86 |
| ols | tod_close | tod | 0.2921 | 0.2923 | -0.0002 | 4/4 | -5.8026 | 86 |
| pls | cal | tod_close | 0.2907 | 0.2921 | -0.0014 | 3/4 | -1.5349 | 86 |
| pcr | cal | tod_close | 0.2907 | 0.2920 | -0.0013 | 3/4 | -1.4639 | 86 |
| ols | cal | tod_close | 0.2908 | 0.2921 | -0.0013 | 3/4 | -1.4679 | 86 |
| pls | hist | main | 0.2836 | 0.2945 | -0.0109 | 4/4 | -15.8367 | 86 |
| pcr | hist | main | 0.2835 | 0.2944 | -0.0109 | 4/4 | -15.5385 | 86 |
| ols | hist | main | 0.2836 | 0.2945 | -0.0109 | 4/4 | -15.1469 | 86 |
| pls | hist_cal | hist | 0.2806 | 0.2836 | -0.0030 | 4/4 | -2.4812 | 86 |
| pcr | hist_cal | hist | 0.2806 | 0.2835 | -0.0029 | 4/4 | -2.3721 | 86 |
| ols | hist_cal | hist | 0.2807 | 0.2836 | -0.0029 | 4/4 | -2.4124 | 86 |
| pls | hist_cal | cal | 0.2806 | 0.2907 | -0.0101 | 4/4 | -11.1057 | 86 |
| pcr | hist_cal | cal | 0.2806 | 0.2907 | -0.0101 | 4/4 | -10.7960 | 86 |
| ols | hist_cal | cal | 0.2807 | 0.2908 | -0.0101 | 4/4 | -10.7316 | 86 |
| pls | hist_cal_ix | hist_cal | 0.2804 | 0.2806 | -0.0002 | 3/4 | -2.3664 | 86 |
| pcr | hist_cal_ix | hist_cal | 0.2803 | 0.2806 | -0.0003 | 4/4 | -2.9775 | 86 |
| ols | hist_cal_ix | hist_cal | 0.2803 | 0.2807 | -0.0004 | 3/4 | -3.5933 | 86 |
| pls | hist_cal | main | 0.2806 | 0.2945 | -0.0139 | 4/4 | -9.4605 | 86 |
| pcr | hist_cal | main | 0.2806 | 0.2944 | -0.0138 | 4/4 | -9.2743 | 86 |
| ols | hist_cal | main | 0.2807 | 0.2945 | -0.0138 | 4/4 | -9.2034 | 86 |

## Leave one group out of hist_cal (and the dummy-scaling check)

| model | variant | vs | rmse | rmse_vs | delta_rmse | folds_better | dm_t | dm_days |
|---|---|---|---|---|---|---|---|---|
| pls | hist_cal_minus_history | hist_cal | 0.2907 | 0.2806 | 0.0101 | 0/4 | 11.1057 | 86 |
| pcr | hist_cal_minus_history | hist_cal | 0.2907 | 0.2806 | 0.0101 | 0/4 | 10.7960 | 86 |
| ols | hist_cal_minus_history | hist_cal | 0.2908 | 0.2807 | 0.0101 | 0/4 | 10.7316 | 86 |
| pls | hist_cal_minus_tod | hist_cal | 0.2811 | 0.2806 | 0.0005 | 1/4 | 1.4008 | 86 |
| pcr | hist_cal_minus_tod | hist_cal | 0.2810 | 0.2806 | 0.0004 | 1/4 | 1.0658 | 86 |
| ols | hist_cal_minus_tod | hist_cal | 0.2812 | 0.2807 | 0.0005 | 1/4 | 1.2095 | 86 |
| pls | hist_cal_minus_close | hist_cal | 0.2808 | 0.2806 | 0.0002 | 0/4 | 4.8485 | 86 |
| pcr | hist_cal_minus_close | hist_cal | 0.2809 | 0.2806 | 0.0003 | 0/4 | 6.1715 | 86 |
| ols | hist_cal_minus_close | hist_cal | 0.2809 | 0.2807 | 0.0003 | 0/4 | 6.1773 | 86 |
| pls | hist_cal_minus_fomc | hist_cal | 0.2821 | 0.2806 | 0.0015 | 2/4 | 1.3822 | 86 |
| pcr | hist_cal_minus_fomc | hist_cal | 0.2821 | 0.2806 | 0.0015 | 2/4 | 1.3295 | 86 |
| ols | hist_cal_minus_fomc | hist_cal | 0.2822 | 0.2807 | 0.0015 | 2/4 | 1.3803 | 86 |
| pls | hist_cal_rawdummies | hist_cal | 0.2814 | 0.2806 | 0.0009 | 1/4 | 1.3668 | 86 |
| pcr | hist_cal_rawdummies | hist_cal | 0.2819 | 0.2806 | 0.0013 | 1/4 | 1.2626 | 86 |
| ols | hist_cal_rawdummies | hist_cal | 0.2807 | 0.2807 | 2.8e-16 | 0/4 | nan | 86 |

## FOMC annotations

- cal vs tod_close: FOMC: 3 validation days, 630 in-window rows, 4,619 after-14:00 rows; effect estimated from 3 events.
- hist_cal vs hist: FOMC: 3 validation days, 630 in-window rows, 4,619 after-14:00 rows; effect estimated from 3 events.
- hist_cal vs main: FOMC: 3 validation days, 630 in-window rows, 4,619 after-14:00 rows; effect estimated from 3 events.
- hist_cal_minus_fomc vs hist_cal: FOMC: 3 validation days, 630 in-window rows, 4,619 after-14:00 rows; effect estimated from 3 events.

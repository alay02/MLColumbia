# Ladder and leave-one-out, H = 30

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
| pls | hist_cal | main | 0.2363 | 0.2566 | -0.0203 | 4/4 | -8.8977 | 86 |
| pcr | hist_cal | main | 0.2364 | 0.2566 | -0.0202 | 4/4 | -8.7507 | 86 |
| ols | hist_cal | main | 0.2364 | 0.2567 | -0.0203 | 4/4 | -8.7954 | 86 |

## Leave one group out of hist_cal (and the dummy-scaling check)

| model | variant | vs | rmse | rmse_vs | delta_rmse | folds_better | dm_t | dm_days |
|---|---|---|---|---|---|---|---|---|

## FOMC annotations

- hist_cal vs main: FOMC: 3 validation days, 1,260 in-window rows, 3,948 after-14:00 rows; effect estimated from 3 events.

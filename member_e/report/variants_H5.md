# Variants, H = 5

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

## Folds 1-4 pooled

| model | variant | n | rmse | mae | r2_vs_baseline | qlike | bias | rank_corr_within_stock |
|---|---|---|---|---|---|---|---|---|
| baseline | - | 440,107 | 0.5693 | 0.4415 | 0.0000 | 2.0631 | -0.0074 | 0.4583 |
| pls | main | 440,107 | 0.4382 | 0.3385 | 0.4076 | 0.4226 | -0.0160 | 0.5738 |
| pcr | main | 440,107 | 0.4382 | 0.3385 | 0.4076 | 0.4229 | -0.0157 | 0.5755 |
| ols | main | 440,107 | 0.4382 | 0.3385 | 0.4074 | 0.4230 | -0.0158 | 0.5664 |
| pls | hist_cal | 440,107 | 0.4313 | 0.3335 | 0.4261 | 0.4041 | -0.0101 | 0.6024 |
| pcr | hist_cal | 440,107 | 0.4314 | 0.3336 | 0.4258 | 0.4044 | -0.0098 | 0.6013 |
| ols | hist_cal | 440,107 | 0.4314 | 0.3336 | 0.4258 | 0.4045 | -0.0096 | 0.5906 |

## Fold 1

| model | variant | n | rmse | mae | r2_vs_baseline | qlike | bias | rank_corr_within_stock |
|---|---|---|---|---|---|---|---|---|
| baseline | - | 113,623 | 0.5510 | 0.4279 | 0.0000 | 2.5806 | -0.0072 | 0.4107 |
| pls | main | 113,623 | 0.4215 | 0.3292 | 0.4149 | 0.4283 | 0.0432 | 0.5427 |
| pcr | main | 113,623 | 0.4215 | 0.3291 | 0.4149 | 0.4284 | 0.0434 | 0.5457 |
| ols | main | 113,623 | 0.4216 | 0.3292 | 0.4147 | 0.4283 | 0.0430 | 0.5345 |
| pls | hist_cal | 113,623 | 0.4159 | 0.3240 | 0.4303 | 0.3857 | 0.0194 | 0.5666 |
| pcr | hist_cal | 113,623 | 0.4164 | 0.3246 | 0.4289 | 0.3869 | 0.0202 | 0.5643 |
| ols | hist_cal | 113,623 | 0.4162 | 0.3244 | 0.4294 | 0.3861 | 0.0203 | 0.5526 |

## Fold 2

| model | variant | n | rmse | mae | r2_vs_baseline | qlike | bias | rank_corr_within_stock |
|---|---|---|---|---|---|---|---|---|
| baseline | - | 107,216 | 0.5709 | 0.4416 | 0.0000 | 2.1306 | -0.0072 | 0.3692 |
| pls | main | 107,216 | 0.4410 | 0.3391 | 0.4034 | 0.4117 | -0.0444 | 0.4940 |
| pcr | main | 107,216 | 0.4410 | 0.3391 | 0.4034 | 0.4118 | -0.0444 | 0.4941 |
| ols | main | 107,216 | 0.4412 | 0.3392 | 0.4029 | 0.4120 | -0.0444 | 0.4916 |
| pls | hist_cal | 107,216 | 0.4349 | 0.3350 | 0.4199 | 0.4067 | -0.0282 | 0.5003 |
| pcr | hist_cal | 107,216 | 0.4348 | 0.3350 | 0.4201 | 0.4066 | -0.0281 | 0.5015 |
| ols | hist_cal | 107,216 | 0.4350 | 0.3351 | 0.4195 | 0.4073 | -0.0279 | 0.5003 |

## Fold 3

| model | variant | n | rmse | mae | r2_vs_baseline | qlike | bias | rank_corr_within_stock |
|---|---|---|---|---|---|---|---|---|
| baseline | - | 105,870 | 0.5701 | 0.4432 | 0.0000 | 1.8345 | -0.0075 | 0.3891 |
| pls | main | 105,870 | 0.4352 | 0.3369 | 0.4172 | 0.4173 | -0.0130 | 0.5466 |
| pcr | main | 105,870 | 0.4353 | 0.3369 | 0.4171 | 0.4173 | -0.0130 | 0.5457 |
| ols | main | 105,870 | 0.4353 | 0.3369 | 0.4170 | 0.4178 | -0.0128 | 0.5453 |
| pls | hist_cal | 105,870 | 0.4292 | 0.3325 | 0.4333 | 0.4011 | -0.0083 | 0.5494 |
| pcr | hist_cal | 105,870 | 0.4291 | 0.3324 | 0.4336 | 0.4008 | -0.0081 | 0.5494 |
| ols | hist_cal | 105,870 | 0.4291 | 0.3324 | 0.4336 | 0.4011 | -0.0080 | 0.5467 |

## Fold 4

| model | variant | n | rmse | mae | r2_vs_baseline | qlike | bias | rank_corr_within_stock |
|---|---|---|---|---|---|---|---|---|
| baseline | - | 113,398 | 0.5847 | 0.4534 | 0.0000 | 1.6940 | -0.0075 | 0.3887 |
| pls | main | 113,398 | 0.4543 | 0.3486 | 0.3962 | 0.4320 | -0.0513 | 0.5197 |
| pcr | main | 113,398 | 0.4543 | 0.3486 | 0.3964 | 0.4330 | -0.0505 | 0.5200 |
| ols | main | 113,398 | 0.4543 | 0.3486 | 0.3963 | 0.4331 | -0.0505 | 0.5203 |
| pls | hist_cal | 113,398 | 0.4447 | 0.3424 | 0.4214 | 0.4229 | -0.0242 | 0.5296 |
| pcr | hist_cal | 113,398 | 0.4447 | 0.3424 | 0.4215 | 0.4233 | -0.0240 | 0.5297 |
| ols | hist_cal | 113,398 | 0.4447 | 0.3424 | 0.4214 | 0.4234 | -0.0238 | 0.5299 |

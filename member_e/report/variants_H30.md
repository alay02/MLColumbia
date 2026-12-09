# Variants, H = 30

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
| baseline | - | 407,628 | 0.2912 | 0.2270 | 0.0000 | 0.1819 | -0.0678 | 0.6881 |
| pls | main | 407,628 | 0.2566 | 0.1982 | 0.2232 | 0.1541 | -0.0197 | 0.6950 |
| pcr | main | 407,628 | 0.2566 | 0.1982 | 0.2233 | 0.1540 | -0.0197 | 0.6939 |
| ols | main | 407,628 | 0.2567 | 0.1983 | 0.2227 | 0.1541 | -0.0199 | 0.6876 |
| pls | hist_cal | 407,628 | 0.2363 | 0.1824 | 0.3415 | 0.1288 | -0.0102 | 0.7387 |
| pcr | hist_cal | 407,628 | 0.2364 | 0.1824 | 0.3407 | 0.1292 | -0.0101 | 0.7501 |
| ols | hist_cal | 407,628 | 0.2364 | 0.1824 | 0.3409 | 0.1292 | -0.0100 | 0.7435 |

## Fold 1

| model | variant | n | rmse | mae | r2_vs_baseline | qlike | bias | rank_corr_within_stock |
|---|---|---|---|---|---|---|---|---|
| baseline | - | 104,949 | 0.2690 | 0.2107 | 0.0000 | 0.1524 | -0.0649 | 0.6681 |
| pls | main | 104,949 | 0.2386 | 0.1833 | 0.2135 | 0.1462 | 0.0477 | 0.6845 |
| pcr | main | 104,949 | 0.2385 | 0.1832 | 0.2142 | 0.1461 | 0.0477 | 0.6825 |
| ols | main | 104,949 | 0.2387 | 0.1834 | 0.2127 | 0.1464 | 0.0477 | 0.6753 |
| pls | hist_cal | 104,949 | 0.2247 | 0.1743 | 0.3027 | 0.1160 | 0.0164 | 0.7077 |
| pcr | hist_cal | 104,949 | 0.2250 | 0.1744 | 0.3006 | 0.1166 | 0.0162 | 0.7185 |
| ols | hist_cal | 104,949 | 0.2252 | 0.1746 | 0.2993 | 0.1169 | 0.0163 | 0.7107 |

## Fold 2

| model | variant | n | rmse | mae | r2_vs_baseline | qlike | bias | rank_corr_within_stock |
|---|---|---|---|---|---|---|---|---|
| baseline | - | 99,013 | 0.2992 | 0.2303 | 0.0000 | 0.2009 | -0.0666 | 0.6352 |
| pls | main | 99,013 | 0.2630 | 0.2019 | 0.2276 | 0.1589 | -0.0523 | 0.6380 |
| pcr | main | 99,013 | 0.2630 | 0.2019 | 0.2274 | 0.1587 | -0.0523 | 0.6410 |
| ols | main | 99,013 | 0.2630 | 0.2019 | 0.2275 | 0.1586 | -0.0526 | 0.6393 |
| pls | hist_cal | 99,013 | 0.2453 | 0.1865 | 0.3281 | 0.1441 | -0.0288 | 0.6497 |
| pcr | hist_cal | 99,013 | 0.2453 | 0.1864 | 0.3279 | 0.1445 | -0.0282 | 0.6512 |
| ols | hist_cal | 99,013 | 0.2453 | 0.1864 | 0.3279 | 0.1446 | -0.0281 | 0.6504 |

## Fold 3

| model | variant | n | rmse | mae | r2_vs_baseline | qlike | bias | rank_corr_within_stock |
|---|---|---|---|---|---|---|---|---|
| baseline | - | 98,282 | 0.2846 | 0.2246 | 0.0000 | 0.1610 | -0.0703 | 0.6812 |
| pls | main | 98,282 | 0.2508 | 0.1957 | 0.2232 | 0.1402 | -0.0181 | 0.6877 |
| pcr | main | 98,282 | 0.2508 | 0.1958 | 0.2236 | 0.1402 | -0.0183 | 0.6864 |
| ols | main | 98,282 | 0.2508 | 0.1958 | 0.2236 | 0.1402 | -0.0183 | 0.6864 |
| pls | hist_cal | 98,282 | 0.2311 | 0.1798 | 0.3405 | 0.1180 | -0.0101 | 0.7020 |
| pcr | hist_cal | 98,282 | 0.2313 | 0.1799 | 0.3393 | 0.1182 | -0.0101 | 0.6990 |
| ols | hist_cal | 98,282 | 0.2309 | 0.1797 | 0.3415 | 0.1179 | -0.0101 | 0.6978 |

## Fold 4

| model | variant | n | rmse | mae | r2_vs_baseline | qlike | bias | rank_corr_within_stock |
|---|---|---|---|---|---|---|---|---|
| baseline | - | 105,384 | 0.3102 | 0.2422 | 0.0000 | 0.2131 | -0.0694 | 0.6294 |
| pls | main | 105,384 | 0.2728 | 0.2120 | 0.2265 | 0.1702 | -0.0576 | 0.6450 |
| pcr | main | 105,384 | 0.2729 | 0.2120 | 0.2262 | 0.1704 | -0.0577 | 0.6450 |
| ols | main | 105,384 | 0.2730 | 0.2121 | 0.2254 | 0.1706 | -0.0579 | 0.6445 |
| pls | hist_cal | 105,384 | 0.2437 | 0.1891 | 0.3830 | 0.1374 | -0.0191 | 0.6696 |
| pcr | hist_cal | 105,384 | 0.2437 | 0.1891 | 0.3829 | 0.1375 | -0.0191 | 0.6696 |
| ols | hist_cal | 105,384 | 0.2437 | 0.1891 | 0.3829 | 0.1375 | -0.0191 | 0.6697 |

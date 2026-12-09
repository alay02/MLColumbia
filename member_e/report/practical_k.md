# Practical k

Command: `uv run python -m member_e.pipeline --stage2` (run from the repo root). Stage 2 total runtime 17.6 min, peak memory (max RSS) 4.14 GB. python 3.12.3, scikit-learn 1.9.1, numpy 2.5.5, scipy 1.18.1.  
Variants run: H = 5: main, hist_cal; H = 15: main, tod, tod_close, cal, hist, hist_cal, hist_cal_ix, hist_cal_minus_history, hist_cal_minus_tod, hist_cal_minus_close, hist_cal_minus_fomc, hist_cal_rawdummies; H = 30: main, hist_cal. At H = 5 and H = 30 only main and hist_cal were run (as planned).  
All numbers are validation months (folds 1-4), every variant and main on the same common rows (target and every hist_cal_ix column present). k grid 1..p for every variant and both models (k = p is OLS and selectable); k chosen on the inner holdout only. Columns that are constant on a fold's training rows are left out (only cal_tod_1530 and ix_tod_1530 at H = 30, where no row after 15:29 has a target), so p is 62 for hist_cal at H = 30 (cal_tod_1530 dropped).

practical_k = the smallest k whose inner-holdout RMSE (mean over folds 1-4) is within 0.001 of that variant's OLS inner-holdout RMSE (mean over folds). chosen_k = the k picked per fold (minimum inner-holdout RMSE).

| model | variant | horizon | p | practical_k | chosen_k_folds_1_4 | ols_inner_rmse_mean | inner_rmse_at_practical_k |
|---|---|---|---|---|---|---|---|
| pls | main | 5 | 45 | 6 | 17 / 21 / 19 / 19 | 0.4328 | 0.4336 |
| pcr | main | 5 | 45 | 19 | 35 / 33 / 32 / 39 | 0.4328 | 0.4337 |
| pls | hist_cal | 5 | 63 | 6 | 8 / 30 / 16 / 32 | 0.4274 | 0.4280 |
| pcr | hist_cal | 5 | 63 | 34 | 36 / 51 / 50 / 56 | 0.4274 | 0.4276 |
| pls | main | 15 | 45 | 10 | 17 / 25 / 19 / 22 | 0.2905 | 0.2912 |
| pcr | main | 15 | 45 | 24 | 35 / 34 / 32 / 40 | 0.2905 | 0.2913 |
| pls | tod | 15 | 56 | 10 | 17 / 27 / 22 / 26 | 0.2889 | 0.2898 |
| pcr | tod | 15 | 56 | 35 | 46 / 45 / 44 / 51 | 0.2889 | 0.2897 |
| pls | tod_close | 15 | 57 | 11 | 17 / 28 / 22 / 26 | 0.2887 | 0.2892 |
| pcr | tod_close | 15 | 57 | 36 | 47 / 46 / 45 / 52 | 0.2887 | 0.2894 |
| pls | cal | 15 | 59 | 11 | 20 / 27 / 22 / 28 | 0.2882 | 0.2887 |
| pcr | cal | 15 | 59 | 38 | 49 / 48 / 47 / 54 | 0.2882 | 0.2890 |
| pls | hist | 15 | 49 | 8 | 21 / 24 / 14 / 25 | 0.2808 | 0.2816 |
| pcr | hist | 15 | 49 | 27 | 39 / 38 / 33 / 44 | 0.2808 | 0.2815 |
| pls | hist_cal | 15 | 63 | 7 | 23 / 30 / 16 / 32 | 0.2797 | 0.2805 |
| pcr | hist_cal | 15 | 63 | 41 | 54 / 52 / 47 / 58 | 0.2797 | 0.2804 |
| pls | hist_cal_ix | 15 | 75 | 8 | 37 / 31 / 17 / 52 | 0.2794 | 0.2801 |
| pcr | hist_cal_ix | 15 | 75 | 41 | 74 / 63 / 55 / 70 | 0.2794 | 0.2804 |
| pls | hist_cal_minus_history | 15 | 59 | 11 | 20 / 27 / 22 / 28 | 0.2882 | 0.2887 |
| pcr | hist_cal_minus_history | 15 | 59 | 38 | 49 / 48 / 47 / 54 | 0.2882 | 0.2890 |
| pls | hist_cal_minus_tod | 15 | 52 | 8 | 20 / 26 / 14 / 28 | 0.2793 | 0.2801 |
| pcr | hist_cal_minus_tod | 15 | 52 | 30 | 42 / 41 / 36 / 44 | 0.2793 | 0.2801 |
| pls | hist_cal_minus_close | 15 | 62 | 7 | 22 / 20 / 15 / 32 | 0.2800 | 0.2808 |
| pcr | hist_cal_minus_close | 15 | 62 | 40 | 53 / 51 / 46 / 57 | 0.2800 | 0.2806 |
| pls | hist_cal_minus_fomc | 15 | 61 | 7 | 22 / 29 / 14 / 29 | 0.2801 | 0.2808 |
| pcr | hist_cal_minus_fomc | 15 | 61 | 39 | 51 / 50 / 45 / 56 | 0.2801 | 0.2807 |
| pls | hist_cal_rawdummies | 15 | 63 | 8 | 11 / 46 / 15 / 23 | 0.2797 | 0.2807 |
| pcr | hist_cal_rawdummies | 15 | 63 | 38 | 44 / 54 / 45 / 49 | 0.2797 | 0.2802 |
| pls | main | 30 | 45 | 11 | 26 / 21 / 19 / 22 | 0.2539 | 0.2547 |
| pcr | main | 30 | 45 | 28 | 35 / 35 / 45 / 42 | 0.2539 | 0.2542 |
| pls | hist_cal | 30 | 62 | 7 | 21 / 13 / 16 / 32 | 0.2384 | 0.2393 |
| pcr | hist_cal | 30 | 62 | 40 | 53 / 52 / 44 / 57 | 0.2384 | 0.2393 |

## PCA: components needed for 80 / 90 / 99% of the feature variance (inner-fit rows, per fold)

For hist_cal_rawdummies the 0/1 columns are not divided by their std, so 'feature variance' mixes standardized columns with raw dummies.

| horizon | fold | variant | p | k_80pct | k_90pct | k_99pct |
|---|---|---|---|---|---|---|
| 5 | 1 | main | 45 | 6 | 10 | 20 |
| 5 | 1 | hist_cal | 63 | 16 | 22 | 35 |
| 5 | 2 | main | 45 | 6 | 10 | 19 |
| 5 | 2 | hist_cal | 63 | 16 | 22 | 35 |
| 5 | 3 | main | 45 | 6 | 10 | 20 |
| 5 | 3 | hist_cal | 63 | 16 | 22 | 35 |
| 5 | 4 | main | 45 | 6 | 10 | 20 |
| 5 | 4 | hist_cal | 63 | 16 | 22 | 35 |
| 15 | 1 | main | 45 | 6 | 10 | 20 |
| 15 | 1 | hist_cal | 63 | 16 | 22 | 36 |
| 15 | 1 | hist_cal_rawdummies | 63 | 8 | 13 | 34 |
| 15 | 2 | main | 45 | 6 | 10 | 20 |
| 15 | 2 | hist_cal | 63 | 16 | 22 | 35 |
| 15 | 2 | hist_cal_rawdummies | 63 | 8 | 13 | 33 |
| 15 | 3 | main | 45 | 6 | 10 | 20 |
| 15 | 3 | hist_cal | 63 | 16 | 22 | 36 |
| 15 | 3 | hist_cal_rawdummies | 63 | 8 | 13 | 33 |
| 15 | 4 | main | 45 | 6 | 10 | 20 |
| 15 | 4 | hist_cal | 63 | 16 | 22 | 36 |
| 15 | 4 | hist_cal_rawdummies | 63 | 8 | 13 | 34 |
| 30 | 1 | main | 45 | 6 | 10 | 20 |
| 30 | 1 | hist_cal | 62 | 15 | 22 | 35 |
| 30 | 2 | main | 45 | 6 | 10 | 20 |
| 30 | 2 | hist_cal | 62 | 15 | 21 | 35 |
| 30 | 3 | main | 45 | 6 | 10 | 20 |
| 30 | 3 | hist_cal | 62 | 15 | 22 | 35 |
| 30 | 4 | main | 45 | 6 | 10 | 20 |
| 30 | 4 | hist_cal | 62 | 15 | 22 | 35 |

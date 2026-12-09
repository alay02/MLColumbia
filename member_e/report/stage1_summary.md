# Member E: PLS (main) and PCR, pooled, shared 45 features

Command: `uv run python -m member_e.pipeline --model both --horizons 5 15 30 --publish`  
Run from the repo root. Total runtime 3.7 min, peak memory (max RSS) 2.96 GB, on x86_64 / Linux.  
Versions: python 3.12.3, scikit-learn 1.9.1, numpy 2.5.5, scipy 1.18.1, pandas 3.1.2.

Models pls, pcr; horizons [5, 15, 30]; folds 1, 2, 3, 4. k grids: PLS 1-30, PCR 1-45, chosen on the inner holdout (last 20% of training days). OLS = k = 45 (a PCR candidate; also shown as a reference row).

PCR grid widened from 1-30 to 1-45 because the chosen k sat at the upper edge in 7 of 12 fold-horizon cases; PLS grid unchanged.

## Usable rows (whole table, before July is dropped)

| horizon | rows | expected | match |
|---|---|---|---|
| 5 | 695,951 | 695,951 | True |
| 15 | 676,024 | 676,024 | True |
| 30 | 643,632 | 643,632 | True |

## 1. Reproduction check: baseline on its own rows

Validation rows of folds 1-4 where y_H and log_rv_H are valid after the zero-volatility rule, whether or not the 45 features are present. Must equal member_b/results/main_results.md exactly (n and RMSE to 4 decimals).

| horizon | rows | expected_rows | rmse | expected_rmse | match |
|---|---|---|---|---|---|
| 5 | 486,623 | 486,623 | 0.5759 | 0.5759 | True |
| 15 | 452,392 | 452,392 | 0.3468 | 0.3468 | True |
| 30 | 409,684 | 409,684 | 0.2914 | 0.2914 | True |

## 2. Self-check (the plan's table): main's complete-45 rows

PLS, PCR, OLS (k = 45) and the baseline on the same rows, per fold and folds 1-4 together. The baseline differs from table 1 at H = 5 and 15 because rows with a missing feature are left out. R² is against the baseline on the same rows.

### H = 5

| model | fold | n | rmse | mae | r2_vs_baseline | qlike | spearman |
|---|---|---|---|---|---|---|---|
| pls | 1-4 | 443,235 | 0.4388 | 0.3388 | 0.4078 | 0.4230 | 0.7555 |
| pcr | 1-4 | 443,235 | 0.4389 | 0.3388 | 0.4076 | 0.4236 | 0.7554 |
| ols | 1-4 | 443,235 | 0.4389 | 0.3389 | 0.4075 | 0.4237 | 0.7554 |
| baseline | 1-4 | 443,235 | 0.5702 | 0.4421 | 0.0000 | 2.0633 | 0.6428 |

Per fold:

| model | fold | n | rmse | mae | r2_vs_baseline | qlike | spearman |
|---|---|---|---|---|---|---|---|
| pls | 1 | 114,208 | 0.4222 | 0.3294 | 0.4166 | 0.4279 | 0.7559 |
| pcr | 1 | 114,208 | 0.4223 | 0.3295 | 0.4163 | 0.4284 | 0.7558 |
| ols | 1 | 114,208 | 0.4223 | 0.3295 | 0.4163 | 0.4284 | 0.7558 |
| baseline | 1 | 114,208 | 0.5528 | 0.4291 | 0.0000 | 2.5889 | 0.6362 |
| pls | 2 | 107,874 | 0.4416 | 0.3395 | 0.4025 | 0.4129 | 0.7078 |
| pcr | 2 | 107,874 | 0.4417 | 0.3395 | 0.4021 | 0.4136 | 0.7076 |
| ols | 2 | 107,874 | 0.4418 | 0.3396 | 0.4019 | 0.4133 | 0.7076 |
| baseline | 2 | 107,874 | 0.5713 | 0.4418 | 0.0000 | 2.1279 | 0.5871 |
| pls | 3 | 106,258 | 0.4357 | 0.3371 | 0.4172 | 0.4179 | 0.7544 |
| pcr | 3 | 106,258 | 0.4357 | 0.3372 | 0.4171 | 0.4180 | 0.7544 |
| ols | 3 | 106,258 | 0.4358 | 0.3372 | 0.4170 | 0.4185 | 0.7542 |
| baseline | 3 | 106,258 | 0.5707 | 0.4435 | 0.0000 | 1.8344 | 0.6338 |
| pls | 4 | 114,895 | 0.4549 | 0.3490 | 0.3963 | 0.4323 | 0.7092 |
| pcr | 4 | 114,895 | 0.4548 | 0.3490 | 0.3965 | 0.4336 | 0.7090 |
| ols | 4 | 114,895 | 0.4549 | 0.3490 | 0.3964 | 0.4336 | 0.7090 |
| baseline | 4 | 114,895 | 0.5855 | 0.4539 | 0.0000 | 1.6918 | 0.5883 |

### H = 15

| model | fold | n | rmse | mae | r2_vs_baseline | qlike | spearman |
|---|---|---|---|---|---|---|---|
| pls | 1-4 | 430,437 | 0.2948 | 0.2290 | 0.2698 | 0.2012 | 0.8545 |
| pcr | 1-4 | 430,437 | 0.2949 | 0.2290 | 0.2696 | 0.2013 | 0.8544 |
| ols | 1-4 | 430,437 | 0.2949 | 0.2290 | 0.2696 | 0.2015 | 0.8544 |
| baseline | 1-4 | 430,437 | 0.3450 | 0.2691 | 0.0000 | 0.2861 | 0.8214 |

Per fold:

| model | fold | n | rmse | mae | r2_vs_baseline | qlike | spearman |
|---|---|---|---|---|---|---|---|
| pls | 1 | 110,639 | 0.2765 | 0.2150 | 0.2777 | 0.1929 | 0.8620 |
| pcr | 1 | 110,639 | 0.2766 | 0.2151 | 0.2772 | 0.1930 | 0.8620 |
| ols | 1 | 110,639 | 0.2765 | 0.2148 | 0.2779 | 0.1931 | 0.8621 |
| baseline | 1 | 110,639 | 0.3254 | 0.2537 | 0.0000 | 0.2496 | 0.8255 |
| pls | 2 | 104,616 | 0.2995 | 0.2320 | 0.2665 | 0.2027 | 0.8147 |
| pcr | 2 | 104,616 | 0.2996 | 0.2320 | 0.2664 | 0.2025 | 0.8147 |
| ols | 2 | 104,616 | 0.2996 | 0.2320 | 0.2661 | 0.2029 | 0.8146 |
| baseline | 2 | 104,616 | 0.3497 | 0.2718 | 0.0000 | 0.3014 | 0.7746 |
| pls | 3 | 103,322 | 0.2906 | 0.2262 | 0.2688 | 0.1898 | 0.8586 |
| pcr | 3 | 103,322 | 0.2906 | 0.2262 | 0.2688 | 0.1897 | 0.8586 |
| ols | 3 | 103,322 | 0.2907 | 0.2262 | 0.2686 | 0.1900 | 0.8586 |
| baseline | 3 | 103,322 | 0.3399 | 0.2664 | 0.0000 | 0.2642 | 0.8263 |
| pls | 4 | 111,860 | 0.3113 | 0.2426 | 0.2673 | 0.2187 | 0.8159 |
| pcr | 4 | 111,860 | 0.3113 | 0.2426 | 0.2671 | 0.2191 | 0.8158 |
| ols | 4 | 111,860 | 0.3114 | 0.2426 | 0.2669 | 0.2191 | 0.8158 |
| baseline | 4 | 111,860 | 0.3637 | 0.2841 | 0.0000 | 0.3281 | 0.7761 |

### H = 30

| model | fold | n | rmse | mae | r2_vs_baseline | qlike | spearman |
|---|---|---|---|---|---|---|---|
| pls | 1-4 | 409,684 | 0.2569 | 0.1984 | 0.2227 | 0.1541 | 0.8787 |
| pcr | 1-4 | 409,684 | 0.2569 | 0.1984 | 0.2228 | 0.1541 | 0.8788 |
| ols | 1-4 | 409,684 | 0.2570 | 0.1985 | 0.2222 | 0.1542 | 0.8787 |
| baseline | 1-4 | 409,684 | 0.2914 | 0.2271 | 0.0000 | 0.1821 | 0.8708 |

Per fold:

| model | fold | n | rmse | mae | r2_vs_baseline | qlike | spearman |
|---|---|---|---|---|---|---|---|
| pls | 1 | 105,237 | 0.2382 | 0.1830 | 0.2172 | 0.1451 | 0.8882 |
| pcr | 1 | 105,237 | 0.2382 | 0.1830 | 0.2174 | 0.1450 | 0.8883 |
| ols | 1 | 105,237 | 0.2384 | 0.1831 | 0.2160 | 0.1454 | 0.8881 |
| baseline | 1 | 105,237 | 0.2692 | 0.2109 | 0.0000 | 0.1524 | 0.8783 |
| pls | 2 | 99,457 | 0.2638 | 0.2024 | 0.2245 | 0.1599 | 0.8426 |
| pcr | 2 | 99,457 | 0.2638 | 0.2024 | 0.2246 | 0.1597 | 0.8427 |
| ols | 2 | 99,457 | 0.2638 | 0.2024 | 0.2247 | 0.1597 | 0.8426 |
| baseline | 2 | 99,457 | 0.2996 | 0.2306 | 0.0000 | 0.2014 | 0.8320 |
| pls | 3 | 98,460 | 0.2510 | 0.1959 | 0.2237 | 0.1402 | 0.8850 |
| pcr | 3 | 98,460 | 0.2509 | 0.1959 | 0.2241 | 0.1402 | 0.8851 |
| ols | 3 | 98,460 | 0.2509 | 0.1959 | 0.2241 | 0.1402 | 0.8851 |
| baseline | 3 | 98,460 | 0.2848 | 0.2248 | 0.0000 | 0.1612 | 0.8776 |
| pls | 4 | 106,530 | 0.2731 | 0.2122 | 0.2245 | 0.1704 | 0.8437 |
| pcr | 4 | 106,530 | 0.2731 | 0.2122 | 0.2241 | 0.1706 | 0.8436 |
| ols | 4 | 106,530 | 0.2733 | 0.2124 | 0.2231 | 0.1708 | 0.8435 |
| baseline | 4 | 106,530 | 0.3101 | 0.2422 | 0.0000 | 0.2126 | 0.8329 |

## Sanity range: member_b pooled Ridge, 19 price features, its own rows

A rough sanity range only, not a pass/fail check.

| horizon | rows | rmse | plan_value |
|---|---|---|---|
| 5 | 443,235 | 0.4409 | 0.4410 |
| 15 | 430,437 | 0.2977 | 0.2980 |
| 30 | 409,684 | 0.2599 | 0.2600 |

## Chosen k (hyperparameter table)

| model | horizon | fold | k_grid | k | inner_rmse | inner_rmse_ols | val_rmse | train_rows | inner_fit_rows | inner_holdout_rows | search_fit_s | refit_s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pls | 5 | 1 | 1-30 | 17 | 0.4306 | 0.4306 | 0.4222 | 152,016 | 112,088 | 39,928 | 1.8962 | 1.1209 |
| pcr | 5 | 1 | 1-45 | 45 | 0.4306 | 0.4306 | 0.4223 | 152,016 | 112,088 | 39,928 | 0.3113 | 0.6900 |
| pls | 5 | 2 | 1-30 | 21 | 0.4212 | 0.4214 | 0.4416 | 266,224 | 201,979 | 64,245 | 3.1806 | 2.0104 |
| pcr | 5 | 2 | 1-45 | 37 | 0.4213 | 0.4214 | 0.4417 | 266,224 | 201,979 | 64,245 | 0.6791 | 0.7972 |
| pls | 5 | 3 | 1-30 | 19 | 0.4458 | 0.4461 | 0.4357 | 374,098 | 285,933 | 88,165 | 3.8459 | 2.2459 |
| pcr | 5 | 3 | 1-45 | 32 | 0.4459 | 0.4461 | 0.4357 | 374,098 | 285,933 | 88,165 | 0.7425 | 1.2600 |
| pls | 5 | 4 | 1-30 | 19 | 0.4364 | 0.4365 | 0.4549 | 480,356 | 368,820 | 111,536 | 5.1400 | 3.0060 |
| pcr | 5 | 4 | 1-45 | 39 | 0.4364 | 0.4365 | 0.4548 | 480,356 | 368,820 | 111,536 | 1.0214 | 1.7734 |
| pls | 15 | 1 | 1-30 | 16 | 0.2891 | 0.2896 | 0.2765 | 147,531 | 108,859 | 38,672 | 1.8955 | 0.9594 |
| pcr | 15 | 1 | 1-45 | 29 | 0.2893 | 0.2896 | 0.2766 | 147,531 | 108,859 | 38,672 | 0.3257 | 0.5993 |
| pls | 15 | 2 | 1-30 | 20 | 0.2767 | 0.2769 | 0.2995 | 258,170 | 195,958 | 62,212 | 2.7289 | 1.6605 |
| pcr | 15 | 2 | 1-45 | 33 | 0.2766 | 0.2769 | 0.2996 | 258,170 | 195,958 | 62,212 | 0.6159 | 0.8303 |
| pls | 15 | 3 | 1-30 | 19 | 0.3047 | 0.3049 | 0.2906 | 362,786 | 277,284 | 85,502 | 3.3563 | 2.4247 |
| pcr | 15 | 3 | 1-45 | 32 | 0.3048 | 0.3049 | 0.2906 | 362,786 | 277,284 | 85,502 | 0.6907 | 1.3478 |
| pls | 15 | 4 | 1-30 | 23 | 0.2911 | 0.2913 | 0.3113 | 466,108 | 357,661 | 108,447 | 5.3673 | 3.5803 |
| pcr | 15 | 4 | 1-45 | 40 | 0.2913 | 0.2913 | 0.3113 | 466,108 | 357,661 | 108,447 | 1.0124 | 2.0751 |
| pls | 30 | 1 | 1-30 | 26 | 0.2559 | 0.2562 | 0.2382 | 140,583 | 103,791 | 36,792 | 1.5678 | 1.2376 |
| pcr | 30 | 1 | 1-45 | 34 | 0.2559 | 0.2562 | 0.2382 | 140,583 | 103,791 | 36,792 | 0.3137 | 0.4440 |
| pls | 30 | 2 | 1-30 | 21 | 0.2372 | 0.2374 | 0.2638 | 245,820 | 186,670 | 59,150 | 2.6205 | 1.7116 |
| pcr | 30 | 2 | 1-45 | 33 | 0.2371 | 0.2374 | 0.2638 | 245,820 | 186,670 | 59,150 | 0.4293 | 1.0246 |
| pls | 30 | 3 | 1-30 | 19 | 0.2692 | 0.2692 | 0.2510 | 345,277 | 264,015 | 81,262 | 3.9784 | 2.6095 |
| pcr | 30 | 3 | 1-45 | 45 | 0.2692 | 0.2692 | 0.2509 | 345,277 | 264,015 | 81,262 | 0.8393 | 1.8098 |
| pls | 30 | 4 | 1-30 | 23 | 0.2510 | 0.2511 | 0.2731 | 443,737 | 340,395 | 103,342 | 5.3580 | 3.3192 |
| pcr | 30 | 4 | 1-45 | 41 | 0.2511 | 0.2511 | 0.2731 | 443,737 | 340,395 | 103,342 | 0.9667 | 2.0120 |

## Numerical checks

Max |difference| / std(y_train): the official fresh sklearn fit vs the component path, and the path at k = 45 vs OLS.

| model | horizon | fold | refit_vs_path_maxdiff | k45_vs_ols_maxdiff_holdout | k45_vs_ols_maxdiff_val |
|---|---|---|---|---|---|
| pls | 5 | 1 | 2.5e-14 | 2.9e-12 | 1.0e-11 |
| pcr | 5 | 1 | 1.0e-10 | 1.0e-10 | 1.0e-10 |
| pls | 5 | 2 | 8.0e-15 | 2.7e-12 | 8.0e-12 |
| pcr | 5 | 2 | 5.8e-13 | 5.6e-11 | 1.5e-10 |
| pls | 5 | 3 | 5.3e-15 | 1.3e-11 | 5.9e-12 |
| pcr | 5 | 3 | 1.9e-13 | 2.1e-10 | 2.1e-10 |
| pls | 5 | 4 | 1.7e-14 | 2.8e-12 | 5.1e-12 |
| pcr | 5 | 4 | 2.7e-13 | 7.2e-11 | 1.6e-10 |
| pls | 15 | 1 | 2.2e-14 | 1.8e-12 | 3.6e-12 |
| pcr | 15 | 1 | 2.1e-13 | 1.7e-11 | 9.2e-11 |
| pls | 15 | 2 | 9.4e-15 | 1.7e-12 | 5.7e-12 |
| pcr | 15 | 2 | 2.7e-13 | 9.0e-11 | 1.0e-10 |
| pls | 15 | 3 | 6.2e-15 | 6.6e-12 | 5.3e-12 |
| pcr | 15 | 3 | 3.3e-13 | 1.4e-10 | 9.5e-11 |
| pls | 15 | 4 | 1.0e-14 | 8.4e-12 | 4.1e-12 |
| pcr | 15 | 4 | 9.9e-13 | 1.5e-11 | 1.9e-11 |
| pls | 30 | 1 | 2.2e-14 | 4.8e-12 | 6.9e-12 |
| pcr | 30 | 1 | 1.8e-13 | 9.9e-11 | 1.3e-10 |
| pls | 30 | 2 | 4.9e-15 | 3.2e-12 | 1.3e-11 |
| pcr | 30 | 2 | 2.6e-13 | 4.3e-11 | 1.6e-10 |
| pls | 30 | 3 | 1.5e-14 | 1.3e-11 | 5.6e-12 |
| pcr | 30 | 3 | 1.1e-10 | 1.4e-10 | 1.1e-10 |
| pls | 30 | 4 | 9.8e-15 | 3.8e-12 | 9.6e-12 |
| pcr | 30 | 4 | 2.6e-12 | 4.4e-10 | 1.1e-10 |

## Prediction files (SHA-256)

- `member_e/results/preds/E_pls_pooled_main_H5.parquet` 6790e955aa43858148d7f8369905d59ddb699b3a19e1e20cd7c45fa769f8db3a
- `member_e/results/preds/E_pcr_pooled_main_H5.parquet` e23e2482b004517b212eccad080306c53053a33227f830caf22de58c2bab6898
- `member_e/results/preds/E_pls_pooled_main_H15.parquet` 575624414660e58f08c94cfa4266a4f783157b4807921cf2f68466179ff0e917
- `member_e/results/preds/E_pcr_pooled_main_H15.parquet` fb3aa606b004b55d506336446eb7d8cce5c5b8a4910c4a96a2807f4a74813fa6
- `member_e/results/preds/E_pls_pooled_main_H30.parquet` 23f0ecd375b0fbe0194ccd9a563564fe9dd1246db486efd8c2cdf807438301f7
- `member_e/results/preds/E_pcr_pooled_main_H30.parquet` 3e90c9f5a9db564aadab69123fcd9d6eccdeb0369e3fd441e122ecaf05cca810
- `member_e/preds/E_pls_pooled_main_H5.parquet` 6790e955aa43858148d7f8369905d59ddb699b3a19e1e20cd7c45fa769f8db3a
- `member_e/preds/E_pls_pooled_main_H15.parquet` 575624414660e58f08c94cfa4266a4f783157b4807921cf2f68466179ff0e917
- `member_e/preds/E_pls_pooled_main_H30.parquet` 23f0ecd375b0fbe0194ccd9a563564fe9dd1246db486efd8c2cdf807438301f7

Figures: `member_e/figures/pls_pcr_rmse_vs_k.png`, `member_e/figures/pls_w1_vs_p1.png`, `member_e/figures/pls_pcr_variance_explained.png`

## Log

```
uv run python -m member_e.pipeline --model both --horizons 5 15 30 --publish
models ('pls', 'pcr') | horizons [5, 15, 30] | folds ['1', '2', '3', '4'] | output /home/user/MLColumbia/member_e/results
loaded: usable rows {5: 695951, 15: 676024, 30: 643632} (match the plan); 746,460 rows before July kept; 5s, peak RSS 2.23 GB
  H=5 fold 1 PLS: k=17  inner RMSE 0.4306 (OLS 0.4306)  val RMSE 0.4222  search 1.9s refit 1.1s  refit-vs-path 2.5e-14  k45-vs-OLS 1.0e-11
  H=5 fold 1 PCR: k=45  inner RMSE 0.4306 (OLS 0.4306)  val RMSE 0.4223  search 0.3s refit 0.7s  refit-vs-path 1.0e-10  k45-vs-OLS 1.0e-10
  H=5 fold 1: 8.6s, train 152,016 rows, val 114,208, peak RSS 2.23 GB
  H=5 fold 2 PLS: k=21  inner RMSE 0.4212 (OLS 0.4214)  val RMSE 0.4416  search 3.2s refit 2.0s  refit-vs-path 8.0e-15  k45-vs-OLS 8.0e-12
  H=5 fold 2 PCR: k=37  inner RMSE 0.4213 (OLS 0.4214)  val RMSE 0.4417  search 0.7s refit 0.8s  refit-vs-path 5.8e-13  k45-vs-OLS 1.5e-10
  H=5 fold 2: 13.6s, train 266,224 rows, val 107,874, peak RSS 2.23 GB
  H=5 fold 3 PLS: k=19  inner RMSE 0.4458 (OLS 0.4461)  val RMSE 0.4357  search 3.8s refit 2.2s  refit-vs-path 5.3e-15  k45-vs-OLS 1.3e-11
  H=5 fold 3 PCR: k=32  inner RMSE 0.4459 (OLS 0.4461)  val RMSE 0.4357  search 0.7s refit 1.3s  refit-vs-path 1.9e-13  k45-vs-OLS 2.1e-10
  H=5 fold 3: 17.3s, train 374,098 rows, val 106,258, peak RSS 2.54 GB
  H=5 fold 4 PLS: k=19  inner RMSE 0.4364 (OLS 0.4365)  val RMSE 0.4549  search 5.1s refit 3.0s  refit-vs-path 1.7e-14  k45-vs-OLS 5.1e-12
  H=5 fold 4 PCR: k=39  inner RMSE 0.4364 (OLS 0.4365)  val RMSE 0.4548  search 1.0s refit 1.8s  refit-vs-path 2.7e-13  k45-vs-OLS 1.6e-10
  H=5 fold 4: 23.6s, train 480,356 rows, val 114,895, peak RSS 2.96 GB
  H=5 reproduction check: baseline on its own rows n=486,623 RMSE 0.5759 (expected 486,623 / 0.5759): ok
  H=5 sanity: member_b pooled Ridge (19 price features) RMSE 0.4409 on 443,235 rows
H=5 done in 74s
  H=15 fold 1 PLS: k=16  inner RMSE 0.2891 (OLS 0.2896)  val RMSE 0.2765  search 1.9s refit 1.0s  refit-vs-path 2.2e-14  k45-vs-OLS 3.6e-12
  H=15 fold 1 PCR: k=29  inner RMSE 0.2893 (OLS 0.2896)  val RMSE 0.2766  search 0.3s refit 0.6s  refit-vs-path 2.1e-13  k45-vs-OLS 9.2e-11
  H=15 fold 1: 8.0s, train 147,531 rows, val 110,639, peak RSS 2.96 GB
  H=15 fold 2 PLS: k=20  inner RMSE 0.2767 (OLS 0.2769)  val RMSE 0.2995  search 2.7s refit 1.7s  refit-vs-path 9.4e-15  k45-vs-OLS 5.7e-12
  H=15 fold 2 PCR: k=33  inner RMSE 0.2766 (OLS 0.2769)  val RMSE 0.2996  search 0.6s refit 0.8s  refit-vs-path 2.7e-13  k45-vs-OLS 1.0e-10
  H=15 fold 2: 12.6s, train 258,170 rows, val 104,616, peak RSS 2.96 GB
  H=15 fold 3 PLS: k=19  inner RMSE 0.3047 (OLS 0.3049)  val RMSE 0.2906  search 3.4s refit 2.4s  refit-vs-path 6.2e-15  k45-vs-OLS 6.6e-12
  H=15 fold 3 PCR: k=32  inner RMSE 0.3048 (OLS 0.3049)  val RMSE 0.2906  search 0.7s refit 1.3s  refit-vs-path 3.3e-13  k45-vs-OLS 1.4e-10
  H=15 fold 3: 15.5s, train 362,786 rows, val 103,322, peak RSS 2.96 GB
  H=15 fold 4 PLS: k=23  inner RMSE 0.2911 (OLS 0.2913)  val RMSE 0.3113  search 5.4s refit 3.6s  refit-vs-path 1.0e-14  k45-vs-OLS 8.4e-12
  H=15 fold 4 PCR: k=40  inner RMSE 0.2913 (OLS 0.2913)  val RMSE 0.3113  search 1.0s refit 2.1s  refit-vs-path 9.9e-13  k45-vs-OLS 1.9e-11
  H=15 fold 4: 23.7s, train 466,108 rows, val 111,860, peak RSS 2.96 GB
  H=15 reproduction check: baseline on its own rows n=452,392 RMSE 0.3468 (expected 452,392 / 0.3468): ok
  H=15 sanity: member_b pooled Ridge (19 price features) RMSE 0.2977 on 430,437 rows
H=15 done in 69s
  H=30 fold 1 PLS: k=26  inner RMSE 0.2559 (OLS 0.2562)  val RMSE 0.2382  search 1.6s refit 1.2s  refit-vs-path 2.2e-14  k45-vs-OLS 6.9e-12
  H=30 fold 1 PCR: k=34  inner RMSE 0.2559 (OLS 0.2562)  val RMSE 0.2382  search 0.3s refit 0.4s  refit-vs-path 1.8e-13  k45-vs-OLS 1.3e-10
  H=30 fold 1: 7.6s, train 140,583 rows, val 105,237, peak RSS 2.96 GB
  H=30 fold 2 PLS: k=21  inner RMSE 0.2372 (OLS 0.2374)  val RMSE 0.2638  search 2.6s refit 1.7s  refit-vs-path 4.9e-15  k45-vs-OLS 1.3e-11
  H=30 fold 2 PCR: k=33  inner RMSE 0.2371 (OLS 0.2374)  val RMSE 0.2638  search 0.4s refit 1.0s  refit-vs-path 2.6e-13  k45-vs-OLS 1.6e-10
  H=30 fold 2: 11.7s, train 245,820 rows, val 99,457, peak RSS 2.96 GB
  H=30 fold 3 PLS: k=19  inner RMSE 0.2692 (OLS 0.2692)  val RMSE 0.2510  search 4.0s refit 2.6s  refit-vs-path 1.5e-14  k45-vs-OLS 1.3e-11
  H=30 fold 3 PCR: k=45  inner RMSE 0.2692 (OLS 0.2692)  val RMSE 0.2509  search 0.8s refit 1.8s  refit-vs-path 1.1e-10  k45-vs-OLS 1.4e-10
  H=30 fold 3: 18.5s, train 345,277 rows, val 98,460, peak RSS 2.96 GB
  H=30 fold 4 PLS: k=23  inner RMSE 0.2510 (OLS 0.2511)  val RMSE 0.2731  search 5.4s refit 3.3s  refit-vs-path 9.8e-15  k45-vs-OLS 9.6e-12
  H=30 fold 4 PCR: k=41  inner RMSE 0.2511 (OLS 0.2511)  val RMSE 0.2731  search 1.0s refit 2.0s  refit-vs-path 2.6e-12  k45-vs-OLS 4.4e-10
  H=30 fold 4: 22.3s, train 443,737 rows, val 106,530, peak RSS 2.96 GB
  H=30 reproduction check: baseline on its own rows n=409,684 RMSE 0.2914 (expected 409,684 / 0.2914): ok
  H=30 sanity: member_b pooled Ridge (19 price features) RMSE 0.2599 on 409,684 rows
H=30 done in 69s
```

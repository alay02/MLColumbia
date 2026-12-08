# XGBoost run summary: full / main, H = 5

Features `shared45` (45 columns), rows `complete`, 40 configurations, folds 1, 2, 3, 4, protocol 0.4.
Folds: member_d/folds.py. Feature table, zero-volatility rule, baseline, metrics and prediction files: member_b (Haocheng). The report's numbers come from his comparison (plan Part 4).

## Rows (whole table)

Valid targets 790,440; with all 45 features present 698,507; after the zero-volatility rule 695,951.

## Self-check (validation months; model next to the baseline on the same rows)

| setup | variant | fold | rows | rmse | baseline_rmse | mae | baseline_mae | r2_vs_baseline | qlike | baseline_qlike | rank_corr | baseline_rank_corr |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pooled | main | 1 | 114,208 | 0.4209 | 0.5528 | 0.3286 | 0.4291 | 0.4203 | 0.4238 | 2.5889 | 0.7571 | 0.6362 |
| pooled | main | 2 | 107,874 | 0.4408 | 0.5713 | 0.3383 | 0.4418 | 0.4048 | 0.3949 | 2.1279 | 0.7141 | 0.5871 |
| pooled | main | 3 | 106,258 | 0.4318 | 0.5707 | 0.3340 | 0.4435 | 0.4275 | 0.4098 | 1.8344 | 0.7594 | 0.6338 |
| pooled | main | 4 | 114,895 | 0.4529 | 0.5855 | 0.3465 | 0.4539 | 0.4016 | 0.4121 | 1.6918 | 0.7158 | 0.5883 |
| pooled | main | 1-4 | 443,235 | 0.4368 | 0.5702 | 0.3369 | 0.4421 | 0.4131 | 0.4104 | 2.0633 | 0.7589 | 0.6428 |

## Hyperparameters chosen per fold (lowest inner-holdout RMSE)

| fold | config_id | learning_rate | max_depth | min_child_weight | subsample | colsample_bytree | reg_alpha | reg_lambda | trees | inner_rmse | train_seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 12 | 0.02703 | 3 | 2.53 | 0.6989 | 0.5082 | 6.16 | 18.58 | 407 | 0.4287 | 1.79 |
| 2 | 37 | 0.02464 | 7 | 2.315 | 0.7279 | 0.7031 | 9.006 | 5.447 | 537 | 0.4186 | 5.661 |
| 3 | 12 | 0.02703 | 3 | 2.53 | 0.6989 | 0.5082 | 6.16 | 18.58 | 1,359 | 0.4439 | 8.769 |
| 4 | 37 | 0.02464 | 7 | 2.315 | 0.7279 | 0.7031 | 9.006 | 5.447 | 380 | 0.4323 | 6.209 |

All 160 search fits are in hyperparameters_tried.csv.

## Feature importance (pooled model, share of total gain, mean over folds)

By group: price/volatility (Haocheng) 97.0%; activity (Alay) 3.0%.

| feature | group | gain_share | gain_share_min | gain_share_max | splits |
|---|---|---|---|---|---|
| log_rv_30 | price/volatility (Haocheng) | 0.599 | 0.560 | 0.646 | 1360.250 |
| log_rv_15 | price/volatility (Haocheng) | 0.163 | 0.145 | 0.179 | 956.250 |
| range_30 | price/volatility (Haocheng) | 0.116 | 0.095 | 0.141 | 1067.500 |
| range_5 | price/volatility (Haocheng) | 0.036 | 0.014 | 0.059 | 1077.750 |
| range_15 | price/volatility (Haocheng) | 0.034 | 0.013 | 0.056 | 1053.750 |
| dist_high_30 | price/volatility (Haocheng) | 0.004 | 0.002 | 0.006 | 753.750 |
| vratio_15_30 | price/volatility (Haocheng) | 0.004 | 0.001 | 0.006 | 1079.750 |
| dist_high_15 | price/volatility (Haocheng) | 0.003 | 0.002 | 0.004 | 670.500 |
| act_log_value_sum_30 | activity (Alay) | 0.002 | 0.002 | 0.003 | 990.750 |
| log_rv_5 | price/volatility (Haocheng) | 0.002 | 0.002 | 0.003 | 700.500 |
| act_log_ticks | activity (Alay) | 0.002 | 0.001 | 0.004 | 387.250 |
| act_log_ticks_mean_5 | activity (Alay) | 0.002 | 0.002 | 0.003 | 455.000 |
| act_log_volume_sum_30 | activity (Alay) | 0.002 | 0.001 | 0.004 | 1007.750 |
| act_log_value_mean_30 | activity (Alay) | 0.002 | 0.001 | 0.003 | 863.250 |
| act_log_ticks_mean_30 | activity (Alay) | 0.002 | 0.001 | 0.003 | 647.500 |

## Training time

Main result (pooled search + refits): 9.5 min of model fitting on Apple M1 Pro (10 cores, Darwin).

| Setup | Variant | Stage | Fits | Total seconds |
|---|---|---|---|---|
| pooled | main | refit | 4 | 18 |
| pooled | main | search | 160 | 549 |

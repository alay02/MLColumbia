# XGBoost run summary: full / main, H = 30

Features `shared45` (45 columns), rows `complete`, 40 configurations, folds 1, 2, 3, 4, protocol 0.4.
Folds: member_d/folds.py. Feature table, zero-volatility rule, baseline, metrics and prediction files: member_b (Haocheng). The report's numbers come from his comparison (plan Part 4).

## Rows (whole table)

Valid targets 708,295; with all 45 features present 643,632; after the zero-volatility rule 643,632.

## Self-check (validation months; model next to the baseline on the same rows)

| setup | variant | fold | rows | rmse | baseline_rmse | mae | baseline_mae | r2_vs_baseline | qlike | baseline_qlike | rank_corr | baseline_rank_corr |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pooled | main | 1 | 105,237 | 0.2380 | 0.2692 | 0.1827 | 0.2109 | 0.2187 | 0.1462 | 0.1524 | 0.8899 | 0.8783 |
| pooled | main | 2 | 99,457 | 0.2662 | 0.2996 | 0.2066 | 0.2306 | 0.2103 | 0.1529 | 0.2014 | 0.8527 | 0.8320 |
| pooled | main | 3 | 98,460 | 0.2446 | 0.2848 | 0.1897 | 0.2248 | 0.2623 | 0.1343 | 0.1612 | 0.8928 | 0.8776 |
| pooled | main | 4 | 106,530 | 0.2719 | 0.3101 | 0.2117 | 0.2422 | 0.2310 | 0.1634 | 0.2126 | 0.8529 | 0.8329 |
| pooled | main | 1-4 | 409,684 | 0.2557 | 0.2914 | 0.1977 | 0.2271 | 0.2302 | 0.1494 | 0.1821 | 0.8829 | 0.8708 |

## Hyperparameters chosen per fold (lowest inner-holdout RMSE)

| fold | config_id | learning_rate | max_depth | min_child_weight | subsample | colsample_bytree | reg_alpha | reg_lambda | trees | inner_rmse | train_seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 12 | 0.02703 | 3 | 2.53 | 0.6989 | 0.5082 | 6.16 | 18.58 | 374 | 0.2532 | 1.696 |
| 2 | 37 | 0.02464 | 7 | 2.315 | 0.7279 | 0.7031 | 9.006 | 5.447 | 772 | 0.2305 | 7.424 |
| 3 | 34 | 0.03433 | 4 | 117.4 | 0.5257 | 0.9247 | 1.195 | 1.027 | 693 | 0.2664 | 5.462 |
| 4 | 37 | 0.02464 | 7 | 2.315 | 0.7279 | 0.7031 | 9.006 | 5.447 | 340 | 0.2443 | 5.884 |

All 160 search fits are in hyperparameters_tried.csv.

## Feature importance (pooled model, share of total gain, mean over folds)

By group: price/volatility (Haocheng) 96.4%; activity (Alay) 3.6%.

| feature | group | gain_share | gain_share_min | gain_share_max | splits |
|---|---|---|---|---|---|
| log_rv_30 | price/volatility (Haocheng) | 0.673 | 0.567 | 0.822 | 1790.500 |
| log_rv_15 | price/volatility (Haocheng) | 0.145 | 0.061 | 0.180 | 1100.250 |
| range_30 | price/volatility (Haocheng) | 0.085 | 0.022 | 0.132 | 1479.000 |
| range_15 | price/volatility (Haocheng) | 0.024 | 0.011 | 0.044 | 1056.250 |
| range_5 | price/volatility (Haocheng) | 0.022 | 0.010 | 0.046 | 987.750 |
| act_log_value_sum_30 | activity (Alay) | 0.005 | 0.004 | 0.006 | 1814.000 |
| act_log_volume_sum_30 | activity (Alay) | 0.005 | 0.004 | 0.005 | 1540.500 |
| act_log_volume_mean_30 | activity (Alay) | 0.003 | 0.003 | 0.004 | 1011.250 |
| vratio_15_30 | price/volatility (Haocheng) | 0.003 | 0.002 | 0.005 | 1034.750 |
| dist_high_30 | price/volatility (Haocheng) | 0.003 | 0.002 | 0.004 | 750.250 |
| act_log_value_mean_30 | activity (Alay) | 0.003 | 0.002 | 0.005 | 1439.750 |
| dist_high_15 | price/volatility (Haocheng) | 0.003 | 0.001 | 0.004 | 591.000 |
| act_log_ticks_mean_30 | activity (Alay) | 0.002 | 0.001 | 0.004 | 1107.000 |
| act_log_ticks_sum_30 | activity (Alay) | 0.002 | 0.001 | 0.003 | 881.500 |
| act_log_ticks_mean_15 | activity (Alay) | 0.002 | 0.001 | 0.003 | 698.500 |

## Training time

Main result (pooled search + refits): 9.8 min of model fitting on Apple M1 Pro (10 cores, Darwin).

| Setup | Variant | Stage | Fits | Total seconds |
|---|---|---|---|---|
| pooled | main | refit | 4 | 16 |
| pooled | main | search | 160 | 574 |

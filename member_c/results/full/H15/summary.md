# XGBoost run summary: full / main, H = 15

Features `shared45` (45 columns), rows `complete`, 40 configurations, folds 1, 2, 3, 4, protocol 0.4.
Folds: member_d/folds.py. Feature table, zero-volatility rule, baseline, metrics and prediction files: member_b (Haocheng). The report's numbers come from his comparison (plan Part 4).

## Rows (whole table)

Valid targets 748,650; with all 45 features present 676,026; after the zero-volatility rule 676,024.

## Self-check (validation months; model next to the baseline on the same rows)

| setup | variant | fold | rows | rmse | baseline_rmse | mae | baseline_mae | r2_vs_baseline | qlike | baseline_qlike | rank_corr | baseline_rank_corr |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pooled | main | 1 | 110,639 | 0.2760 | 0.3254 | 0.2144 | 0.2537 | 0.2806 | 0.1927 | 0.2496 | 0.8629 | 0.8255 |
| pooled | main | 2 | 104,616 | 0.3051 | 0.3497 | 0.2369 | 0.2718 | 0.2392 | 0.1940 | 0.3014 | 0.8216 | 0.7746 |
| pooled | main | 3 | 103,322 | 0.2848 | 0.3399 | 0.2209 | 0.2664 | 0.2975 | 0.1832 | 0.2642 | 0.8655 | 0.8263 |
| pooled | main | 4 | 111,860 | 0.3086 | 0.3637 | 0.2402 | 0.2841 | 0.2801 | 0.2084 | 0.3281 | 0.8241 | 0.7761 |
| pooled | main | 1-4 | 430,437 | 0.2940 | 0.3450 | 0.2281 | 0.2691 | 0.2741 | 0.1948 | 0.2861 | 0.8574 | 0.8214 |

## Hyperparameters chosen per fold (lowest inner-holdout RMSE)

| fold | config_id | learning_rate | max_depth | min_child_weight | subsample | colsample_bytree | reg_alpha | reg_lambda | trees | inner_rmse | train_seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 24 | 0.03831 | 3 | 40.62 | 0.6891 | 0.4924 | 0.01396 | 0.2862 | 248 | 0.2862 | 1.261 |
| 2 | 5 | 0.04429 | 10 | 76.92 | 0.509 | 0.4981 | 0.1114 | 4.239 | 64 | 0.2717 | 2.248 |
| 3 | 34 | 0.03433 | 4 | 117.4 | 0.5257 | 0.9247 | 1.195 | 1.027 | 823 | 0.3019 | 7.23 |
| 4 | 34 | 0.03433 | 4 | 117.4 | 0.5257 | 0.9247 | 1.195 | 1.027 | 1,181 | 0.2851 | 10.43 |

All 160 search fits are in hyperparameters_tried.csv.

## Feature importance (pooled model, share of total gain, mean over folds)

By group: price/volatility (Haocheng) 96.5%; activity (Alay) 3.5%.

| feature | group | gain_share | gain_share_min | gain_share_max | splits |
|---|---|---|---|---|---|
| log_rv_30 | price/volatility (Haocheng) | 0.700 | 0.571 | 0.822 | 887.750 |
| log_rv_15 | price/volatility (Haocheng) | 0.097 | 0.061 | 0.133 | 434.750 |
| range_30 | price/volatility (Haocheng) | 0.086 | 0.025 | 0.152 | 515.250 |
| range_15 | price/volatility (Haocheng) | 0.036 | 0.027 | 0.053 | 465.500 |
| range_5 | price/volatility (Haocheng) | 0.029 | 0.021 | 0.049 | 476.250 |
| dist_high_30 | price/volatility (Haocheng) | 0.004 | 0.003 | 0.005 | 358.000 |
| act_log_value_sum_30 | activity (Alay) | 0.004 | 0.004 | 0.005 | 766.750 |
| act_log_volume_sum_30 | activity (Alay) | 0.004 | 0.003 | 0.004 | 632.000 |
| dist_high_15 | price/volatility (Haocheng) | 0.003 | 0.002 | 0.003 | 285.750 |
| act_log_value_mean_30 | activity (Alay) | 0.003 | 0.001 | 0.005 | 609.250 |
| act_log_volume_mean_30 | activity (Alay) | 0.002 | 0.002 | 0.004 | 382.750 |
| act_log_ticks_mean_30 | activity (Alay) | 0.002 | 0.002 | 0.003 | 473.000 |
| vratio_15_30 | price/volatility (Haocheng) | 0.002 | 0.001 | 0.004 | 446.000 |
| act_log_ticks_sum_30 | activity (Alay) | 0.002 | 0.001 | 0.004 | 318.750 |
| act_log_ticks_mean_15 | activity (Alay) | 0.002 | 0.001 | 0.003 | 348.500 |

## Training time

Main result (pooled search + refits): 10.8 min of model fitting on Apple M1 Pro (10 cores, Darwin).

| Setup | Variant | Stage | Fits | Total seconds |
|---|---|---|---|---|
| pooled | main | refit | 4 | 15 |
| pooled | main | search | 160 | 630 |

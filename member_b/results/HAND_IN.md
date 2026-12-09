# Member B hand-in: Ridge and Lasso (pooled, shared 45 features)

Validation folds 1 to 4 only. The July test fold has not been run.

Reproduce everything below from the repo root (about 70 seconds on a laptop):

```bash
uv run python -m member_b.hand_in
```

## 1. Prediction files

`member_b/preds/B_ridge_pooled_main_H{5,15,30}.parquet` and `member_b/preds/B_lasso_pooled_main_H{5,15,30}.parquet`, in the shared format, timestamps timezone-aware America/New_York.

## 2. Self-check

All four validation folds together, with the baseline on the same rows. By fold: `self_check.md`.

| H | Rows | Baseline RMSE | Ridge RMSE | Lasso RMSE | R² vs baseline | Baseline QLIKE | Ridge QLIKE | Lasso QLIKE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 5 | 443,235 | 0.5702 | 0.4388 | 0.4388 | 0.408 | 2.063 | 0.423 | 0.423 |
| 15 | 430,437 | 0.3450 | 0.2948 | 0.2948 | 0.270 | 0.286 | 0.201 | 0.201 |
| 30 | 409,684 | 0.2914 | 0.2569 | 0.2569 | 0.223 | 0.182 | 0.154 | 0.154 |

Ridge and Lasso agree to four decimals at every horizon. The improvement over the baseline holds in every fold: R² is 0.40 to 0.42 at H = 5, 0.27 to 0.28 at H = 15 and 0.22 to 0.23 at H = 30.

## 3. Hyperparameters

One hyperparameter each, the penalty strength alpha, chosen separately in every fold and horizon on the inner holdout (the last 20% of training days). Full table: `hyperparameters.md`.

| Model | Grid | Chosen values |
| --- | --- | --- |
| Ridge | 15 values, 1 to 1e7 (half a decade apart) | 10 to 1000; most often 316 |
| Lasso | 16 values, 3.2e-6 to 0.32 (a third of a decade apart) | 1.5e-5 to 3.2e-4; most often 6.8e-5 |

No chosen value is at the edge of its grid. Features are standardized with training-row means and standard deviations before fitting.

## 4. Finding: a handful of features carries almost all of the linear signal

Lasso sets coefficients exactly to zero, so its path shows how the error changes as features are removed. At H = 15, fold 4, inner-holdout RMSE (`lasso_sparsity.csv`, figure `figures/lasso_path_H15.png`):

| Features kept | 1 | 2 | 4 | 9 | 19 | 37 (chosen) |
| --- | --- | --- | --- | --- | --- | --- |
| Inner-holdout RMSE | 0.438 | 0.332 | 0.304 | 0.293 | 0.292 | 0.291 |

- Two features, past realized volatility over 30 and 15 minutes, already reach 0.332.
- Nine features reach 0.293, within 0.002 of the best model. They are `log_rv_30`, `log_rv_15`, `range_5`, `range_15`, `dist_high_15`, `dist_high_30`, `abs_ret_30` and two tick-count features (`act_log_ticks`, `act_log_ticks_mean_5`).
- The remaining 28 features the chosen model keeps improve the inner-holdout RMSE by about 0.002.
- The pattern is the same at H = 5 and H = 30.

Coefficients on individual features should not be read as effects. Many features are near-copies of each other (for example the 15- and 30-minute tick counts), and the model gives them large coefficients of opposite sign (`figures/coefficients_H15.png`).

Across folds, Lasso keeps 23 of the 45 features in all four folds at H = 5, 30 at H = 15 and 29 at H = 30 (`lasso_selection.csv`).

## Also in this folder

`main_results.md`: Ridge and Lasso under the three training setups (per-asset, pooled, pooled with asset identifiers and per-asset normalization) on the 19 price and volatility features only. This is the earlier analysis, not the hand-in.

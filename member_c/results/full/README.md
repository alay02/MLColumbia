# Member C (Alay): XGBoost, full run, main result

Pooled XGBoost on the shared 45 features (team plan "One Model per Person"), folds 1-4, 40 configurations
per fold and horizon, protocol 0.4. Validation folds 1-4 only; the July test fold has not been run. Run on 8 Dec 2026 with:

```bash
uv run python -m member_c.pipeline --H 15 --run-name full --publish   # likewise --H 5 and --H 30
```

Prediction files: `member_c/preds/C_xgb_pooled_main_H{5,15,30}.parquet` (shared format, `member_b.pred_io`).

## Validation RMSE over folds 1-4 (model next to the baseline on the same rows)

| H | Rows | XGBoost | Baseline (log_rv_H) | R² vs baseline | QLIKE (model / baseline) | Spearman (model / baseline) |
|---|---|---|---|---|---|---|
| 5 | 443,235 | 0.4368 | 0.5702 | 0.413 | 0.410 / 2.063 | 0.759 / 0.643 |
| 15 | 430,437 | 0.2940 | 0.3450 | 0.274 | 0.195 / 0.286 | 0.857 / 0.821 |
| 30 | 409,684 | 0.2557 | 0.2914 | 0.230 | 0.149 / 0.182 | 0.883 / 0.871 |

Per-fold numbers are in each `H*/self_check.csv`. The improvement over the baseline holds in every fold: R² is
0.40 to 0.43 at H = 5, 0.24 to 0.30 at H = 15 and 0.21 to 0.26 at H = 30. The row counts are identical to
Haocheng's Ridge and Lasso hand-in, so the models are scored on the same rows. The team's comparison on common rows
(plan Part 4) is Haocheng's.

## Hyperparameters

Seven hyperparameters, searched together in every fold and horizon: 40 random configurations (seed 4500,
configuration 0 = the protocol defaults), each scored on the inner holdout (the last 20% of training days) with
early stopping after 100 rounds without improvement (at most 5,000 trees). The best configuration is refit on all
training days of the fold with its early-stopped tree count. Full tables: `H*/hyperparameters_chosen.csv`
(per fold) and `H*/hyperparameters_tried.csv` (all 160 fits per horizon); search ranges in
`member_c/tuning_protocol.md`.

| Hyperparameter | Search range | Chosen (12 fold × horizon fits) |
|---|---|---|
| Learning rate | 0.02 to 0.2, log scale | 0.025 to 0.044 |
| Maximum depth | 3 to 10 | 3 to 10, mostly 3 to 7 |
| Number of trees | early stopping, up to 5,000 | 64 to 1,359 |
| Minimum child weight | 1 to 200, log scale | 2 to 117 |
| Row / column subsampling | 0.5 to 1.0 / 0.4 to 1.0 | see per-fold tables |
| L1 / L2 leaf regularization | 0.001 to 10 / 0.1 to 100, log scale | see per-fold tables |

Every chosen learning rate is in the low part of its range. With early stopping, a lower learning rate is traded
for more trees, so this does not by itself mean the range is too narrow.

## Finding: XGBoost beats Ridge only slightly, and the signal is close to linear

XGBoost's validation RMSE is 0.001 to 0.002 below pooled Ridge's at every horizon. Ricky's Diebold-Mariano tests
(`member_b.merge_results`, on common rows, loss differences averaged per trading day) show whether that gap is
real:

| H | RMSE XGBoost / Ridge | DM t, squared error | DM t, QLIKE |
|---|---|---|---|
| 5 | 0.4368 / 0.4388 | 4.75 | 6.39 |
| 15 | 0.2940 / 0.2948 | 0.64 | 3.79 |
| 30 | 0.2557 / 0.2569 | 1.09 | 3.32 |

Positive t means XGBoost has the lower loss; above about 2 the difference is unlikely to be noise. XGBoost is
reliably better at H = 5 and on QLIKE at every horizon, but at H = 15 and 30 its squared-error gain cannot be
told apart from noise.

The reason the gain is small: price/volatility features carry 96-97% of XGBoost's total gain at every horizon
(`log_rv_30` alone 60-70%), and the 26 trading-activity features carry 3-4%. The forecast is driven by recent
log volatility, which a linear model already captures well. The trees add a little, most visibly in QLIKE and at
the shortest horizon.

## Differences from the plan

None. Data, target, the 45 features, rows (complete rows, zero-volatility rows dropped), folds
(`member_d/folds.py`), baseline (`log_rv_H`), metrics (`member_b.metrics`) and prediction format
(`member_b.pred_io.save_predictions`) are the plan's. The choices the plan leaves to each member are the tuning
method above and the fixed settings in `member_c/tuning_protocol.md` (squared-error objective, `hist` tree method).
No optional extras (per-asset models, time-of-day features, rows with missing features) are part of this hand-in.

## Running time

Model fitting (40-configuration search + refit, 4 folds) on an Apple M1 Pro, 10 cores: 9.5 min (H5),
10.8 min (H15), 9.8 min (H30); about 31 min for all three horizons.

## Files per horizon (`H5/`, `H15/`, `H30/`)

| File | Contents |
|---|---|
| `summary.md` | Everything below in one readable page |
| `self_check.csv` | Rows, RMSE, MAE, R² vs baseline, QLIKE, Spearman per fold and over folds 1-4 |
| `hyperparameters_tried.csv` | All 160 search fits (40 configurations x 4 folds) with their inner-holdout RMSE |
| `hyperparameters_chosen.csv` | The configuration chosen per fold and its tree count |
| `feature_importance.csv` | Share of total gain per feature, mean (and min/max) over folds |
| `run_log.csv` | Every fit: settings, trees, rows, RMSE, seconds |
| `fingerprint.json` | What the fits depend on (data hash, features, protocol, XGBoost version) |

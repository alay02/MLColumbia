# Member C (Alay): XGBoost, full run, main result

Pooled XGBoost on the shared 45 features (team plan "One Model per Person"), folds 1-4, 40 configurations
per fold and horizon, protocol 0.4. Run on 8 Dec 2026 with:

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

Per-fold numbers are in each `H*/self_check.csv`. The team's comparison on common rows (plan Part 4) is
Haocheng's.

## Finding

Price/volatility features carry 96-97% of the total gain at every horizon (`log_rv_30` alone 60-70%); the 26
trading-activity features carry 3-4%. XGBoost lands within about 0.002 RMSE of pooled Ridge, so the signal
is close to linear in recent log volatility.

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

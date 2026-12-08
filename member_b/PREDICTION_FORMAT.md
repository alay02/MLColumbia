# Prediction file format

Every model on the team writes its forecasts in this one format, so the results can be merged into a single table and scored with the same metric functions.

## Columns

One row per forecast.

| Column | Type | Meaning |
| --- | --- | --- |
| `asset` | string | Ticker, for example `TSLA` |
| `timestamp` | datetime, minute resolution, timezone-aware `America/New_York` | The minute t at which the forecast is made. It must match the base table's timestamp exactly. A timestamp without a timezone is rejected. |
| `horizon` | integer | 5, 15 or 30 |
| `fold` | string | `1`, `2`, `3`, `4` for validation folds, `test` for July, `loao` for leave-one-asset-out |
| `model` | string | Lowercase name: `baseline`, `ridge`, `lasso`, `xgb`, `rf`, `mlp`, `pcr`, `pls` |
| `setup` | string | `per_asset`, `pooled`, `pooled_id_norm`, or `none` for the baseline |
| `variant` | string | `main` for the standard run. Experiments use their own label, for example `trade_only` or `windows_short`. |
| `y_pred` | float | Regression: the forecast of y = log(RV + eps). Classification: the predicted probability of the top-decile class. |

## Rules

- **Predictions only.** Do not include the true target. Scoring joins on the base table, so everyone is scored against the same targets.
- **Log scale for regression.** `y_pred` is the forecast of log(RV + eps), not of RV.
- **Out-of-sample rows only.** A file holds forecasts for validation or test rows, never for rows the model was trained on.
- **One forecast per key.** The combination of the first seven columns must be unique.
- **No missing values.** Leave out rows the model cannot predict instead of writing NaN.

## Files

- One file per (model, setup, variant, horizon), holding all folds.
- Name: `{member}_{model}_{setup}_{variant}_H{horizon}.parquet`, for example `B_lasso_pooled_main_H15.parquet`.
- Parquet is preferred. Gzip-compressed CSV with the same columns (`.csv.gz`) is accepted.
- Put files in the shared `preds/` folder.

## Helper code

`pred_io.py` does the checking and writing:

```python
from member_b.pred_io import save_predictions, load_predictions

save_predictions(df, "outputs/preds", member="C")   # validates, then writes one file per group
all_preds = load_predictions("outputs/preds")       # loads and validates every file
```

`save_predictions` raises an error if a column is missing, a value is NaN, a key is duplicated, the timestamp has no timezone, or `fold`, `setup` or `horizon` holds a value not listed above.

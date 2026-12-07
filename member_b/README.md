# Role B: price and volatility features, Ridge and Lasso

## Run

From this folder (`member_b/`); the modules import each other by plain name:

```bash
python check_features.py                 # look-ahead and definition checks
python folds.py                          # fold dates, gap check, assets without enough data
python run_role_b.py                     # all 17 assets, H=15, three setups, about 2 minutes
python run_role_b.py --horizons 5 15 30  # all three horizons
python merge_results.py                  # build outputs/main_results.csv and .md
```

Needs pandas, numpy, scipy, scikit-learn and matplotlib. Install `pyarrow` to write Parquet; without it, prediction files are written as `.csv.gz`.

Data and targets are read from Brant's base table, `../data/trade_data.csv.gz` (download it as described in `data/README.md`; change the path with `--base PATH`). `--standin-data` rebuilds them from the raw CSV files in `../intraday/` instead.

Outputs are written to `outputs/`, which is not committed. The latest validation results on the base table (H = 5, 15, 30; provisional: draft folds, stand-in metrics) are in `results/main_results.md`.

Known mismatch: prediction files written here use New York time **without** a timezone, while `member_c/predictions.py` requires timezone-aware timestamps. To be aligned.

## Files

| File | What it is | Status |
| --- | --- | --- |
| `features_price_vol.py` | The price and volatility features | Final interface; windows may change |
| `linear_models.py` | Ridge and Lasso under the three training setups | Works; uses draft folds and stand-in normalization |
| `pred_io.py`, `PREDICTION_FORMAT.md` | Shared prediction file format | Send to the team |
| `merge_results.py` | Merges prediction files into the main results table | Works; uses stand-in metrics |
| `plots.py` | Regularization-path and coefficient plots | Works |
| `check_features.py` | Checks that features use no future data | Works |
| `report_concepts.md` | Draft report text for B's concepts | Draft |
| `base_table.py` | Loads Brant's base table | Works |
| `folds.py` | Proposed shared fold splitter, inner-holdout rule and minimum-data rule | Draft for Ben to review |
| `standins.py` | Temporary loader, targets, normalization, metrics, baseline | Replace piece by piece |

## What to swap when shared pieces arrive

| Stand-in in `standins.py` | Replace with | Used in |
| --- | --- | --- |
| `load_trades`, `load_all`, `add_targets` | Member A's base table: **done**, see `base_table.py` | `run_role_b.py` |
| `fit_asset_stats`, `apply_asset_norm` | Member D's normalization tool | `linear_models.py` |
| `regression_metrics` | Member E's metric functions | `merge_results.py` |
| `baseline_log_rv` | Member E's baseline prediction files | `run_role_b.py` |

When other members' feature columns are in the base table, pass the longer feature list to `linear_models.run_setup`.

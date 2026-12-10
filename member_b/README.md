# Role B: price and volatility features, Ridge and Lasso

## Run

From the **repo root**; modules import each other as `member_b.<module>`:

```bash
python -m member_b.check_features                 # look-ahead and definition checks
python -m member_b.feature_table                  # build the shared 45-feature table, print usable rows
python -m member_b.run_role_b                     # all 17 assets, H=15, three setups, 19 features
python -m member_b.run_role_b --horizons 5 15 30  # all three horizons
python -m member_b.run_role_b --horizons 5 15 30 --features all --setups pooled   # shared 45 features
python -m member_b.merge_results                  # build member_b/outputs/main_results.csv and .md
python -m member_b.hand_in                        # Member B's hand-in: prediction files and tables (see results/HAND_IN.md)
python -m member_b.compare                        # compare every member's validation forecasts on the common rows
python -m member_b.compare --test                 # the same for the July test forecasts in final_test/preds
python -m member_b.loao                           # leave-one-asset-out test for pooled Ridge
```

Needs pandas, numpy, scipy, scikit-learn and matplotlib. Prediction files are Parquet when `pyarrow` is installed, otherwise `.csv.gz`.

Data and targets are read from Brant's base table, `data/trade_data.csv.gz` (see `data/README.md`; change the path with `--base PATH`).

Outputs are written to `member_b/outputs/`, which is not committed. The July test fold runs only with `--include-test`. The team's July test was run once for all models with `final_test/run_test_fold.py` (see `final_test/README.md`).

## Shared pieces for the team

```python
from member_b.feature_table import FEATURES, load_feature_table   # the 45 inputs and the table
from member_b.base_table import drop_zero_volatility              # already applied by load_feature_table
from member_b.metrics import baseline_log_rv, regression_metrics  # proposed; Ricky to confirm
from member_b.pred_io import save_predictions, load_predictions   # prediction file format
from member_d.folds import folds                                  # Ben's splitter

df = load_feature_table()
rows = df.dropna(subset=FEATURES + ["y_15"]).reset_index(drop=True)   # rows to use for H = 15
for fold, train_mask, val_mask in folds(rows["timestamp"]):
    ...
```

Usable rows (all 45 features and the target present, zero-volatility rows left out): 695,951 at H = 5, 676,024 at H = 15, 643,632 at H = 30. The activity features remove no rows beyond those the price and volatility features already remove.

Timestamps are timezone-aware `America/New_York` everywhere. `save_predictions` and `load_predictions` raise an error when the timezone is missing.

## Files

| File | What it is | Status |
| --- | --- | --- |
| `feature_table.py` | The shared 45-feature table: 19 price and volatility features plus Alay's 26 activity features | Works |
| `features_price_vol.py` | The price and volatility features | Final interface |
| `base_table.py` | Loads the columns Role B needs from Brant's base table; `drop_zero_volatility` leaves out rows where the next or previous H minutes have zero volatility | Works |
| `metrics.py` | Baseline (log RV of the previous H minutes) and the metrics: MAE, RMSE, R2 against the baseline, QLIKE, rank correlation | Proposed; Ricky to confirm |
| `pred_io.py`, `PREDICTION_FORMAT.md` | Shared prediction file format | Works |
| `linear_models.py` | Ridge and Lasso under the three training setups | Works; stand-in normalization |
| `compare.py` | Part 4: scores every member's prediction files on the common rows; tables and figures in `comparison/` (validation) and `comparison_test/` (July) | Works |
| `loao.py` | Leave-one-asset-out test for pooled Ridge; tables in `results/loao_summary.csv` and `results/loao_by_asset.csv` | Works |
| `hand_in.py` | Member B's hand-in in one command: pooled Ridge and Lasso on the 45 features, prediction files in `preds/`, tables and figures in `results/` | Works |
| `run_role_b.py` | Runs Ridge and Lasso end to end | Works |
| `merge_results.py` | Merges prediction files into the main results table | Works |
| `plots.py` | Regularization-path and coefficient plots | Works |
| `check_features.py` | Checks that features use no future data | Works |
| `report_concepts.md` | Draft report text for B's concepts | Draft |
| `standins.py` | Temporary raw-file loader and per-asset normalization | Replace when Ben's tool arrives |

## Still a stand-in

`fit_asset_stats` and `apply_asset_norm` in `standins.py` (per-asset normalization for `pooled_id_norm`), until Ben's normalization tool is in the repo.

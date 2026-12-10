# Intraday volatility forecasting (Team VolCast)

We forecast the log realized volatility of the next 5, 15 and 30 minutes for 17 U.S. stocks, from
one-minute trade data (January to August 2021). Each of the five team members built one type of model
on the same 45 features, the same folds and the same rows. One script scores all of them.

## Results

Validation months (March to June 2021, folds 1 to 4 together; 443,235 / 430,437 / 409,684 rows at 5 / 15 / 30 minutes):

| Model | Owner | RMSE 5 min | RMSE 15 min | RMSE 30 min | R2 5 min | R2 15 min | R2 30 min |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline |  | 0.5702 | 0.3450 | 0.2914 | -- | -- | -- |
| Ridge | Haocheng | 0.4388 | 0.2948 | 0.2569 | 0.408 | 0.270 | 0.223 |
| Lasso | Haocheng | 0.4388 | 0.2948 | 0.2569 | 0.408 | 0.270 | 0.223 |
| PLS | Ricky | 0.4388 | 0.2948 | 0.2569 | 0.408 | 0.270 | 0.223 |
| Random forest | Brant | 0.4383 | 0.2947 | 0.2571 | 0.409 | 0.271 | 0.221 |
| XGBoost | Alay | **0.4368** | 0.2940 | 0.2557 | 0.413 | 0.274 | 0.230 |
| MLP | Ben | 0.4404 | **0.2931** | **0.2551** | 0.403 | 0.278 | 0.234 |

July test month (run once, after all models were final; 83,374 / 81,209 / 77,437 rows):

| Model | Owner | RMSE 5 min | RMSE 15 min | RMSE 30 min | R2 5 min | R2 15 min | R2 30 min |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline |  | 0.5836 | 0.3475 | 0.2875 | -- | -- | -- |
| Ridge | Haocheng | 0.4455 | 0.2930 | 0.2508 | 0.417 | 0.289 | 0.239 |
| Lasso | Haocheng | 0.4455 | 0.2929 | 0.2507 | 0.417 | 0.289 | 0.239 |
| PLS | Ricky | 0.4455 | 0.2928 | 0.2507 | 0.417 | 0.290 | 0.240 |
| Random forest | Brant | 0.4421 | 0.2873 | 0.2432 | 0.426 | 0.316 | 0.285 |
| XGBoost | Alay | 0.4410 | 0.2857 | 0.2423 | 0.429 | 0.324 | 0.289 |
| MLP | Ben | **0.4400** | **0.2839** | **0.2391** | 0.432 | 0.332 | 0.308 |

RMSE is on the log scale. R2 is the out-of-sample R2 against the baseline, which forecasts the volatility
of the previous H minutes. The best fitted model in each column is in bold.

What we found:

- Every model beats the baseline by a wide margin, on the validation months and again on the July test.
- Ridge, Lasso and PLS give the same results.
- On the validation months the nonlinear models are within 0.002 RMSE of the linear ones. In July all three
  are ahead of Ridge: the MLP by 0.0056 to 0.0117 in RMSE, XGBoost by 0.0046 to 0.0085 and the random forest
  by 0.0034 to 0.0076. Month by month the gap changes a lot, and in April it went the other way at 15 and 30
  minutes (`final_test/results/ridge_vs_others_by_month.csv`).
- A PLS variant with extra features (the previous day's volatility, time of day) lowers the validation RMSE
  by 0.007 to 0.020, which is more than any change of model class did (`member_e/`).
- A separate Ridge model for each stock is better than one pooled model, and a pooled Ridge loses accuracy
  on a stock it has not seen (`member_b/results/`).

## Repository layout

| Folder | Owner | What is in it |
| --- | --- | --- |
| `data/` | Brant | Notes on the cleaned base table. The data file itself is attached to the GitHub release `data-v1`. |
| `member_a/` | Brant | Random forest. |
| `member_b/` | Haocheng | The 19 price and volatility features, the shared 45-feature table, the baseline and the metrics, the prediction file format, Ridge and Lasso, the comparison of all models (`compare.py`) and the leave-one-asset-out test (`loao.py`). |
| `member_c/` | Alay | The 26 trading-activity features, the base table loader, XGBoost. |
| `member_d/` | Ben | The fold splitter (`folds.py`) that every model uses, per-stock normalization, the neural network (MLP). |
| `member_e/` | Ricky | PLS and PCR, the review of the metrics, exploratory analysis, a PLS variant with extra features. |
| `final_test/` | Haocheng | The July test for all models, run from each member's own modelling code. |

Every member folder has a note that describes its results and how to reproduce them:
`member_a/HAND_IN.md`, `member_b/results/HAND_IN.md`, `member_c/HANDOFF.md` and
`member_c/results/full/README.md`, `member_d/hand_in.py` (docstring) and `member_d/results/`,
`member_e/HAND_IN.md`, `final_test/README.md`.

## Setup

Python 3.12 and [uv](https://docs.astral.sh/uv/). Run everything from the repo root.

```bash
uv sync --locked
gh release download data-v1 --repo alay02/MLColumbia --dir data   # data/trade_data.csv.gz, 103 MB
```

On macOS, XGBoost needs the OpenMP runtime: `brew install libomp`.

## Reproduce the results

### 1. Each model on the validation folds

Each command chooses the hyperparameters, refits, and writes the model's prediction files to its
`preds/` folder. Times are for a laptop.

| Model | Command | Time |
| --- | --- | --- |
| Ridge, Lasso | `uv run python -m member_b.hand_in` | 1 to 3 min |
| PLS (and PCR) | `uv run python -m member_e.pipeline --model both --horizons 5 15 30 --publish` | 4 min |
| XGBoost | `uv run python -m member_c.pipeline --H 15 --run-name full --publish` (also `--H 5`, `--H 30`) | 30 min |
| MLP | `uv run python -m member_d.hand_in` | 45 min |
| Random forest | `uv run python -m member_a.run_random_forest --data data/trade_data.csv.gz --jobs 8` | 65 min |

### 2. The comparison on common rows

```bash
uv run python -m member_b.compare
```

Reads every `member_*/preds/*_pooled_main_H*.parquet` file, keeps the rows for which every model has a
forecast, and writes the tables and figures to `member_b/comparison/`: all metrics by horizon, and
RMSE by fold, stock, time of day and volatility group, Diebold-Mariano tests between every pair of
models, and the correlation between the models' errors.

### 3. The July test

```bash
uv run python -m final_test.run_test_fold --fold test    # about 80 minutes, most of it XGBoost, the network and the forest
uv run python -m member_b.compare --test                 # writes member_b/comparison_test/
```

See `final_test/README.md`. July was predicted once for each model, after every model was final.

### 4. Extra experiments

```bash
uv run python -m member_b.loao                                   # leave-one-asset-out, pooled Ridge
uv run python -m member_b.run_role_b --horizons 5 15 30          # Ridge and Lasso under three training setups
uv run python -m member_e.pipeline --stage2                      # PLS with extra features
```

### Checks

```bash
uv run python -m member_b.check_features            # the price and volatility features use no future data
uv run python -m member_c.check_activity_features   # the same for the activity features
uv run python -m member_d.folds                     # the folds do not overlap and leave a gap of more than H minutes
uv run python -m member_a.verify_hand_in --data data/trade_data.csv.gz
uv run --with pytest pytest member_e/test_pipeline.py
```

## What makes the comparison fair

- **Same inputs.** Every model uses the 45 columns in `member_b.feature_table.FEATURES`. Every feature
  at minute t uses only bars up to and including minute t.
- **Same target and rows.** The target is log(RV + 1e-6) over the next H minutes. A row is used when all
  45 features and the target are present. Rows where the next or the previous H minutes have exactly
  zero volatility are left out.
- **Same folds.** `member_d/folds.py`: expanding windows, validation months March, April, May and June,
  test month July. Rows are never split at random.
- **Hyperparameters.** Chosen on the last 20% of each fold's training days, never on the validation
  or test month.
- **Same scoring.** Members hand in prediction files in one format (`member_b/PREDICTION_FORMAT.md`).
  One script scores all files with `member_b/metrics.py`, on the rows that every model predicted.

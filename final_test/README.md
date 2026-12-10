# Final test on July

The July test month was run once, on 10 December 2026, after all five members had handed in their final
models. This folder holds the script, the checks, the July forecasts and the settings each model chose.

## What was done

1. **One script, each member's own code.** `run_test_fold.py` has one small adapter per model. Each adapter
   imports the modelling functions from the member's own folder (`member_a` to `member_e`) and calls them on
   the test fold. Nothing in the members' folders was changed.
2. **Same rules as the validation folds.** Training rows are all usable rows before 1 July 2021. Each model
   chooses its hyperparameters on the inner holdout (the last 20% of the training days), with the same search
   grid as in its hand-in, and is then refitted on all training days. July is only predicted, never used for a
   choice.
3. **Replay check before July.** The same script was first run on fold 1 and compared with the forecasts each
   member had handed in (table below). July was run for a model only after its replay matched.
4. **Scoring.** `python -m member_b.compare --test` scores the July files with the same functions as the
   validation comparison and writes `member_b/comparison_test/`.
5. **Checks.** `python -m final_test.check` confirms that the test fold trains before 1 July, that every file
   holds July rows only, that all models predicted exactly the same rows, and that RMSE and R2 recomputed from
   the files match the comparison table.

No model, feature or setting was changed after the July numbers were seen.

## Replay check (fold 1)

| Model | Horizon | Rows (refit / hand-in / matched) | RMSE refit | RMSE hand-in | Largest difference in one forecast |
| --- | ---: | --- | ---: | ---: | ---: |
| Ridge | 15 | 110,639 / 110,639 / 110,639 | 0.276341 | 0.276341 | 0.0e+00 |
| Lasso | 15 | 110,639 / 110,639 / 110,639 | 0.276347 | 0.276347 | 0.0e+00 |
| PLS | 15 | 110,639 / 110,639 / 110,639 | 0.276528 | 0.276528 | 5.9e-14 |
| XGBoost | 15 | 110,639 / 110,639 / 110,639 | 0.275969 | 0.275969 | 0.0e+00 |
| MLP | 15 | 110,639 / 110,639 / 110,639 | 0.273548 | 0.273548 | 2.2e-15 |
| Random forest | 30 | 105,237 / 105,237 / 105,237 | 0.238192 | 0.238191 | 2.7e-03 |

Ridge, Lasso, PLS, XGBoost and the MLP are reproduced exactly (differences at the level of floating-point
rounding). The random forest is fitted with 8 threads and is not bit-for-bit repeatable; its forecasts differ
by at most 0.003 and its RMSE in the sixth decimal.

## July results

83,374 / 81,209 / 77,437 rows at 5 / 15 / 30 minutes, 21 trading days.

| Model | Owner | RMSE 5 min | RMSE 15 min | RMSE 30 min | R2 5 min | R2 15 min | R2 30 min |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline |  | 0.5836 | 0.3475 | 0.2875 | -- | -- | -- |
| Ridge | Haocheng | 0.4455 | 0.2930 | 0.2508 | 0.417 | 0.289 | 0.239 |
| Lasso | Haocheng | 0.4455 | 0.2929 | 0.2507 | 0.417 | 0.289 | 0.239 |
| PLS | Ricky | 0.4455 | 0.2928 | 0.2507 | 0.417 | 0.290 | 0.240 |
| Random forest | Brant | 0.4421 | 0.2873 | 0.2432 | 0.426 | 0.316 | 0.285 |
| XGBoost | Alay | 0.4410 | 0.2857 | 0.2423 | 0.429 | 0.324 | 0.289 |
| MLP | Ben | **0.4400** | **0.2839** | **0.2391** | 0.432 | 0.332 | 0.308 |

R2 is the out-of-sample R2 against the baseline (the volatility of the previous H minutes), on the same rows.
The full tables (intervals, QLIKE, rank correlation, Diebold-Mariano tests, results by stock and by time of
day) are in `member_b/comparison_test/`.

July has 21 trading days and about a fifth of the validation rows. The data of several stocks end during
July, so the last week has only five or six stocks. All models beat the baseline again and the three linear
models agree again. All three nonlinear models are ahead of Ridge, by more than on the validation months:
the MLP by 0.0056 to 0.0117 in RMSE, XGBoost by 0.0046 to 0.0085 and the random forest by 0.0034 to 0.0076.
`by_month.py` puts July next to the four validation months: the gap between Ridge and the nonlinear models
changes from month to month, and in April it went the other way at 15 and 30 minutes. In July XGBoost has the
lower squared error on every one of the 21 days at every horizon, the MLP on 21, 18 and 21 days and the random
forest on 20, 21 and 20 days.

## Settings chosen for the test fold

| Model | Horizon | Chosen on the inner holdout | Seconds |
| --- | ---: | --- | ---: |
| Ridge | 5 | alpha 10 | 5 |
| Ridge | 15 | alpha 3.16 | 5 |
| Ridge | 30 | alpha 100 | 5 |
| Lasso | 5 | alpha 3.16e-06, features_kept 43 | 8 |
| Lasso | 15 | alpha 1.47e-05, features_kept 40 | 7 |
| Lasso | 30 | alpha 6.81e-05, features_kept 33 | 6 |
| PLS | 5 | k 30 | 15 |
| PLS | 15 | k 22 | 11 |
| PLS | 30 | k 22 | 11 |
| XGBoost | 5 | trees 1381, max_depth 3, learning_rate 0.027 | 512 |
| XGBoost | 15 | trees 1010, max_depth 3, learning_rate 0.0443 | 438 |
| XGBoost | 30 | trees 1501, max_depth 3, learning_rate 0.027 | 384 |
| MLP | 5 | hidden (128,), lr 0.003, alpha 0.0001, epochs 7 | 253 |
| MLP | 15 | hidden (128,), lr 0.001, alpha 1e-05, epochs 6 | 326 |
| MLP | 30 | hidden (128,), lr 0.003, alpha 1e-05, epochs 16 | 332 |
| Random forest | 5 | min_samples_leaf 50, max_features 0.33, max_depth 12 | 791 |
| Random forest | 15 | min_samples_leaf 100, max_features 0.33, max_depth 12 | 761 |
| Random forest | 30 | min_samples_leaf 100, max_features 0.33, max_depth 12 | 706 |

The full record is in `results/hyperparameters_test.csv`.

## How to run it again

From the repository root, with the base table in `data/` (see `data/README.md`):

```bash
uv run python -m final_test.run_test_fold --fold 1            # replay check against the hand-ins
uv run python -m final_test.run_test_fold --fold test         # fit on January-June, predict July
uv run python -m member_b.compare --test                      # score the July files
uv run python -m final_test.check                             # checks
uv run python -m final_test.by_month                          # Ridge against the other models, month by month
```

`--models` and `--horizons` restrict a run, for example `--models ridge lasso --horizons 15`. A model and
horizon that already has a July file is skipped. On an 8-core laptop the July run took about 80 minutes: seconds
for the linear models and PLS, 22 minutes for XGBoost, 15 for the MLP and 38 for the random forest.

## Files

| File | What it is |
| --- | --- |
| `run_test_fold.py` | Fits each model on a fold with the member's own code; writes July forecasts or the replay check |
| `check.py` | The checks listed above |
| `by_month.py` | Ridge against every other model in each of the five out-of-sample months (March to June validation, July test): gap in RMSE, days won, and a split of the gap into a per-stock level part and the rest |
| `preds/` | July forecasts, one file per model and horizon, in the shared prediction format |
| `results/replay_check.csv` | Replay of fold 1 against the hand-in files |
| `results/hyperparameters_test.csv` | Setting chosen by each model on the inner holdout of the test fold, and run time |
| `results/ridge_vs_others_by_month.csv` | Output of `by_month.py` |

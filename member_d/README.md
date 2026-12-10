# Member D hand-in: pooled MLP (shared 45 features)

This folder also holds the shared fold splitter (`folds.py`) and the per-stock normalization tool
(`normalize.py`). This note covers the MLP.

The numbers below are for validation folds 1 to 4. `hand_in.py` leaves July out unless you pass
`--include-test`. The July test was run once by `final_test/run_test_fold.py`, which calls
`member_d.hand_in` (see the last section).

Reproduce everything below from the repo root (about 37 minutes on a laptop, all three horizons plus
the seed-noise check):

```bash
uv run python -m member_d.hand_in
```

For a quick check (2 settings, folds 1 and 2, H = 15; writes to `member_d/outputs/smoke/` only):

```bash
uv run python -m member_d.hand_in --smoke
```

A run saves each finished fold to `member_d/outputs/full/parts/` and picks up from there if it is
interrupted. Delete that folder to rerun from scratch.

## 1. Prediction files

`member_d/preds/D_mlp_pooled_main_H{5,15,30}.parquet`, in the shared format (`member_b.pred_io`).
Same rows as the Ridge, Lasso, PLS and XGBoost hand-ins: 443,235, 430,437 and 409,684.

## 2. Self-check

All four validation folds together, with the baseline on the same rows. By fold and with MAE:
`results/self_check.md`.

| H | Rows | Baseline RMSE | MLP RMSE | R² vs baseline | Baseline QLIKE | MLP QLIKE | Spearman (MLP / baseline) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 5 | 443,235 | 0.5702 | 0.4404 | 0.403 | 2.063 | 0.418 | 0.757 / 0.643 |
| 15 | 430,437 | 0.3450 | 0.2931 | 0.278 | 0.286 | 0.195 | 0.858 / 0.821 |
| 30 | 409,684 | 0.2914 | 0.2551 | 0.234 | 0.182 | 0.149 | 0.882 / 0.871 |

The MLP beats the baseline in every fold at every horizon. R² against the baseline is 0.39 to 0.42
at H = 5, 0.25 to 0.29 at H = 15 and 0.20 to 0.26 at H = 30.

Spearman here is computed over all rows at once. The team report computes it within each stock and
averages, so its values are lower (for example 0.606 at H = 5).

## 3. Model and hyperparameters

The model is scikit-learn's `MLPRegressor`: ReLU activations, the Adam optimizer, batches of 1,024
rows and seed 42. Inputs and the target are standardized with the means and standard deviations of
the training rows of each fold.

Training runs one pass over the data (epoch) at a time. After each pass the model is scored on the
inner holdout (the last 20% of training days, `member_d.folds.inner_holdout_days`). Training stops
when the holdout RMSE has not improved for 5 passes, with at most 60 passes. The setting with the
lowest holdout RMSE is then refit on all training days for its best number of passes.

The grid has 40 settings, chosen separately for every fold and horizon:

| Hyperparameter | Values |
| --- | --- |
| Hidden layers | (64), (128), (64, 32), (128, 64), (256, 128) |
| Learning rate | 0.001, 0.003 |
| Weight decay (`alpha`) | 0.00001, 0.0001, 0.001, 0.01 |

Chosen settings, holdout RMSE and the gap to the runner-up: `results/hyperparameters.md`. Every
setting's score: `results/search_log.csv`.

The chosen layout changes from fold to fold: (256, 128) in 4 of the 12 fold-horizon cases, (64) in
4, (64, 32) in 3 and (128) in 1. The chosen weight decay is at the end of its grid in 5 of 12 cases,
2 at the low end and 3 at the high end, so it does not point one way.

## 4. Finding: the choice of setting barely matters

- **The best and second-best settings are almost tied.** Their holdout RMSE differs by at most
  0.00035 in every fold and horizon.
- **That gap is smaller than the seed noise.** Refitting the chosen setting with seeds 42 to 46 at
  H = 15 (`results/seed_noise.md`) changes the validation RMSE by a standard deviation of 0.001 to
  0.004 within single folds. Over folds 1 to 4 together the five seeds give 0.2928 to 0.2961
  (standard deviation 0.0013). Seed 42, the hand-in, gives 0.2931.
- **Larger networks stop almost at once.** When (256, 128) was chosen, its best holdout score came
  after 1 or 2 passes. The single-layer (64) networks needed 19 to 37 passes. After that, more
  training fits noise in the training days (`results/figures/learning_curves.png`).

So the accuracy comes from the 45 features, not the tuning. This agrees with the linear models
scoring almost the same.

## 5. July test

`final_test/run_test_fold.py` reran `member_d.hand_in` on the test fold: training on January to June,
the same 40-setting search on the inner holdout, then a refit. A replay of fold 1 at H = 15 matched
this hand-in exactly (`final_test/results/replay_check.csv`). For July it chose one hidden layer of
128 units at every horizon (`final_test/results/hyperparameters_test.csv`). July RMSE: 0.4400,
0.2839 and 0.2391. The MLP code was not changed after the July numbers were seen.

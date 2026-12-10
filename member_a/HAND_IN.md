# Member A hand-in: pooled Random Forest, shared 45 features

## Protocol and reproducibility

Run from the repository root with the unchanged team environment:

```sh
uv sync --locked
uv run python -m member_a.verify_hand_in --data data/trade_data.csv.gz
```

For retraining, preserve the published outputs and start with fresh results/cache directories as described in `README.md`, then run `uv run python -m member_a.run_random_forest --data data/trade_data.csv.gz --jobs 8`. The published files passed the raw-data verifier and all four protocol tests.

Imports the root `member_b.feature_table` loader and exact `FEATURES` list (19 price/volatility + 26 trading-activity columns), `member_d.folds`, and `member_b.pred_io`. Targets and zero-volatility eligibility come from the shared loader unchanged. No imputation, row subsampling, stock identifiers, per-asset normalization, or feature scaling. RF does not require scaling.

H=5/15/30, pooled across all assets, expanding training windows, validation March/April/May/June 2021. Parameters are selected only on the last 20% of training days (minimum 5 days) using the shared inner splitter and minimum inner RMSE; each selected model is refitted on all eligible outer-training rows. Seed 42; 300 trees; bootstrap=True; max_samples=None; 8 workers in this run. Every tree bootstraps the full training-row count with replacement. All 45 inputs are available to each forest; max_features controls only the candidate inputs per split.

July and later dates are discarded immediately after shared feature construction, before any model fitting, prediction or scoring. This runner has no test option. Expected counts and exact validation keys were checked against Member B's pooled Ridge hand-in before training.

## Search and chosen settings

To bound runtime, fixed the reduced grid before this run: max_features=0.33, max_depth=12, min_samples_leaf in {10,50,100}. This is 3 settings × 3 horizons × 4 folds = 36 search fits, plus 12 refits. The reduced grid is a computational-budget choice, not the result of searching outer-validation scores. It differs from the earlier 27-setting B19 experiment; no data were reduced. No claim is made that the reduced grid is globally optimal.

| horizon | fold | config_id | min_samples_leaf | max_features | max_depth | inner_rmse |
| --- | --- | --- | --- | --- | --- | --- |
| 5 | 1 | 2 | 100 | 0.33 | 12 | 0.4294 |
| 5 | 2 | 2 | 100 | 0.33 | 12 | 0.4202 |
| 5 | 3 | 1 | 50 | 0.33 | 12 | 0.4456 |
| 5 | 4 | 2 | 100 | 0.33 | 12 | 0.4341 |
| 15 | 1 | 2 | 100 | 0.33 | 12 | 0.2887 |
| 15 | 2 | 1 | 50 | 0.33 | 12 | 0.2742 |
| 15 | 3 | 1 | 50 | 0.33 | 12 | 0.3052 |
| 15 | 4 | 2 | 100 | 0.33 | 12 | 0.2874 |
| 30 | 1 | 2 | 100 | 0.33 | 12 | 0.2567 |
| 30 | 2 | 2 | 100 | 0.33 | 12 | 0.2335 |
| 30 | 3 | 1 | 50 | 0.33 | 12 | 0.2697 |
| 30 | 4 | 2 | 100 | 0.33 | 12 | 0.2465 |

Full candidate scores: `results/search_log.csv`. Split audit: `results/fold_checks.csv` and `results/inner_splits.csv`.

## Four-fold validation against the same-row baseline

| horizon | rows | rmse | baseline_rmse | r2_vs_baseline |
| --- | --- | --- | --- | --- |
| 5 | 443,235 | 0.438253 | 0.570183 | 0.409226 |
| 15 | 430,437 | 0.294659 | 0.345015 | 0.270606 |
| 30 | 409,684 | 0.257149 | 0.291390 | 0.221211 |

Metrics are recomputed on concatenated validation predictions, not an average of fold scores. Baseline is past-H log realized volatility using the team's metric code. Relative baseline R² is 1 − model SSE / baseline SSE. Per-fold metrics: `results/self_check.csv`.

## Feature importance

Mean over four refitted folds of summed impurity-based feature importance within each group:

| horizon | group | importance |
| --- | --- | --- |
| 5 | price_volatility | 0.9366 |
| 5 | trading_activity | 0.06341 |
| 15 | price_volatility | 0.9274 |
| 15 | trading_activity | 0.07263 |
| 30 | price_volatility | 0.9171 |
| 30 | trading_activity | 0.08285 |

These are descriptive split importances, not causal effects or an ablation estimate; correlated inputs can share importance. Details: `results/feature_importance.csv` and `results/feature_group_importance_by_fold.csv`.

## Runtime and limitations

Training/verification wall time: 3813.3 seconds; feature preparation: 8.4 seconds. Total model fit time: 3783.7 seconds. Versions, hashes, per-stage timings and completion checks are in `results/manifest.json`, `results/protocol.json`, `results/search_log.csv`, and `results/refit_runtime.csv`.

This is the pooled-only hand-in, not per-asset or asset-normalized setups. The shared loader excludes zero future/past volatility outcomes, so evaluation is conditional on those retained outcomes. The earlier B19 experiment is preserved on the old `member-a` branch; it is not part of this hand-in. July is not evaluated in this run; historical July use in the earlier full-protocol snapshot cannot be undone and should be disclosed when the team assesses test-set independence. This reduced grid was fixed without inspecting July scores.

Only `member_a/` is added. No copies of shared packages or nested environment/lock files are included.

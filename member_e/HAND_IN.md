# Member E hand-in: PLS (main model), with PCR as the comparison (pooled, shared 45 features)

Validation folds 1 to 4 only. The July test fold has not been run.

Reproduce everything below from the repo root (about 4 minutes on a laptop, 3 GB of memory):

```bash
uv run python -m member_e.pipeline --model both --horizons 5 15 30 --publish
uv run --with pytest pytest member_e/test_pipeline.py
```

## 1. Prediction files

`member_e/preds/E_pls_pooled_main_H{5,15,30}.parquet`, in the shared format (`member_b.pred_io`), timestamps
timezone-aware America/New_York. Same rows as the Ridge, Lasso and XGBoost hand-ins (443,235 / 430,437 / 409,684).

A rerun from scratch reproduces the files byte for byte (SHA-256 in `report/stage1_summary.md`).

## 2. Self-check

All four validation folds together, with the baseline on the same rows. By fold and with MAE: `report/stage1_summary.md`.

| H | Rows | Baseline RMSE | PLS RMSE | PCR RMSE | OLS RMSE | R² vs baseline (PLS) | Baseline QLIKE | PLS QLIKE | Spearman (PLS / baseline) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 5 | 443,235 | 0.5702 | 0.4388 | 0.4389 | 0.4389 | 0.408 | 2.063 | 0.423 | 0.756 / 0.643 |
| 15 | 430,437 | 0.3450 | 0.2948 | 0.2949 | 0.2949 | 0.270 | 0.286 | 0.201 | 0.855 / 0.821 |
| 30 | 409,684 | 0.2914 | 0.2569 | 0.2569 | 0.2570 | 0.223 | 0.182 | 0.154 | 0.879 / 0.871 |

The improvement over the baseline holds in every fold: R² is 0.40 to 0.42 at H = 5, 0.27 to 0.28 at H = 15 and 0.22
to 0.23 at H = 30. The baseline on its own (larger) rows reproduces `member_b/results/main_results.md` exactly
(n = 486,623 / 452,392 / 409,684; RMSE 0.5759 / 0.3468 / 0.2914).

## 3. Hyperparameters

One hyperparameter, the number of components k, chosen separately in every fold and horizon by the lowest RMSE on the
inner holdout (the last 20% of training days, `member_d.folds.inner_holdout_days`), then refit on all training days.
Features are standardized with training-row means and standard deviations. Full table: `report/stage1_hyperparameters.csv`.

| Model | Grid | Chosen k (folds 1 / 2 / 3 / 4) |
| --- | --- | --- |
| PLS | 1 to 30 | H5: 17 / 21 / 19 / 19; H15: 16 / 20 / 19 / 23; H30: 26 / 21 / 19 / 23 |
| PCR | 1 to 45 (45 = OLS) | H5: 45 / 37 / 32 / 39; H15: 29 / 33 / 32 / 40; H30: 34 / 33 / 45 / 41 |

No PLS choice is at the edge of its grid. The PCR grid was widened from 1-30 to 1-45 because the chosen k sat at 30
in 7 of 12 fold-horizon cases; PLS is unchanged by that. The whole k path is scored from one fit per split (components
are nested); tests check that it equals fresh sklearn fits and that k = 45 equals OLS.

## 4. Finding: PLS finds the signal in far fewer components than PCR, but neither beats OLS

The 45 features are nearly collinear (6 principal components hold 80% of their variance), but the directions that
predict volatility are not all high-variance ones. PCR takes components in order of feature variance; PLS in order of
covariance with the target.

Smallest k whose inner-holdout RMSE (mean over folds) is within 0.001 of OLS:

| H | PLS | PCR |
| --- | --- | --- |
| 5 | 6 | 19 |
| 15 | 10 | 23 |
| 30 | 10 | 26 |

- PLS gets within 0.001 of OLS with 6 to 10 components; PCR needs 19 to 26 (`figures/pls_pcr_rmse_vs_k.png`).
- With all components the three are tied: PLS, PCR and OLS differ by at most 0.0002 RMSE, far inside the
  day-bootstrap noise of about ±0.006. Shrinking to fewer directions buys no accuracy here; the data are too many
  (≈ 450k rows) for 45 coefficients to overfit.
- The first PLS weight vector puts weight on past volatility, ranges and distance-from-high, and on activity
  (`figures/pls_w1_vs_p1.png`); per-component shares of X- and y-variance: `figures/pls_pcr_variance_explained.png`.

## 5. Variant outside the comparison

`member_e/preds_variants/E_pls_pooled_hist_cal_H{5,15,30}.parquet` (`variant="hist_cal"`): the 45 features plus
previous-day volatility, half-hour time-of-day dummies, the closing-auction overlap and FOMC flags. **Not part of the
team comparison unless the team decides so.** It covers 0.5–0.7% fewer rows than main (440,107 / 427,872 / 407,628:
the history features drop each stock's first trading day), so compare it with main only on its own rows. There it
lowers RMSE in every fold (PLS, H = 5 / 15 / 30: 0.4382 → 0.4313, 0.2945 → 0.2806, 0.2566 → 0.2363; Diebold-Mariano
t −10.2 / −9.5 / −8.9); most of the gain is previous-day volatility. Details and caveats: `report/` (variants, ladder,
slices, practical k, sparsity, FOMC counts) and `README.md`.

# Metric review (Member E, open item 2 of member_c/tuning_protocol.md)

**Result:** the plan's five metrics in `member_b/metrics.py` are confirmed as defined. No formula changes, so no prediction file has to be regenerated.

## QLIKE

`mean(exp(2e) - 2e - 1)` with e = y_true - y_pred on log(RV + eps). RV is a volatility (sqrt of summed squared one-minute returns), so exp(2e) is the realized-to-forecast **variance** ratio r and the loss is r - log r - 1 (0 = perfect).

**No bias correction.** A model fit on log RV under-forecasts variance on average (Jensen). On Alay's XGB predictions (folds 1-4), even the best possible constant rescaling of forecast variance, chosen with the validation answers, only lowers QLIKE from 0.41 to 0.36 (H5), 0.195 to 0.187 (H15) and 0.149 to 0.146 (H30). A correction estimated on earlier folds helped in some folds and hurt in others (e.g. fold 2, H15: 0.194 to 0.216).

## Other findings and added columns

| Issue | Evidence (XGB, folds 1-4) | Decision |
|---|---|---|
| Pooled rank correlation is inflated by level differences between stocks | H15: pooled 0.857, within-stock mean 0.717, within stock-day 0.459 | Keep pooled; add `rank_corr_within_asset` |
| Zero-volatility rule looks at the next H minutes | Future-flat-only rows: 2,681 of 790,440 at H5, 1 at H15, 0 at H30 | Keep; state it in the report (open item 5) |
| No uncertainty measure | Day-bootstrap RMSE 95 % CI at H15: 0.288-0.300 | Add `rmse_ci_low/high` and Diebold-Mariano t vs baseline and vs best model |
| Bias not reported | Mean error about -0.03 | Add `bias` |
| Baseline row in main_results is on the baseline's own rows (486k vs 443k at H5) | Baseline RMSE 0.570 on XGB rows vs 0.576 on its own rows | Add `baseline_rmse`, `baseline_qlike` on each model's rows |

DM tests average loss differences per trading day (86 days) and use a Newey-West variance with 5 lags.

## Merged table on XGB predictions + baseline (same rows)

| H | model | rmse | rmse CI | r2 vs base | qlike | rank pooled | rank within | bias | DM t (sq) | DM t (qlike) |
|---|---|---|---|---|---|---|---|---|---|---|
| 5 | baseline | 0.5702 | 0.565-0.575 | 0 | 2.063 | 0.643 | 0.478 | -0.007 | | |
| 5 | xgb | 0.4368 | 0.432-0.441 | 0.413 | 0.410 | 0.759 | 0.614 | -0.026 | -72.9 | -7.3 |
| 15 | baseline | 0.3450 | 0.339-0.351 | 0 | 0.286 | 0.821 | 0.680 | -0.028 | | |
| 15 | xgb | 0.2940 | 0.288-0.300 | 0.274 | 0.195 | 0.857 | 0.717 | -0.031 | -24.6 | -11.0 |
| 30 | baseline | 0.2914 | 0.284-0.300 | 0 | 0.182 | 0.871 | 0.718 | -0.068 | | |
| 30 | xgb | 0.2557 | 0.248-0.264 | 0.230 | 0.149 | 0.883 | 0.733 | -0.034 | -15.3 | -5.7 |

# EDA findings (Member E, Ricky)

Short version of `member_e/eda.ipynb` (its first section, "Discussion and suggestions", is the longer version of this page). All numbers use January to June 2021 only (July is untouched) and the
shared 45 features, rows and folds; H = 15 unless stated. Figures are in `member_e/figures/`.

## About the data

1. **The pooled model is in practice a 15-stock model.** TGP has 0.8% usable rows at H = 15 and USX 5.3%: most
   of their minutes have no trade or an unknown price, so the forward window is invalid. Together they give 0.5%
   of the training rows. COIN enters only in fold 3. The July test month has only 8 to 10 trading days for AMZN,
   NET, NVDA, TSLA and USX. (`eda_coverage_days.png`)
2. **Volatility has a strong daily shape, and none of the 45 features says what time it is.** It decays from the
   open (3.3x the midday low at 9:30, 2x at 10:00) and rises into the close. The baseline is too high in the
   morning (average error −0.13 in 9:59 to 10:30) and too low late in the day (up to +0.19). The first 29 minutes,
   the most volatile part of the day, are never forecast. (`eda_time_of_day.png`)
3. **Federal Reserve announcement days.** Around 14:00 on the four FOMC statement days (27 Jan, 17 Mar, 28 Apr,
   16 Jun) volatility is 1.9x that of other days at the same minutes. The dates are known in advance.
   (`eda_fomc_days.png`)
4. **No memory beyond today.** Daily volatility is persistent (autocorrelation 0.57 at one day, 0.20 at ten days),
   but every feature window resets at the open.
5. **The level drifts over the folds.** All stocks together: March is 0.27 log units above the January to June
   average, June 0.26 below. A fitted model's average error changes sign between folds (+0.04 in March, −0.05 in
   June). (`eda_drift_by_month.png`)
6. **Volatility moves together across stocks.** After removing the daily shape, the average pairwise correlation
   is 0.44 and one common factor explains 53% of the variation across the 15 liquid stocks.
7. **Low-priced stocks are dominated by tick size.** For ABR, TGP, UBS, USX and ZNGA (10 to 17 dollars), one cent is
   6 to 10 basis points, 22 to 54% of one-minute returns are exactly zero, and bid-ask bounce is visible. The
   largest one-minute moves (4 to 5%) all look real; no data errors found. Crossed quotes: essentially none.

## About modeling and comparing models

Linear check on the shared validation folds (OLS, all variants on the same 429,732 rows):

| Variant | RMSE | R² vs baseline |
|---|---|---|
| baseline | 0.345 | 0 |
| intercept + slope on the baseline | 0.325 | 0.11 |
| 45 features | 0.295 | 0.27 |
| + half-hour time-of-day dummies | 0.292 | 0.28 |
| + yesterday's daily volatility | 0.284 | 0.32 |

8. **Mean reversion is free accuracy.** The slope of y on the baseline is 0.81, not 1. Two parameters already
   deliver about 40% of what the 45 features achieve.
9. **What the 45 features leave out:** time of day adds 0.01 of R², yesterday's volatility another 0.04. These are
   outside the agreed 45, so they can only be reported as a separately named variant. The 45-feature model is
   still biased by time of day and by stock (over-forecasts NKE by 0.14, under-forecasts COIN by 0.10).
   (`eda_residual_time_of_day.png`, `eda_bias_by_stock.png`)
10. **Small RMSE differences between models are noise.** Forward windows overlap, so errors one minute apart are
    0.91 correlated; 578,000 rows carry about as much information as 54,000 independent ones, and fewer once
    correlation across stocks and days is counted. Compare models fold by fold, not only on the pooled number.
    (`eda_target_overlap.png`)

## For PCR/PLS

11. The 45 features are full rank but nearly collinear (condition number about 46,000; 90 of 990 pairs above
    0.9). The two volume-acceleration features are almost exact combinations of other activity features. The
    trade-share, absolute-return and distance-from-high features are heavily skewed. (`eda_feature_correlation.png`)
12. Six components explain 80% of the feature variance, ten 90%, twenty 99%. PC1 (activity) and PC2 (price range)
    explain 59% of the variance of y, but PC11 and PC12, with about 1% of the feature variance each, explain as
    much of y as PC3. PCR will need roughly 15 to 25 components; PLS should need fewer. (`eda_pca_variance.png`)

## Additional features (notebook sections 10b and 11b)

Built in `member_e/features_extra.py` (not part of the shared 45; each passes a no-look-ahead check), in two rounds.
Round 1: half-hour time-of-day dummies and the raw minute, two FOMC flags (release inside the forecast window;
after 14:00 on FOMC days), previous-day log RV and its last hour, the 5-day mean and slope of daily log RV, the
size of the overnight gap, one cent relative to the price. Round 2: the share of the forecast window after 15:50
(`cal_close_overlap_H`), yesterday's 13 half-hour log RVs compressed to principal components fitted per fold
(`hist_curve_pc1..3`), and time-of-day × yesterday's level interactions (`ix_*`).

Same linear check, on the 426,473 validation rows where every feature exists:

| Variant | RMSE | R² vs baseline | Folds better |
|---|---|---|---|
| 45 features | 0.294 | 0.270 | |
| + half-hour dummies | 0.292 | 0.281 | 4 of 4 |
| + FOMC flags | 0.293 | 0.277 | 4 of 4 |
| + yesterday's RV only | 0.285 | 0.315 | 4 of 4 |
| + history (prev. day, last hour, 5-day mean, gap) | 0.283 | 0.323 | 4 of 4 |
| + tick size | 0.294 | 0.270 | 1 of 4 |
| **Round 1: + calendar + history** | **0.281** | **0.336** | 4 of 4 |
| … + closing overlap | 0.280 | 0.337 | 4 of 4 (vs line above) |
| … + curve PC2-3 | 0.280 | 0.337 | 2 of 4 (vs line above) |
| … + time-of-day × level interactions | 0.280 | 0.339 | 3 of 4 (vs line above) |

13. **History is the main gain, calendar the second.** Every stock improves; the largest gains are where the pooled
    model misjudged the level (NKE's average error halves, COIN's falls from +0.10 to +0.02). Cost: 1.4% of rows
    (each stock's first trading day), 3.1% if the 5-day slope is included. (`eda_extra_residuals.png`)
14. **No gain from:** the 5-day slope; the tick-size feature (already a linear function of the 45: dollar value
    over share volume is the price); the shape of yesterday's intraday curve. Its first principal component is
    just yesterday's level (correlation 0.98), and the shape components (rising through the day, depth of the U)
    add +0.0006 in two of four folds. Yesterday's last hour already carries what the shape would add, in line
    with the literature's emphasis on end-of-day volatility. A monthly window was rejected (removes 70% of fold 1's
    training rows). (`eda_curve_pca.png`)
15. **Targeted fixes work where they are aimed.** Before the close (15:35 to 15:44, 3% of rows) the average error
    falls from +0.112 (45 features) to +0.035 (dummies) to +0.012 (closing overlap), RMSE from 0.319 to 0.297, and
    to 0.287 with the interactions. In the 630 rows whose next 15 minutes contain an FOMC release, the 45-feature
    model under-forecasts by 0.91 log units; the calendar features cut that to 0.34. Overall effect small.
16. **For PCR/PLS:** with the round-1 columns, 4 components reach 90% of the full in-sample fit (9 with the 45
    alone), but the time-of-day dummies sit in low-variance directions PCR reaches only late. Another reason to
    use PLS as the main model. (`eda_pca_with_extra.png`)

**Suggested extended variant** (`variant="hist_cal"`): the 45 + `hist_log_rv_prev_day`, `hist_log_rv_prev_lasthour`,
`hist_log_rv_prev_5d`, `hist_log_abs_gap` + half-hour dummies and `cal_close_overlap_H` (linear models) or
`cal_minutes_since_open` (trees) + `cal_fomc_in_window_H`, `cal_fomc_after`. Interactions optional.

## Notes on the metrics (`member_b/metrics.py`)

The definitions match the plan. Points to raise:
- **Rank correlation pooled across stocks is inflated** by level differences between stocks: for the baseline it
  is 0.82 pooled, 0.68 averaged within stocks, 0.41 within stock-days. Suggest also reporting the within-stock mean.
- **QLIKE penalizes every log-scale forecast.** exp(predicted log volatility) is below the expected variance,
  and QLIKE punishes under-forecasts heavily: adding a constant to every baseline forecast lowers its QLIKE by 8%
  while raising RMSE. Fair across models, but worth one sentence in the report; nobody should tune for QLIKE.
- **The zero-volatility rule uses the future** (it looks at the next H minutes). Fine for scoring, should be stated.
  It removes no H = 15 rows in January to June.
- **No measure of uncertainty.** Given the overlap (finding 10), report results by fold and consider a
  Diebold-Mariano test for the key comparisons.

## Questions for the group

- The shared 45 have no time-of-day, calendar or previous-day information. Should everyone report the extended
  variant above (`variant="hist_cal"`, from `member_e/features_extra.py`), scored on the same rows as the main run?
- Should TGP and USX stay in the pooled results, given they contribute 0.5% of the rows?
- Can we agree to report fold-by-fold results alongside the pooled numbers, given how few independent
  observations the pooled RMSE rests on?
- Can Brant add his cleaning code and the diagnostics table (rows dropped at each step) to the repo?

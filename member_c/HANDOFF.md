# Member C (Alay): handoff for teammates and their AI assistants

This file is written so that you, or an AI coding assistant working for you, can build on Alay's code without
reading it first. Give your assistant this file. Everything below was run and checked on Brant's base table
(release `data-v1`).

**Team plan.** Since 7 Dec 2026 the team follows Haocheng's "One Model per Person" plan: every member builds one model type on
the same 45 shared features, rows, folds (`member_d/folds.py`), baseline and metrics. Alay's model is pooled XGBoost (`xgb`).

**What Alay provides**

| Module | What it is | Who needs it |
|---|---|---|
| `member_c/base_table.py` | Loads Brant's base table with correct types; Parquet cache | Everyone |
| `member_c/features_activity.py` | The 26 trading-activity features of the shared 45 (+ optional time-of-day z-scores, fitted per fold) | Everyone (part of the shared feature table) |
| `member_c/check_activity_features.py` | Look-ahead and correctness checks for the activity features | Run after any change |
| `member_c/shared_setup.py` | Thin adapter over Haocheng's shared code (`member_b.feature_table`, `member_b.metrics`): usable-row masks, row counts, model and baseline metrics side by side | Used by the pipeline; others should import `member_b` directly |
| `member_c/pipeline.py` | Alay's XGBoost model in one resumable command: search + refit per fold, self-check, hyperparameter and importance tables, prediction files | Anyone reading Alay's results |
| `member_c/xgb_protocol.py`, `member_c/tuning_protocol.md` | XGBoost settings (search space, 40 configurations, seeds) and the reasoning behind them | Alay; reference for the report |
| `member_c/xgb_runner.py` | Inner-holdout matrices (time-of-day profile fitted on the right rows), timed and logged search fits | Used by the pipeline |
| `member_c/time_pooled_fit.py`, `member_c/results/timing_pooled_H15.csv` | The timing run that set the search budget, and its per-fit log | Reference |

---

## 1. Setup

Run everything from the **repo root**, and import as `member_c.<module>`.

```bash
uv sync
```

```bash
gh release download data-v1 --repo alay02/MLColumbia --dir data
```

```bash
uv run python -m member_c.check_activity_features
```

- `uv sync` builds `.venv/` from `pyproject.toml` and `uv.lock` (Python 3.12, pandas, numpy, xgboost, scikit-learn, pyarrow, matplotlib). Add packages with `uv add <name>` so the lock file stays shared.
- **macOS:** XGBoost needs the OpenMP runtime. If importing xgboost fails with `libomp.dylib` not found, run `brew install libomp`.
- The data file is git-ignored. Never commit anything in `data/` except `README.md`.
- The checks take about 10 seconds and should print `All checks passed.`

---

## 2. Facts about the base table an assistant must know

Source: Brant's `trade_data.csv.gz` (release `data-v1`) and his cleaning notes.

- **Shape and key:** 873,210 rows × 53 columns. One row per `(asset, timestamp)`. Sorted by asset, then time.
- **Time:** `timestamp` is timezone-aware `America/New_York` and marks the **start** of the one-minute bar. The bar at t is complete before a forecast is made at t, so features at t may use bar t. Targets use returns t+1 … t+H.
- **Complete grid:** every (asset, trading day) has exactly 390 rows, 9:30–15:59, with `minute_of_session` 0–389. Rolling windows can count rows.
- **Three kinds of activity value** in `trade_volume`, `trade_value`, `trade_num_ticks`:
  - positive: a real trade was observed;
  - `0`: **assumed** no trade (a gap of at most 5 minutes, with a quote present and an earlier trade that day; `no_trade_assumed = True`);
  - `NaN`: **unknown** (`price_usable = False`). Never fill these with 0.
- **Unknown minutes are concentrated in two assets:** TGP 22,134 minutes (42 %), USX 10,658 (21 %). BA, GS and UAL have about 780 each (whole missing days); everyone else is under 250.
- **Targets:** `y_5`, `y_15`, `y_30` = log(RV + ε) with **ε = 1e-6** (the shared convention in the team plan). Use only rows with `target_valid_H == True`.
- **Never use as features:** `rv_fwd_*`, `y_*`, `target_valid_*`, `source_edge_unavailable` (listed in `base_table.NOT_FEATURE_COLUMNS`). Always pick features from an explicit list, never "every column except y".
- **Date ranges differ by asset:**

| Assets | First day | Last day |
|---|---|---|
| AMZN, NET, TSLA, USX | 2021-01-04 | 2021-07-13 |
| NVDA | 2021-01-04 | 2021-07-15 |
| BA, GS, NIO, UAL, ZNGA | 2021-01-11 | 2021-07-23 |
| NKE | 2021-01-11 | 2021-07-26 |
| ABR, ASML, NFLX, TGP, UBS | 2021-02-01 | 2021-08-13 |
| COIN | 2021-04-14 | 2021-08-13 |

- **Valid 15-minute targets:** 748,650 rows overall. TGP has only 2,916 and USX 11,947, so they are a small part of any pooled model.

---

## 3. `member_c/base_table.py`

```python
from member_c.base_table import load_base_table, NOT_FEATURE_COLUMNS, TARGET_COLUMNS
df = load_base_table()            # default path data/trade_data.csv.gz
```

- First call parses the CSV (about 5 s) and writes `data/trade_data.parquet`. Later calls read the cache (about 0.4 s). The cache rebuilds automatically if the CSV is newer.
- Types: `timestamp` tz-aware; `asset` categorical; flag columns `bool`; `has_trade` and `quote_crossed` nullable `boolean` (empty in the CSV means unknown).
- Rows come back sorted by `(asset, timestamp)` with a fresh 0…n−1 index.

---

## 4. `member_c/features_activity.py`

### 4.1 Fold-independent features: compute once on the whole table

```python
from member_c.features_activity import add_activity_features, ACTIVITY_FEATURES
df = add_activity_features(df)    # returns a copy with 26 new columns; 1.5 s on the full table
```

The input must be sorted by `(asset, timestamp)` on a complete minute grid. The function checks this and raises otherwise. Brant's table already satisfies it.

All windows are trailing, include minute t, and k ∈ {5, 15, 30}.

| Column | Definition at minute t | Why it is there |
|---|---|---|
| `act_log_volume`, `act_log_value`, `act_log_ticks` | log(1 + trade volume / dollar value / tick count) at minute t | Activity at t. Logs because activity is heavily skewed; log1p keeps 0 at 0 |
| `act_log_{q}_sum_{k}` | log(1 + sum over the last k minutes) | Rolling total ("how much traded recently") |
| `act_log_{q}_mean_{k}` | mean of log(1 + value) over the last k minutes | Rolling average that is robust to one huge block trade, which dominates a plain sum |
| `act_trade_share_{k}` | share of the last k minutes with volume > 0 or ticks > 0 | Liquidity of thin assets. It is about 1 for liquid assets |
| `act_volume_accel_1_15` | log(1 + volume_t) − log(1 + average volume per minute over 15 min) | Is activity speeding up right now? |
| `act_volume_accel_5_30` | log(1 + avg per minute over 5) − log(1 + avg per minute over 30) | The same, on a smoother scale. Matches Haocheng's `vratio_5_30` window pair |

`{q}` is `volume`, `value` or `ticks`. `ACTIVITY_FEATURES` lists all 26 names in order.

**Missing-value rules** (identical to Haocheng's price/volatility features, so the feature groups line up):
- A k-minute feature is NaN for the first k−1 minutes of each day, because windows never cross days.
- **Any unknown minute inside a window makes that window NaN.** A sum or share over a window with unknown minutes would understate activity.
- Effect on rows with a valid 15-minute target: liquid assets are missing `_15` features on 3.7 % of rows and `_30` features on 7.7 %, all from the start of the day. TGP is missing `_15` features on 70 % of rows and USX on 53 %.
- **Team rule (plan Part 1):** every model's main result uses only rows where the target and all 45 shared features are present, with no filling. At H = 15 that is 676,026 of 748,650 valid targets: about 8 % lost for most stocks (the first 30 minutes of each day), 77 % for USX and 86 % for TGP. Activity windows go missing on the same minutes as Haocheng's price windows, so they cost no extra rows.

### 4.2 Time-of-day standardized volume: fit per fold, on training rows only

Volume has a strong intraday pattern (high at the open and close, low at midday), which differs by asset. These features measure how unusual activity is **for that asset at that minute of the day**:

`tod_z_<col> = (col − mean of col for this asset and minute) / std of col for this asset and minute`

The mean and std are computed over the training days only. Columns standardized (`TOD_BASE_COLUMNS`): `act_log_volume`, `act_log_volume_sum_5`, `act_log_volume_sum_15`, `act_log_volume_sum_30`. Output names are in `TOD_FEATURES`.

```python
from member_c.features_activity import fit_tod_profile, apply_tod_profile, TOD_FEATURES
profile = fit_tod_profile(df[train_rows])          # statistics per (asset, minute_of_session)
tod = apply_tod_profile(df[rows], profile)         # DataFrame of the 4 TOD_FEATURES, aligned to df[rows].index
```

- **Which rows to fit on:** the same rows the model is fitted on. During the XGBoost search that means the inner-holdout **fit days**; for the refit, the **whole training part** of the fold. Never include validation or test rows.
- A cell (asset, minute) needs at least `TOD_MIN_DAYS = 10` training days and a non-zero spread, otherwise its features are NaN. Example: COIN has no profile in folds 1–2.
- No smoothing across minutes. Even in fold 1, an asset that starts on 1 February has 11 fit days during the search and 19 at the refit, enough for a stable mean per minute. Smoothing would blur the opening spike, which is the strongest time-of-day effect.

### 4.3 Checks

`uv run python -m member_c.check_activity_features` runs these on TSLA, TGP, USX and COIN:
1. Column list: 26 features, none of them target columns.
2. **No look-ahead:** delete every row after a random cut-off (20 cut-offs); features at or before the cut-off do not change.
3. **Day reset:** multiplying one day's activity by 37 does not change the next day's features.
4. **Unknown minutes:** one unknown minute makes exactly the windows that contain it NaN.
5. **Independent recomputation:** all 24 rolling features match a separate pandas groupby-rolling implementation.
6. **Time-of-day profile:** changing validation rows does not change the fitted profile; training cells standardize to mean 0; assets with no training history get NaN.

### 4.4 First look at the signal (not a result)

Median over the 17 assets of the rank correlation with `y_15`, on rows with a valid target:

| Feature | Rank corr. |
|---|---|
| `act_log_value_mean_15` | 0.58 |
| `act_log_ticks_sum_30` | 0.58 |
| `act_log_volume_sum_15` | 0.56 |
| `tod_z_act_log_volume_sum_15` (fold-1 profile) | 0.37 |
| `act_trade_share_30` | 0.21 |
| `act_volume_accel_5_30` | −0.01 |

Activity level is strongly related to future volatility. The time-of-day version is lower because it removes the daily pattern, which itself predicts volatility; what's left is "unusually busy for this time of day". Acceleration has no rank relation on its own, but trees can use it in interactions. TGP (0.03) and USX (0.28) are the weakest.

---

## 5. `member_c/xgb_protocol.py` (summary; the rules are in `tuning_protocol.md`)

Under the team plan only Alay trains XGBoost, so this section is reference. The inner-holdout rule every member uses is
`inner_holdout_days` in `member_d/folds.py` (identical to the one here).

```python
from member_c.xgb_protocol import (sample_configs, search_params, refit_params, default_params,
                                   inner_holdout_days, CLASSIFIER_OVERRIDES, LOG_COLUMNS, PROTOCOL_VERSION)
```

| Function / constant | Use |
|---|---|
| `sample_configs()` | The shared 40 configurations, seed 4500. Config 0 is the default. Use the same list everywhere |
| `search_params(cfg, classifier=False)` | XGBRegressor/XGBClassifier kwargs for a search fit: 5,000 trees max, early stopping after 100 rounds |
| `refit_params(cfg, best_iteration, classifier=False, seed=42)` | Kwargs for the refit on the whole training part: `best_iteration + 1` trees, no early stopping |
| `default_params(classifier=False)` | Configuration 0 only (no search). Tree count is still chosen by early stopping |
| `inner_holdout_days(days)` | Split a training part's trading days into (fit days, holdout days): last 20 %, at least 5 days |
| `CLASSIFIER_OVERRIDES` | `binary:logistic`, early stopping on `aucpr` (unused under the revised plan) |
| `LOG_COLUMNS` | Columns of the per-fit run log |

Rules that every XGBoost run must follow:
- Pick hyperparameters and tree counts on the inner holdout, **never** on the fold's validation month.
- Refit on the whole training part with the chosen tree count, then predict the validation month.
- Use `sample_configs()` unchanged. **The budget is 40 configurations for every setup** (confirmed by the timing run; within the plan's 10-40).

---

## 6. End-to-end example (tested on TSLA + NVDA, fold 1, H = 15)

This shows the mechanics of the search and refit with the activity features and the time-of-day profile, written out by hand.
For real runs use `member_c/pipeline.py` (section 6b), which uses Ben's folds, the shared 45 features and the plan's row rules.

```python
import numpy as np, pandas as pd
from xgboost import XGBRegressor
from member_c.base_table import load_base_table
from member_c.features_activity import (add_activity_features, fit_tod_profile, apply_tod_profile,
                                        ACTIVITY_FEATURES, TOD_FEATURES)
from member_c.xgb_protocol import sample_configs, search_params, refit_params, inner_holdout_days

H = 15
df = add_activity_features(load_base_table())
ts = df["timestamp"]
tz = "America/New_York"
train_mask = ts < pd.Timestamp("2021-03-01", tz=tz)                                   # stand-in: Ben's fold 1
val_mask = (ts >= pd.Timestamp("2021-03-01", tz=tz)) & (ts < pd.Timestamp("2021-04-01", tz=tz))

features = list(ACTIVITY_FEATURES) + list(TOD_FEATURES)   # add the other members' feature columns here
fit_days, hold_days = inner_holdout_days(df.loc[train_mask, "session_date"])
fit_mask = train_mask & df["session_date"].isin(fit_days)
hold_mask = train_mask & df["session_date"].isin(hold_days)

def xy(mask, profile):
    rows = df[mask & df[f"target_valid_{H}"]]
    X = pd.concat([rows[list(ACTIVITY_FEATURES)], apply_tod_profile(rows, profile)], axis=1)[features]
    return X, rows[f"y_{H}"], rows

# 1. search: time-of-day profile fitted on the fit days only
prof = fit_tod_profile(df[fit_mask])
X_fit, y_fit, _ = xy(fit_mask, prof)
X_hold, y_hold, _ = xy(hold_mask, prof)
best = None
for cfg in sample_configs():
    m = XGBRegressor(**search_params(cfg)).fit(X_fit, y_fit, eval_set=[(X_hold, y_hold)], verbose=False)
    if best is None or m.best_score < best[0]:
        best = (m.best_score, cfg, m.best_iteration)

# 2. refit on the whole training part (profile refitted too), predict the validation month
prof = fit_tod_profile(df[train_mask])
X_tr, y_tr, _ = xy(train_mask, prof)
X_val, _, val_rows = xy(val_mask, prof)
final = XGBRegressor(**refit_params(best[1], best[2])).fit(X_tr, y_tr)

# 3. predictions in Haocheng's format (one row per forecast, log scale, out-of-sample only)
preds = pd.DataFrame({
    "asset": val_rows["asset"].astype(str).to_numpy(), "timestamp": val_rows["timestamp"].to_numpy(),
    "horizon": H, "fold": "1", "model": "xgb", "setup": "pooled", "variant": "main",
    "y_pred": final.predict(X_val),
})
```

In the test (TSLA + NVDA, 2 configurations), each search fit took about 1 s and early-stopped at 113–135 trees.

---

## 6b. Alay's model: `member_c/pipeline.py`

```bash
uv run python -m member_c.pipeline --smoke
```

```bash
uv run python -m member_c.pipeline --H 15 --publish
```

- **Main result (plan Parts 1-2), per horizon:** one pooled XGBoost on the shared 45 features, on rows with a valid target, all 45
  features present and neither the next nor the previous H minutes flat. For each of folds 1-4 (Ben's `member_d/folds.py`): search the
  40 configurations on the inner holdout, pick the lowest holdout RMSE, refit on all training days, predict the validation month.
- **Default steps:** `pooled,summary`. Optional extras: `per_asset` (17 stocks with the pooled settings, variant `borrowed`),
  `check` (own search for TSLA, ASML, USX, COIN, variant `own_tuned`), `seeds` (seed noise). Extra feature/row choices:
  `--features shared45_tod`, `--rows all`. Each combination has its own output folder and variant name.
- **Summary outputs** in `member_c/results/runs/<run-name>/<label>/H<H>/` (git-ignored), matching the plan's hand-in list (Part 3):
  `self_check.csv` (rows, RMSE, MAE, R² vs baseline, QLIKE, rank correlation per fold and over folds 1-4, next to the baseline on the
  same rows), `hyperparameters_tried.csv` and `hyperparameters_chosen.csv`, `feature_importance.csv` (share of total gain per feature,
  mean over folds), `summary.md`, training time, and prediction files in `preds/`.
- **`--publish`** writes only the main result, `C_xgb_pooled_main_H<H>.parquet`, to `member_c/preds/`, where the plan collects it, and
  replaces only that file. It is refused for smoke runs, reduced budgets, a subset of folds and the extras, and when any of folds 1-4
  lacks its 40 search fits or its refit with the chosen configuration. The test fold (July) is refused until the team freezes every
  model.
- **Resumable:** every fit is appended to `run_log.csv` as it finishes, so rerunning the same command skips finished work. When a fit
  is redone (for example a different winner after more configurations), only the latest one counts.
- **Fingerprint:** each run folder stores `fingerprint.json` (data hash of the usable rows, features, protocol settings, XGBoost
  version). If the inputs change, the folder is refused rather than reusing stale fits: use a new `--run-name` or delete the folder.
- **Shared code is Haocheng's (PR #1, merged 8 Dec 2026):** the 45-feature table and zero-volatility rule
  (`member_b.feature_table.load_feature_table`), the baseline and metrics (`member_b.metrics`) and the prediction writer
  (`member_b.pred_io.save_predictions`). Before the swap, the stand-ins Alay had written were checked against his code: the same 45
  features with identical values, identical usable rows at every horizon (695,951 / 676,024 / 643,632) and the same metric values.
- **Smoke run (2 configurations, folds 1 and 3, H = 15):** pooled XGBoost RMSE 0.280 vs baseline 0.332, R² vs baseline 0.29;
  price/volatility features carry about 96 % of the total gain. A pipeline check, not a result.

## 7. Rules for AI assistants working in this repo

- Run from the repo root with `uv run`. Add dependencies with `uv add`, never `pip install`.
- Do not edit files in `member_c/` without telling Alay. Wrap or extend them in your own folder instead.
- Do not fill NaN activity values with 0. Zero means "assumed no trade"; NaN means "unknown".
- Fit anything that learns from data (time-of-day profile, per-asset normalization, scalers, percentile thresholds, hyperparameters) on training rows of the fold only.
- Never split rows at random. Never touch July (the test month) until the team freezes all modeling decisions.
- Keep windows inside one trading day.
- After any change to the activity features, rerun `member_c.check_activity_features`.

---

## 8. Open team decisions that affect this code

| Decision | Effect here | Led by |
|---|---|---|
| ε = 1e-6 | Brant proposed keeping it as the shared convention; the plan uses it | Brant and Ricky |
| Metric definitions (QLIKE on log errors) | The pipeline uses `member_b.metrics.regression_metrics` (Haocheng's), still to be confirmed | Ricky |
| Zero-volatility rows | Dropped from training and scoring (plan); the report should say flat windows are excluded | Everyone |
| Brant's 5-minute fill limit | Stays for now. Partial-window activity features with a coverage feature (Brant's 80 % proposal) would be an extra, not part of the 45 | Brant, Alay |
| XGBoost search budget | **Settled: 40 configurations** | Alay |

Questions: ask Alay (Member C).

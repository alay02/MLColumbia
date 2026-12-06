# Member C (Alay): handoff for teammates and their AI assistants

This file is written so that you, or an AI coding assistant working for you, can build on Alay's code without
reading it first. Give your assistant this file. Everything below was run and checked on Brant's base table
(release `data-v1`).

**What Alay provides**

| Module | What it is | Who needs it |
|---|---|---|
| `member_c/base_table.py` | Loads Brant's base table with correct types; Parquet cache | Everyone |
| `member_c/features_activity.py` | 26 trading-activity features + 4 time-of-day standardized volume features (fitted per fold) | Haocheng (Ridge/Lasso), Ricky (ablation), Ben (pooled XGBoost), Brant (classifier) |
| `member_c/xgb_protocol.py` | Shared XGBoost settings: defaults, search space, 40 configurations, inner holdout, log columns | Everyone who trains XGBoost |
| `member_c/tuning_protocol.md` | The tuning rules and the reasoning behind them | Read Part 1 |
| `member_c/check_activity_features.py` | Look-ahead and correctness checks for the activity features | Run after any change |
| `member_c/xgb_runner.py` | Inner-holdout matrices (time-of-day profile fitted on the right rows), timed and logged search fits | Ben, Brant, anyone running the XGBoost search |
| `member_c/standin_folds.py` | Temporary fold splitter with the `(fold, train_mask, val_mask)` interface. Replace with Ben's for reported results | Until Ben's splitter arrives |
| `member_c/time_pooled_fit.py`, `member_c/results/timing_pooled_H15.csv` | The timing run that set the search budget, and its per-fit log | Reference |
| `member_c/pipeline.py` | Alay's tasks 4–5 in one resumable command: pooled search, per-asset models, four-stock check, seed-noise check, summary | Ben (same pattern for `pooled_id_norm`), anyone reading Alay's results |
| `member_c/predictions.py` | Writes prediction files in Haocheng's format (stand-in until `pred_io.py` is shared) | Anyone writing predictions |
| `member_c/standin_baseline.py` | Past-H realized volatility baseline used only in run summaries (stand-in for Ricky's) | Reference |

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
- **Targets:** `y_5`, `y_15`, `y_30` = log(RV + ε) with **ε = 1e-6, provisional** until the team settles Decision 1. Use only rows with `target_valid_H == True`.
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
- XGBoost handles NaN natively. **Linear models need their own NaN policy**, for example dropping those rows or adding missing-indicator columns. Haocheng and Ricky: decide this for Ridge and Lasso.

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

```python
from member_c.xgb_protocol import (sample_configs, search_params, refit_params, default_params,
                                   inner_holdout_days, CLASSIFIER_OVERRIDES, LOG_COLUMNS, PROTOCOL_VERSION)
```

| Function / constant | Use |
|---|---|
| `sample_configs()` | The shared 40 configurations, seed 4500. Config 0 is the default. Use the same list everywhere |
| `search_params(cfg, classifier=False)` | XGBRegressor/XGBClassifier kwargs for a search fit: 5,000 trees max, early stopping after 100 rounds |
| `refit_params(cfg, best_iteration, classifier=False, seed=42)` | Kwargs for the refit on the whole training part: `best_iteration + 1` trees, no early stopping |
| `default_params(classifier=False)` | For Haocheng's side experiment and Ricky's ablation (no search). Tree count is still chosen by early stopping |
| `inner_holdout_days(days)` | Split a training part's trading days into (fit days, holdout days): last 20 %, at least 5 days |
| `CLASSIFIER_OVERRIDES` | Brant: `binary:logistic`, early stopping on `aucpr` |
| `LOG_COLUMNS` | Columns of the per-fit run log |

Rules that every XGBoost run must follow:
- Pick hyperparameters and tree counts on the inner holdout, **never** on the fold's validation month.
- Refit on the whole training part with the chosen tree count, then predict the validation month.
- Use `sample_configs()` unchanged. **The budget is 40 configurations for every setup** (confirmed by the timing run: about 3 h per horizon for the pooled search with ~80 features on a 10-core laptop).
- Defaults are **provisional** (protocol v0.3). Final defaults come from the pooled search on fold 1 at H = 15.

---

## 6. End-to-end example (tested on TSLA + NVDA, fold 1, H = 15)

This is the pattern for one fold and one horizon. Replace the stand-in fold masks with Ben's fold splitter and write predictions with Haocheng's `pred_io.save_predictions`.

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

## 6b. The pipeline for tasks 4–5 (`member_c/pipeline.py`)

```bash
uv run python -m member_c.pipeline --smoke
```

```bash
uv run python -m member_c.pipeline --H 15
```

- `--smoke` is a 2–3 minute check (2 configurations, folds 1 and 3, TSLA and COIN). The full run does all steps with the 40 configurations.
- **Steps** (`--steps`): `pooled` (search + refit per fold), `per_asset` (17 stocks, borrowed pooled settings, own tree count), `check` (full search for TSLA, ASML, USX, COIN), `seeds` (seed noise of the pooled model and of each check stock), `summary`.
- **Per-asset tuning rule (protocol v0.3):** own tuning wins for a stock only if it beats the borrowed settings by more than both 2 × that stock's seed noise and 1 % of the borrowed RMSE; per-asset tuning is adopted only if it wins for at least 2 of the 4 stocks.
- **Resumable:** every fit is appended to `run_log.csv` as it finishes, so rerunning the same command skips finished work. Adding configurations later fits only the new ones.
- **Outputs:** `member_c/results/runs/<run-name>/H<H>/` (git-ignored): `run_log.csv`, `summary.md`, `candidate_defaults.json`, prediction files in `preds/`. `--publish` also writes them to the shared `preds/` folder; it is refused for smoke runs or reduced budgets. July (`test`) is refused.
- **Per-stock minimum data:** a stock gets its own model in a fold only with at least 10 training days and 2,000 training rows with a valid target (both proposals, until team decision 3). Skips are logged with the reason.
- **Placeholders to swap:** `FOLD_SPLITTER` (Ben's splitter), `FEATURE_SETS` / `add_features` (other feature groups), `standin_baseline` (Ricky's baseline and metrics), `predictions.save_predictions` (Haocheng's `pred_io`).
- **Do not read model quality from activity-only runs.** On their own, activity features score worse than the past-volatility baseline (R² ≈ −0.4) because they contain no volatility history. Adding only past 15-minute volatility as a feature lifts R² to +0.22. The full feature set is needed for real results.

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
| ε and QLIKE handling (Decision 1) | Changes `y_H`, so every number in section 4.4 and every model score | Brant and Ricky |
| First 30 minutes of the day (Decision 2) | `_30` features are NaN until 9:59. XGBoost can still predict those rows; all models should be scored on the same rows | Everyone |
| Minimum training data for a per-asset model (Decision 3) | Alay proposes 10 trading days (the inner holdout needs 5 + 5) | Everyone |
| Brant's 5-minute fill limit for no-trade minutes | With a longer limit, TGP and USX would keep most of their rolling activity features | Brant |
| XGBoost search budget | **Settled: 40 configurations for every setup** | Alay |

Questions: ask Alay (Member C).

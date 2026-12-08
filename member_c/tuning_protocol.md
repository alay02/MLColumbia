# XGBoost Tuning Protocol

**Owner:** Member C · **Version:** 0.4 (aligned with the team plan "One Model per Person", v1, 7 Dec 2026) · **Code:** `member_c/xgb_protocol.py`, run with `member_c/pipeline.py`

Under the revised team plan each member builds one model of a different type, and XGBoost is Member C's. This protocol says
how that model is tuned. Everything the plan fixes for all five models (data, target, features, rows, folds, baseline,
metrics, prediction files) is taken from the plan unchanged; this document only adds what is specific to XGBoost.

**What changed in v0.4.** Before the plan, these settings were to be shared: B and E would reuse fixed default parameters and
D would run the same search on pooled models with asset IDs. Now nobody else uses XGBoost, the main result is the pooled model
only, and per-asset models are an optional extra. The search itself (sections 2-4) is unchanged.

---

## Part 1: The rules

### 1. What is run

**Main result** (plan Parts 1-2), separately for H = 5, 15 and 30:

| Item | Setting |
|---|---|
| Model | One pooled XGBoost regressor (`model = xgb`, `setup = pooled`, `variant = main`) on all 17 stocks |
| Features | The shared 45: Haocheng's 19 price/volatility features + Alay's 26 trading-activity features, nothing else |
| Rows | Valid target, all 45 features present (no filling), not a zero-volatility row (next or previous H minutes flat) |
| Folds | Ben's `member_d/folds.py`: folds 1-4 for validation, July once at the end |
| Tuning | Full search (sections 3-4) in every fold and every horizon |
| Baseline, metrics | `log_rv_H`; RMSE (main), MAE, R² vs baseline, QLIKE, rank correlation, with the shared code |

**Optional extras**, reported under their own variant names: per-asset models with the pooled settings (`borrowed`) and the
four-stock check (`own_tuned`, section 5); the time-of-day z-scores added to the 45 (`shared45_tod`); keeping rows with missing
features, which XGBoost can handle (`rows all`).

`DEFAULT_TUNED` remains configuration 0 of the search. Nobody else uses it as a fixed parameter set any more.

### 2. Fixed settings (never tuned)

| Setting | Value |
|---|---|
| Objective | `reg:squarederror` on y = log(RV + ε) |
| Selection metric | RMSE of y on the inner holdout |
| Tree method | `hist`, `max_bin = 256` |
| `gamma` (min split loss) | 0 |
| Max trees / early stopping | 5,000 trees, stop after 100 rounds without improvement |
| Threads | `n_jobs` fixed per machine and recorded in the log |
| Missing values | The main result has none (complete rows only, as the plan requires). In the `rows all` extra they stay NaN (XGBoost learns where they go); never filled with 0. |
| Scaling | None: trees split on thresholds, so rescaling changes nothing. |

### 3. Inner holdout (inside each fold's training part)

1. Take the trading days in the fold's training part. The **last 20 %** of them (at least 5 days) are the inner holdout; the rest are the fit days
   (`inner_holdout_days` in `member_d/folds.py`, the same rule every member uses).
   Pooled models split on the calendar of all assets; per-asset models on that asset's own days.
2. For each candidate configuration: train on fit days, early-stop on the holdout days, record holdout RMSE and the best tree count.
3. Pick the configuration with the lowest holdout RMSE.
4. **Refit** that configuration on the whole training part (fit + holdout days) with the tree count found in step 2 and no early stopping.
5. Predict the fold's validation month and score it with the shared metric code (plan Part 1).

The fold's validation month is **never** used to pick hyperparameter values or tree counts.

### 4. Search

- **Random search, 40 configurations**, drawn once with seed 4500. Configuration 0 is always `DEFAULT_PARAMS`.
- The **same 40 configurations** are used in every fold, horizon and setup (main result and extras). The plan allows 10-40.
- Ranges:

| Parameter | Range | Sampling |
|---|---|---|
| `learning_rate` | 0.02 – 0.2 | log-uniform |
| `max_depth` | 3 – 10 | integer, uniform |
| `min_child_weight` | 1 – 200 | log-uniform |
| `subsample` | 0.5 – 1.0 | uniform |
| `colsample_bytree` | 0.4 – 1.0 | uniform |
| `reg_alpha` (L1) | 0.001 – 10 | log-uniform |
| `reg_lambda` (L2) | 0.1 – 100 | log-uniform |
| `n_estimators` | not searched | early stopping, max 5,000 |

- **Budget confirmed at 40 configurations** (timing run, 6 Dec 2026, `member_c/results/timing_pooled_H15.csv`).
  On a 10-core laptop the full pooled search cost about 3 h per horizon with ~80 features. The plan's table has 45 features
  and about 10 % fewer rows (complete rows only), so expect roughly 2-3 h per horizon, 6-9 h for H = 5, 15, 30.
  The plan allows tuning at H = 15 only and reusing the settings if time is short; we tune every horizon.
  Any later change to the budget applies to every setup at once, never to one setup only.

### 5. Optional extra: per-asset models and the four-stock check

The plan makes per-stock models optional. If time allows, they are run as follows and reported as extras.

1. Run the search on the plain pooled model for each fold and H.
2. Per-asset models use the pooled winner for the same fold and H. Each asset still gets its own tree count from its own inner holdout.
3. **Check:** at H = 15, run the full 40-configuration search per asset for four representative assets:
   TSLA (liquid, full history), ASML (mid liquidity, 87 % of minutes traded), USX (thin), COIN (short history, folds 3–4 only).
   TGP is thinner still, but Brant's base table leaves it only 2,916 valid 15-minute targets in total, too few for per-fold per-asset tuning.
4. **Decision rule.** For each check asset, compare its mean validation RMSE over the folds where it has data, with own tuning vs
   borrowed settings. Own tuning *wins* for that asset only if its gain is larger than **both**:
   - twice **that asset's own seed noise** (section 6), and
   - **1 % of the borrowed RMSE**.

   If own tuning wins for at least 2 of the 4 assets, tune every per-asset model separately. Otherwise keep the borrowed settings.

### 6. Seeds and repeatability

- Configuration sampler seed: 4500. Model seed (`random_state`): 42.
- **Seed-noise check, pooled:** refit the chosen pooled model at H = 15, fold 4, with seeds 42, 43, 44. The standard deviation of
  validation RMSE across the three is the pooled seed noise. Differences between pooled models smaller than about twice that are reported
  as "no clear difference".
- **Seed-noise check, per asset:** for each of the four check assets, refit its borrowed-settings model with the same three seeds on the
  last fold where it has data. Per-asset models train on far less data, so their seed noise is larger, and the per-asset rule (section 5)
  uses each asset's own value.
- Record the versions of xgboost, pandas and numpy, the machine and `n_jobs`.

### 7. What to log (one row per fit)

`protocol_version, member, setup, asset, H, fold, config_id, stage (search/refit), <all 7 parameters>, best_iteration,
n_train_rows, n_features, inner_rmse, val_rmse, train_seconds, n_jobs, machine, xgboost_version`

A search fit whose `best_iteration + 1` equals 5,000 hit the tree cap without early stopping. Keep it, but count such fits
when reporting the search (in the timing run only one slow, weak configuration did).

`train_seconds` covers `fit()` only (measured with `time.perf_counter`). This log is also the data for C's sensitivity plots and the cost comparison.

### 8. July test

Only after the whole team agrees that every model is final: run the same procedure once on January–June (inner holdout = the
last 20 % of those days, in June), refit, predict July. No changes after that run. Rows after 31 July are in no fold
(only 6 of the 17 stocks have August data). The pipeline refuses the test fold until then.

---

## Part 2: Why each decision was made

**Squared error on log RV.** The project's main target is y = log(RV + ε). Taking logs pulls in the heavy right tail of volatility,
so squared error on y does not let a few extreme minutes dominate. It also matches one of the team's headline metrics, RMSE on log volatility.
*Known side effect:* a model that predicts the mean of log RV predicts slightly below the mean of RV (Jensen's inequality).
This matters for QLIKE, which E computes on the variance scale. E should decide whether to apply a bias correction when converting ŷ back.

**Two levels of validation.** The brief says hyperparameters must be chosen using the training portion of each fold only.
So hyperparameter *values* are picked on an inner holdout cut from the training part (section 3). The fold's validation month is
kept for comparing *designs* (per-asset vs pooled, borrowed vs own settings), and July stays untouched. This is the same thing B
does for the Lasso penalty ("chosen penalties per fold"), so linear and tree results are comparable.
The four folds then measure how well the whole procedure works, and July applies that procedure exactly once.

**Holdout = last days of training, split at a day boundary.** Volatility drifts over time, so the holdout must come *after* the fit data,
like the real use case (a random split would leak, for the same reason the brief bans random row splits). Splitting between days gives
the required gap for free: A drops every row whose forward window crosses the close, so no training target can overlap a holdout minute,
and the overnight break is far longer than H.
20 % (at least 5 days) leaves about 8 holdout days in fold 1 and about 20 in fold 4, which is enough for a stable RMSE.

**Refit on the full training part.** The holdout days are the most recent ones, and recent data matters most for a drifting series.
Throwing them away would waste the most relevant data. We keep the tree count found by early stopping instead of scaling it up for the
extra 20 % of data, because that scaling is a guess that adds another knob.

**Early stopping chooses the number of trees.** Learning rate and tree count trade off against each other (a smaller step needs more trees).
Early stopping finds the right count for every configuration in one run, which is far cheaper than searching it.
A patience of 100 rounds keeps it from stopping on random wiggles in holdout error.

**Random search, not a grid.** With 7 parameters, even 3 values each is a 2,187-point grid. Usually only two or three parameters really matter,
and random search tries a different value of each one in every trial, while a grid repeats the same few values (Bergstra & Bengio, 2012).
With 40 random trials, the chance that at least one lands in the best 5 % of the space is 1 − 0.95⁴⁰ ≈ 87 %.
We chose random search over Bayesian optimization (e.g. Optuna) because it is simpler to explain, runs in parallel, and is fully
reproducible. Its trials are also spread evenly, so they double as data for the sensitivity analysis.

**The same 40 configurations everywhere.** The extras compare pooled with per-asset models, and the main results compare XGBoost
with four other model types. If one setup got a bigger or luckier search, the comparison would measure tuning effort, not the setup. Fixed configurations and equal
budgets remove that. Configuration 0 is the default, so the search can never end up worse than the default on the holdout.

**Why 40 and not fewer.** The timing run estimates about 9 hours for the full pooled search over three horizons with the final
feature count, which is one or two overnight runs. Halving to 20 would save about 4.5 hours but lower the chance of reaching the
best 5 % of configurations from 87 % to 64 %, and leave fewer points for the sensitivity plots. Across 6 sampled configurations
on fold 4, holdout RMSE varied by only about 3 %, so the search refines the model rather than rescues it.

**Ranges.** They are centred on the values commonly used for tabular data and widened toward stronger regularization, because volatility
is a noisy target. `min_child_weight` runs up to 200 because the pooled model has roughly a million rows, and for squared error
this parameter is close to the minimum number of rows in a leaf. Log-uniform sampling is used where the parameter acts on a
multiplicative scale (learning rate, regularization), so 0.01 → 0.1 gets as many trials as 1 → 10.

**`gamma` fixed at 0.** It isn't on the team's list, and its effect overlaps with `min_child_weight` and `reg_lambda`.
Searching three knobs that do the same job wastes budget.

**Tune on the pooled model, then check per asset.** The pooled model has 17 times the data, so its search is far less noisy.
Searching 17 assets separately would cost 17 times more and overfit the small holdouts of thin assets. The four check assets cover the
ways an asset can differ (liquid, mid, thin, short history), so if borrowed settings work for them they very likely work for the rest.

**Why the per-asset rule has two thresholds (tightened in v0.3).** The first version compared gains with twice the *pooled* model's seed
noise. A test run showed why that is too lenient: the pooled model trains on hundreds of thousands of rows, so its seed noise is tiny
(a standard deviation of about 0.0004 in RMSE), and own tuning "won" for two stocks with gains under 1 %. Per-asset models are much
noisier, and an own search also picks the best of 40 tries on a small holdout, which flatters it. So the gain must now beat that asset's
own seed noise, and it must also be large enough to matter in practice (1 %). Tuning 17 models separately costs 17 searches; it should
only be adopted when it clearly pays off.

**Why the main result is pooled only, on 45 fixed features (v0.4).** This is the team's decision, so that five different model types
are compared on identical inputs: any difference in the results table then comes from the model, not from what it was fed.
A pooled model also has the most data, which matters most for a flexible model like XGBoost.

**Why only complete rows, when XGBoost can handle NaN (v0.4).** For the main table every model must be trained and scored on
the same rows. Ridge, the MLP and PCR can't take missing values, so the common rule is complete rows. Only about 8 % of rows per
stock are lost (the first 30 minutes of each day), except TGP and USX, whose gaps in trading data remove most of their rows.
Whether XGBoost gains from keeping those rows is tested in the `rows all` extra.

**Zero-volatility rows (team rule, v0.4).** Where the price does not move for H minutes, y = log(1e-6) ≈ -13.8, about 7 below a typical
value, so a handful of rows would dominate squared-error training and scoring. Dropping rows where the *previous* H minutes were flat
uses information available at forecast time. Dropping rows where the *next* H minutes turn out flat uses the outcome: it is
the same for every model, so the comparison stays fair, but the report should say that flat windows are excluded from the scores
(about 0.4 % of rows at H = 5, two rows at H = 15, none at H = 30).

**Seed noise.** `subsample` and `colsample_bytree` make training random. Measuring how much the score moves with the seed alone tells us
which differences in the results table are real and which are noise.

**NaN, not 0.** Rolling features are undefined at the start of a day or of an asset's history. Zero is a real value for volume
(a minute with no trades), so filling with 0 would confuse "unknown" with "no activity". The main result avoids the question by
using complete rows; the `rows all` extra leaves NaN to XGBoost.

**No scaling.** Trees split on thresholds, so rescaling a feature changes nothing. (The plan asks for scaling only for models that
need it: Ben's MLP and Ricky's PCR/PLS.)

---

## Part 3: The hyperparameters in one or two sentences (for the report)

- **Number of trees (`n_estimators`):** how many small trees are added one after another, each correcting the errors of those before it. Too few underfit; too many start fitting noise.
- **Learning rate (`learning_rate`, eta):** how much of each new tree's correction is kept. Smaller values learn more slowly and need more trees, but usually generalize better.
- **Maximum depth (`max_depth`):** how many splits deep a tree can go, which limits how many features can interact in one rule (depth 3 means up to 3 features at once).
- **Minimum child weight (`min_child_weight`):** the minimum amount of data (for squared error, about the number of rows) a leaf must have. Larger values stop the model from making rules based on a handful of minutes.
- **Row subsampling (`subsample`):** each tree is built on a random fraction of the rows, which adds randomness and reduces overfitting.
- **Column subsampling (`colsample_bytree`):** each tree sees a random fraction of the features, so the model can't lean on one feature alone. Useful because many of our features are correlated.
- **L1 regularization (`reg_alpha`):** a penalty on the absolute size of leaf values. It can push weak leaves to exactly zero.
- **L2 regularization (`reg_lambda`):** a penalty on the squared size of leaf values. It shrinks every leaf toward zero, which makes predictions less extreme.

---

## Open items to confirm with the team

1. ~~D: fold boundaries~~ **Settled:** Ben's `member_d/folds.py` (PR #2, merged 7 Dec 2026) splits between days; `check_folds` verifies it.
2. **E (Ricky):** confirm the plan's metric definitions, in particular QLIKE computed on log errors as mean(exp(2e) - 2e - 1).
3. ~~A: classifier tuning~~ No longer applies: Brant builds a random forest under the revised plan.
4. ~~The 40-configuration budget~~ **Settled:** 40 configurations (timing run, 6 Dec 2026), within the plan's 10-40.
5. **Team:** state in the report that zero-volatility windows are excluded from scoring (Part 2, "Zero-volatility rows").
6. **A (Brant):** partial-window activity features with a coverage feature (80 % rule). Possible extra; not in the main result.

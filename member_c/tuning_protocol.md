# XGBoost Tuning Protocol

**Owner:** Member C · **Version:** 0.3 (budget confirmed at 40; stricter per-asset rule; default parameters still provisional) · **Code:** `member_c/xgb_protocol.py`

Every XGBoost model in the project follows this protocol, so that differences between results come from the
model setup or the features, not from how hard someone tuned. The default parameters are provisional until
the pooled search on real data (phase 2); they will then be replaced as described in section 1.

---

## Part 1: The rules

### 1. Who uses what

| Member | Model | What to use |
|---|---|---|
| A | XGBoost classifier | Full search (sections 3–4) with the classifier overrides in the code (`binary:logistic`, select on PR-AUC) |
| B | Lasso-features → XGBoost (side experiment) | `DEFAULT_PARAMS`, no search; tree count still by early stopping |
| C | Per-asset and plain pooled regression | Full search, pooled first, then the per-asset check (section 5) |
| D | Pooled with asset IDs / normalization, and leave-one-asset-out | Full search, same 40 configurations and budget as C |
| E | Ablation (4 feature sets) | `DEFAULT_PARAMS`, no search; tree count still by early stopping |

**Defaults, version 1.0 (phase 2):** the winner of the pooled search at H = 15 on **fold 1** (training January–February).
Fold 1's data ends before every validation month, so B and E can use one fixed parameter set in all folds
without any validation data having influenced it.

### 2. Fixed settings (never tuned)

| Setting | Value |
|---|---|
| Objective | `reg:squarederror` on y = log(RV + ε) |
| Selection metric | RMSE of y on the inner holdout |
| Tree method | `hist`, `max_bin = 256` |
| `gamma` (min split loss) | 0 |
| Max trees / early stopping | 5,000 trees, stop after 100 rounds without improvement |
| Threads | `n_jobs` fixed per machine and recorded in the log |
| Missing values | Leave as NaN (XGBoost learns where they go). Replace ±inf with NaN. Do **not** fill with 0. |
| Scaling | None for trees. Per-asset normalization only in D's setup. |

### 3. Inner holdout (inside each fold's training part)

1. Take the trading days in the fold's training part. The **last 20 %** of them (at least 5 days) are the inner holdout; the rest are the fit days.
   Pooled models split on the calendar of all assets; per-asset models on that asset's own days.
2. For each candidate configuration: train on fit days, early-stop on the holdout days, record holdout RMSE and the best tree count.
3. Pick the configuration with the lowest holdout RMSE.
4. **Refit** that configuration on the whole training part (fit + holdout days) with the tree count found in step 2 and no early stopping.
5. Score the refit model on the fold's validation month with E's metric functions.

The fold's validation month is **never** used to pick hyperparameter values or tree counts.

### 4. Search

- **Random search, 40 configurations**, drawn once with seed 4500. Configuration 0 is always `DEFAULT_PARAMS`.
- The **same 40 configurations** are used in every fold, horizon and setup (C's and D's).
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
  On a 10-core laptop the full pooled search costs about 3 h per horizon with ~80 features (about 9 h for H = 5, 15, 30).
  Any later change to the budget applies to every setup at once, never to one setup only.

### 5. Pooled first, then the per-asset check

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

Run the same procedure once on January–June: inner holdout = the last 20 % of those days (in June), refit, predict July.
No changes after that run. August (6 assets) is reported separately if the team agrees.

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

**The same 40 configurations everywhere.** Question 3 compares per-asset, plain pooled and D's pooled-with-IDs models.
If one setup got a bigger or luckier search, the comparison would measure tuning effort, not the setup. Fixed configurations and equal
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

**Fold-1 defaults for B and E.** B and E use one parameter set in every fold. If it were tuned on later data, it would already have
"seen" the validation months of earlier folds. Fold 1 ends in February, before every validation month.

**Seed noise.** `subsample` and `colsample_bytree` make training random. Measuring how much the score moves with the seed alone tells us
which differences in the results table are real and which are noise.

**NaN, not 0.** Rolling features are undefined at the start of a day or of an asset's history. Zero is a real value for volume
(a minute with no trades), so filling with 0 would confuse "unknown" with "no activity". XGBoost handles NaN natively.

**No scaling.** Trees split on thresholds, so rescaling a feature changes nothing. Only D's setup normalizes per asset, and that is
part of what is being tested.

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

1. **D:** your fold splitter puts the fold boundary between days, and the inner holdout here sits inside the training part it returns.
2. **E:** whether QLIKE gets a bias correction when ŷ is converted back to variance.
3. **A:** that classifier tuning uses PR-AUC on the inner holdout and handles class weights as a separate comparison (`scale_pos_weight`).
4. ~~The 40-configuration budget~~ **Settled:** 40 configurations for every setup (timing run, 6 Dec 2026).

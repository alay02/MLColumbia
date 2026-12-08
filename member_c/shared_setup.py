"""The team's common setup (revised plan "One Model per Person", v1, 7 Dec 2026) as Member C's pipeline uses it.

Main result of every model, per horizon H:
  features   the shared 45: Haocheng's 19 price/volatility features + Alay's 26 trading-activity features
  rows       valid target, all 45 features present (no filling), and not a zero-volatility row
  baseline   log_rv_H = log(realized volatility of the past H minutes + 1e-6)
  metrics    RMSE (main), MAE, R² vs baseline, QLIKE = mean(exp(2e) - 2e - 1), Spearman rank correlation,
             with e = y_true - y_pred on the log scale

Everything shared comes from Haocheng's code (PR #1, merged 8 Dec 2026):
  member_b.feature_table   load_feature_table() and FEATURES; y_H is already NaN on rows with an invalid target
                           or zero volatility in the next or previous H minutes (member_b.base_table.drop_zero_volatility)
  member_b.metrics         baseline_log_rv and regression_metrics
This module only adapts them to the pipeline: usable-row masks, row counts for the summary, and the metrics of
a model and of the baseline side by side.
"""

from member_b.feature_table import FEATURES, PRICE_VOL_FEATURES as _PRICE_VOL, load_feature_table
from member_b.metrics import baseline_log_rv
from member_b.metrics import regression_metrics as _team_metrics
from member_c.features_activity import ACTIVITY_FEATURES

PRICE_VOL_FEATURES = tuple(_PRICE_VOL)   # 19, Haocheng
SHARED_FEATURES = tuple(FEATURES)        # 45, the main feature table
assert len(PRICE_VOL_FEATURES) == 19 and SHARED_FEATURES == PRICE_VOL_FEATURES + tuple(ACTIVITY_FEATURES)

__all__ = ["PRICE_VOL_FEATURES", "SHARED_FEATURES", "baseline_log_rv", "load_feature_table", "regression_metrics",
           "row_counts", "usable_mask"]


def usable_mask(df, H, features, complete=True):
    """Rows a model may train on and be scored on at horizon H (df from load_feature_table).

    complete=True is the plan's rule for the main result: every feature in `features` present.
    complete=False keeps rows with missing features (XGBoost handles them natively): an optional extra.
    """
    mask = df[f"y_{H}"].notna().to_numpy()
    if complete:
        mask = mask & df[list(features)].notna().all(axis=1).to_numpy()
    return mask


def row_counts(df, H, features):
    """How many rows each rule removes, over the whole table (for the summary and the team chat)."""
    valid = df[f"target_valid_{H}"].to_numpy(dtype=bool)
    present = df[list(features)].notna().all(axis=1).to_numpy()
    return {"valid_targets": int(valid.sum()), "with_all_features": int((valid & present).sum()),
            "after_zero_volatility_rule": int(usable_mask(df, H, features).sum())}


def regression_metrics(y_true, y_pred, y_base):
    """The team's metrics for one model and for the baseline on the same rows, as one flat dict."""
    model = _team_metrics(y_true, y_pred, y_base)
    base = _team_metrics(y_true, y_base)
    out = {"rows": int(model["n"])}
    for key in ("rmse", "mae", "qlike", "rank_corr"):
        out[key] = float(model[key])
        out[f"baseline_{key}"] = float(base[key])
    out["r2_vs_baseline"] = float(model["r2_vs_baseline"])
    return out

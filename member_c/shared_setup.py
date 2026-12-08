"""The team's common setup (revised plan "One Model per Person", v1, 7 Dec 2026) as Member C's code applies it.

Main result of every model, per horizon H:
  features   the shared 45: Haocheng's 19 price/volatility features + Alay's 26 trading-activity features
  rows       valid target, all 45 features present (no filling), and not a zero-volatility row
  baseline   log_rv_H = log(realized volatility of the past H minutes + 1e-6), a column of the shared table
  metrics    RMSE (main), MAE, R² vs baseline, QLIKE = mean(exp(2e) - 2e - 1), Spearman rank correlation,
             with e = y_true - y_pred on the log scale

Stand-ins until Haocheng's shared code (PR #1) is merged and importable from the repo root:
  member_c/standin_price_vol.py  ->  member_b.features_price_vol   (unchanged copy of his file)
  zero_volatility                ->  his drop_zero_volatility
  regression_metrics             ->  his shared metric code
Each follows the plan's written definition; swap the imports when his versions land and rerun the checks.
"""

import numpy as np
import pandas as pd

from member_c.features_activity import ACTIVITY_FEATURES, add_activity_features
from member_c.standin_price_vol import add_price_vol_features, model_features

PRICE_VOL_FEATURES = tuple(model_features())                     # 19, Haocheng
SHARED_FEATURES = PRICE_VOL_FEATURES + tuple(ACTIVITY_FEATURES)  # 45, the main feature table
assert len(PRICE_VOL_FEATURES) == 19 and len(SHARED_FEATURES) == 45


def add_shared_features(df):
    """df with all 45 shared feature columns added (plus the helper columns rv_1, rv_5, rv_15, rv_30).

    Rows keep their order: the base table is already sorted by (asset, timestamp), which is the order
    Haocheng's function returns.
    """
    out = add_price_vol_features(df)
    if not (out["asset"].astype(str).to_numpy() == df["asset"].astype(str).to_numpy()).all() or \
            not out["timestamp"].equals(df["timestamp"].reset_index(drop=True)):
        raise ValueError("row order changed while adding price features: sort the table by (asset, timestamp)")
    return add_activity_features(out)


def zero_volatility(df, H):
    """True where the realized volatility of the next H or of the previous H minutes is exactly zero.

    Such rows have y (or the baseline) = log(1e-6) ≈ -13.8, about 7 below a typical value; the plan leaves
    them out of training and scoring. Needs rv_{H} from add_shared_features.
    """
    return ((df[f"rv_fwd_{H}"] == 0) | (df[f"rv_{H}"] == 0)).to_numpy()


def usable_mask(df, H, features, complete=True):
    """Rows a model may train on and be scored on at horizon H.

    complete=True is the plan's rule for the main result: every feature in `features` present.
    complete=False keeps rows with missing features (XGBoost handles them natively): an optional extra.
    """
    mask = df[f"target_valid_{H}"].to_numpy(dtype=bool) & ~zero_volatility(df, H)
    if complete:
        mask &= df[list(features)].notna().all(axis=1).to_numpy()
    return mask


def row_counts(df, H, features):
    """How many rows each rule removes, over the whole table (for the summary and the team chat)."""
    valid = df[f"target_valid_{H}"].to_numpy(dtype=bool)
    complete = valid & df[list(features)].notna().all(axis=1).to_numpy()
    usable = complete & ~zero_volatility(df, H)
    return {"valid_targets": int(valid.sum()), "with_all_features": int(complete.sum()),
            "after_zero_volatility_rule": int(usable.sum())}


def _rank_corr(a, b):
    ra, rb = pd.Series(a).rank().to_numpy(), pd.Series(b).rank().to_numpy()
    return float(np.corrcoef(ra, rb)[0, 1])


def regression_metrics(y_true, y_pred, y_base):
    """The plan's five metrics for one model and for the baseline, on the same rows."""
    y_true, y_pred, y_base = (np.asarray(v, dtype=float) for v in (y_true, y_pred, y_base))
    e, eb = y_true - y_pred, y_true - y_base
    out = {"rows": len(y_true)}
    for name, err, pred in (("", e, y_pred), ("baseline_", eb, y_base)):
        out[f"{name}rmse"] = float(np.sqrt(np.mean(err ** 2)))
        out[f"{name}mae"] = float(np.mean(np.abs(err)))
        out[f"{name}qlike"] = float(np.mean(np.exp(2 * err) - 2 * err - 1))
        out[f"{name}rank_corr"] = _rank_corr(y_true, pred)
    out["r2_vs_baseline"] = float(1 - np.sum(e ** 2) / np.sum(eb ** 2))
    return out

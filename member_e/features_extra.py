"""Additional features (Member E, Ricky). NOT part of the shared 45.

These are candidates for a separately named variant, not for the main run. They add the information the
EDA found missing from the shared 45: the time of day, scheduled Federal Reserve announcements, volatility
on previous days, and the size of one price tick relative to the price.

    from member_e.features_extra import add_extra_features, extra_features
    df = add_extra_features(load_feature_table())     # adds every column below
    cols = extra_features(horizon=15)                  # the inputs for a model at H = 15

Every feature at minute t uses only information available at t: the clock, the published FOMC calendar,
previous trading days of the same stock, and today's bars up to and including t.
check_no_lookahead() tests this by deleting later rows and recomputing.

Calendar
    cal_minutes_since_open    minute_of_session (0 at 9:30). For tree models.
    cal_minutes_to_close      389 - minute_of_session. Exactly collinear with the above; kept only to show it.
    cal_tod_HHMM              1 in the half hour starting at HH:MM (10:30 ... 15:30), else 0.
                              9:59-10:29 is the reference block. For linear models.
    cal_fomc_in_window_H      1 if the next H minutes contain the 14:00 bar of an FOMC statement day.
    cal_fomc_after            1 from 14:00 to the close on an FOMC statement day.
    cal_close_overlap_H       share of the forecast window (bars t+1 .. t+H) at or after 15:50 (bar 380), when
                              closing-auction imbalances are published and volatility ramps up. 0 for most
                              of the day; at H = 15 it rises from 1/15 at 15:35 to 10/15 at 15:44.

History (previous trading days of the same stock in the table)
    A day counts only if it has at least MIN_DAY_RETURNS valid one-minute returns.
    hist_log_rv_prev_day      log RV of the previous trading day.
    hist_log_rv_prev_lasthour log RV of the previous day's last hour (15:00-15:59), at least 40 returns.
    hist_log_rv_prev_5d       mean of daily log RV over the previous 5 trading days that count (at least 1).
    hist_log_rv_slope_5d      least-squares slope of daily log RV against the day number over the previous
                              5 trading days (at least 3 that count). Per trading day.
    hist_log_abs_gap          log(|log(today's first traded open / previous day's last traded close)| + 1e-4):
                              the size of the overnight move. NaN before today's first trade.

    hist_prev_curve_bNN       log RV of the previous trading day in half-hour block NN (00 = 9:30-9:59 ...
                              12 = 15:30-15:59), at least MIN_BLOCK_RETURNS returns per block. 13 columns:
                              yesterday's intraday volatility curve. Inputs to the curve PCA.
    hist_curve_pc1..3         principal-component scores of yesterday's curve. FITTED PER FOLD on the
                              training rows only (fit_curve_pca / apply_curve_pca), like a scaler. Signs are
                              fixed so that PC1 = overall level, PC2 > 0 = volatility rising through the day,
                              PC3 > 0 = a deeper U-shape (open and close high relative to midday).

Time of day x level (for linear models; trees find interactions themselves)
    ix_tod_HHMM               cal_tod_HHMM x hist_log_rv_prev_day: lets the daily shape depend on how volatile
                              the stock was yesterday (Andersen, Thyrsgaard and Todorov 2019 find the shape
                              varies with the level of volatility).
    ix_close_overlap_H        cal_close_overlap_H x hist_log_rv_prev_day.

Tick size
    tick_log_rel              log(0.01 / close at t): one cent relative to the current price.

Daily RV is sqrt(sum of squared one-minute returns) over the whole day, so its log is on a different scale
than log_rv_H. That shifts a linear model's intercept and nothing else.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

FOMC_STATEMENT_DAYS = ("2021-01-27", "2021-03-17", "2021-04-28", "2021-06-16", "2021-07-28")
FOMC_MINUTE = 270            # 14:00 is minute_of_session 270
CLOSE_RAMP_MINUTE = 380      # 15:50: closing-auction imbalance information starts
N_BLOCKS = 13                # half-hour blocks per day
MIN_BLOCK_RETURNS = 20
N_CURVE_PCS = 3
MIN_DAY_RETURNS = 300
MIN_LASTHOUR_RETURNS = 40
GAP_FLOOR = 1e-4
TOD_BLOCKS = tuple(range(2, 13))          # half-hour blocks 2..12 = 10:30 .. 15:30; block 1 is the reference


def _tod_name(block: int) -> str:
    m = 570 + 30 * block
    return f"cal_tod_{m // 60:02d}{m % 60:02d}"


TOD_FEATURES = tuple(_tod_name(b) for b in TOD_BLOCKS)
CALENDAR_LINEAR = TOD_FEATURES + ("cal_fomc_after",)        # plus cal_fomc_in_window_H
HISTORY_FEATURES = ("hist_log_rv_prev_day", "hist_log_rv_prev_lasthour", "hist_log_rv_prev_5d",
                    "hist_log_rv_slope_5d", "hist_log_abs_gap")
TICK_FEATURES = ("tick_log_rel",)
CURVE_BLOCK_FEATURES = tuple(f"hist_prev_curve_b{b:02d}" for b in range(N_BLOCKS))
CURVE_PC_FEATURES = tuple(f"hist_curve_pc{k}" for k in range(1, N_CURVE_PCS + 1))
IX_TOD_FEATURES = tuple(c.replace("cal_tod_", "ix_tod_") for c in TOD_FEATURES)
LEVEL_COLUMN = "hist_log_rv_prev_day"


def feature_groups(horizon: int) -> dict[str, list[str]]:
    """Named groups of extra inputs at this horizon (curve PCs must first be added per fold)."""
    return {
        "minute": ["cal_minutes_since_open"],
        "tod": list(TOD_FEATURES),
        "fomc": [f"cal_fomc_in_window_{horizon}", "cal_fomc_after"],
        "close": [f"cal_close_overlap_{horizon}"],
        "history": [c for c in HISTORY_FEATURES if c != "hist_log_rv_slope_5d"],
        "slope": ["hist_log_rv_slope_5d"],
        "tick": list(TICK_FEATURES),
        "curve": list(CURVE_PC_FEATURES),
        "interaction": list(IX_TOD_FEATURES) + [f"ix_close_overlap_{horizon}"],
    }


def extra_features(horizon: int, raw_minute: bool = False) -> list[str]:
    """The extra inputs for a linear model at this horizon (half-hour dummies, not the raw minute)."""
    cal = list(TOD_FEATURES) + [f"cal_fomc_in_window_{horizon}", "cal_fomc_after"]
    if raw_minute:
        cal = ["cal_minutes_since_open"] + cal
    return cal + list(HISTORY_FEATURES) + list(TICK_FEATURES)


def _daily_table(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (asset, trading day): daily and last-hour log RV, first open, last close."""
    ret = df["ret"].where(df["ret_valid"].astype(bool)) if "ret_valid" in df else df["ret"]
    tmp = pd.DataFrame({"asset": df["asset"].astype(str).to_numpy(), "session_date": df["session_date"].to_numpy(),
                        "minute": df["minute_of_session"].to_numpy(), "r2": ret.to_numpy() ** 2,
                        "ok": ret.notna().to_numpy(),
                        # actual trades only: open/close can be carried forward on minutes without a trade
                        "open": df["trade_open"].to_numpy(), "close": df["trade_close"].to_numpy()})
    tmp["r2_last"] = np.where(tmp["minute"] >= 330, tmp["r2"], np.nan)
    tmp["ok_last"] = tmp["ok"] & (tmp["minute"] >= 330)
    g = tmp.groupby(["asset", "session_date"], sort=True)
    day = pd.DataFrame({
        "rv2": g["r2"].sum(min_count=1), "n": g["ok"].sum(),
        "rv2_last": g["r2_last"].sum(min_count=1), "n_last": g["ok_last"].sum(),
        "last_close": g["close"].agg(lambda s: s.dropna().iloc[-1] if s.notna().any() else np.nan),
    }).reset_index()
    first_open = tmp.dropna(subset=["open"]).groupby(["asset", "session_date"]).agg(
        first_open=("open", "first"), first_open_minute=("minute", "first")).reset_index()
    day = day.merge(first_open, on=["asset", "session_date"], how="left")
    tmp["block"] = tmp["minute"] // 30
    blk = tmp.groupby(["asset", "session_date", "block"]).agg(r2=("r2", "sum"), n=("ok", "sum"))
    with np.errstate(divide="ignore"):
        blk["lrv"] = np.where(blk["n"] >= MIN_BLOCK_RETURNS, 0.5 * np.log(blk["r2"]), np.nan)
    blk.loc[~np.isfinite(blk["lrv"]), "lrv"] = np.nan
    curve = blk["lrv"].unstack("block").reindex(columns=range(N_BLOCKS))
    curve.columns = [f"curve_b{b:02d}" for b in range(N_BLOCKS)]
    day = day.merge(curve.reset_index(), on=["asset", "session_date"], how="left")
    with np.errstate(divide="ignore"):
        day["log_rv_day"] = np.where(day["n"] >= MIN_DAY_RETURNS, 0.5 * np.log(day["rv2"]), np.nan)
        day["log_rv_last"] = np.where((day["n"] >= MIN_DAY_RETURNS) & (day["n_last"] >= MIN_LASTHOUR_RETURNS),
                                      0.5 * np.log(day["rv2_last"]), np.nan)
    day.loc[~np.isfinite(day["log_rv_day"]), "log_rv_day"] = np.nan
    day.loc[~np.isfinite(day["log_rv_last"]), "log_rv_last"] = np.nan
    return day.sort_values(["asset", "session_date"]).reset_index(drop=True)


def _history(day: pd.DataFrame) -> pd.DataFrame:
    """Per (asset, day): features built only from earlier trading days of the same stock."""
    out = day[["asset", "session_date", "first_open", "first_open_minute"]].copy()
    g = day.groupby("asset")
    out["hist_log_rv_prev_day"] = g["log_rv_day"].shift(1)
    out["hist_log_rv_prev_lasthour"] = g["log_rv_last"].shift(1)
    out["prev_close"] = g["last_close"].shift(1)
    for b in range(N_BLOCKS):
        out[f"hist_prev_curve_b{b:02d}"] = g[f"curve_b{b:02d}"].shift(1)
    lags = np.column_stack([g["log_rv_day"].shift(k).to_numpy() for k in range(1, 6)])   # lag 1..5
    n_ok = np.isfinite(lags).sum(axis=1)
    x = -np.arange(1, 6, dtype=float)                       # day numbers -1 .. -5
    xm = np.where(np.isfinite(lags), x, np.nan)
    with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)     # rows with no valid lag: handled by n_ok below
        mean5 = np.nanmean(lags, axis=1)
        xc = xm - np.nanmean(xm, axis=1, keepdims=True)
        yc = lags - np.nanmean(lags, axis=1, keepdims=True)
        slope = np.nansum(xc * yc, axis=1) / np.nansum(xc * xc, axis=1)
    out["hist_log_rv_prev_5d"] = np.where(n_ok >= 1, mean5, np.nan)
    out["hist_log_rv_slope_5d"] = np.where(n_ok >= 3, slope, np.nan)
    return out


def add_extra_features(df: pd.DataFrame, horizons=(5, 15, 30)) -> pd.DataFrame:
    """Return a copy of df (sorted by asset, timestamp; complete minute grid) with the extra columns added."""
    out = df.copy()
    m = out["minute_of_session"].to_numpy().astype(int)
    out["cal_minutes_since_open"] = m.astype(float)
    out["cal_minutes_to_close"] = (389 - m).astype(float)
    block = np.maximum(m // 30, 1)
    for b in TOD_BLOCKS:
        out[_tod_name(b)] = (block == b).astype(float)
    fomc = out["session_date"].astype(str).isin(FOMC_STATEMENT_DAYS).to_numpy()
    for h in horizons:
        out[f"cal_fomc_in_window_{h}"] = (fomc & (m >= FOMC_MINUTE - h) & (m < FOMC_MINUTE)).astype(float)
    out["cal_fomc_after"] = (fomc & (m >= FOMC_MINUTE)).astype(float)
    for h in horizons:     # minutes of bars t+1 .. t+H that fall in [380, 389], as a share of H
        first, last = np.maximum(m + 1, CLOSE_RAMP_MINUTE), np.minimum(m + h, 389)
        out[f"cal_close_overlap_{h}"] = np.clip(last - first + 1, 0, None) / h

    hist = _history(_daily_table(out))
    keys = pd.DataFrame({"asset": out["asset"].astype(str).to_numpy(), "session_date": out["session_date"].to_numpy()})
    hist_rows = keys.merge(hist, on=["asset", "session_date"], how="left")
    for c in ("hist_log_rv_prev_day", "hist_log_rv_prev_lasthour", "hist_log_rv_prev_5d",
              "hist_log_rv_slope_5d") + CURVE_BLOCK_FEATURES:
        out[c] = hist_rows[c].to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        gap = np.abs(np.log(hist_rows["first_open"].to_numpy() / hist_rows["prev_close"].to_numpy()))
        out["hist_log_abs_gap"] = np.log(gap + GAP_FLOOR)
    known = m >= hist_rows["first_open_minute"].to_numpy()          # NaN compares False: unknown open
    out.loc[~known, "hist_log_abs_gap"] = np.nan

    with np.errstate(divide="ignore", invalid="ignore"):
        out["tick_log_rel"] = np.log(0.01 / out["close"].to_numpy())
    level = out[LEVEL_COLUMN].to_numpy()
    for c in TOD_FEATURES:
        out[c.replace("cal_tod_", "ix_tod_")] = out[c].to_numpy() * level
    for h in horizons:
        out[f"ix_close_overlap_{h}"] = out[f"cal_close_overlap_{h}"].to_numpy() * level
    new = [c for c in out.columns if c.startswith(("cal_", "hist_", "tick_", "ix_"))]
    out[new] = out[new].replace([np.inf, -np.inf], np.nan)
    return out


def fit_curve_pca(train_df: pd.DataFrame, n_components: int = N_CURVE_PCS) -> dict:
    """Fit the PCA of yesterday's intraday curve on TRAINING rows only.

    Each (asset, day) counts once, however many rows it has, and only if all 13 blocks are present.
    Returns the mean curve, the loadings (n_components x 13) and the share of curve variance per component.
    """
    curves = (train_df[["asset", "session_date", *CURVE_BLOCK_FEATURES]]
              .drop_duplicates(["asset", "session_date"]).dropna())
    C = curves[list(CURVE_BLOCK_FEATURES)].to_numpy()
    mean = C.mean(axis=0)
    _, sv, vt = np.linalg.svd(C - mean, full_matrices=False)
    load = vt[:n_components].copy()
    t = np.linspace(-1, 1, N_BLOCKS)
    if load[0].sum() < 0:                                  # PC1: level, positive loadings
        load[0] *= -1
    if n_components > 1 and load[1] @ t < 0:               # PC2: rising through the day
        load[1] *= -1
    if n_components > 2 and load[2] @ (t ** 2 - (t ** 2).mean()) < 0:   # PC3: U-shape
        load[2] *= -1
    return {"mean": mean, "loadings": load, "explained": (sv ** 2 / (sv ** 2).sum())[:n_components],
            "n_curves": len(C)}


def apply_curve_pca(df: pd.DataFrame, pca: dict) -> pd.DataFrame:
    """Scores of each row's previous-day curve on the fitted components (NaN if any block is missing)."""
    C = df[list(CURVE_BLOCK_FEATURES)].to_numpy()
    scores = (C - pca["mean"]) @ pca["loadings"].T
    return pd.DataFrame(scores, index=df.index, columns=list(CURVE_PC_FEATURES)[:scores.shape[1]])


def check_no_lookahead(df: pd.DataFrame, n_cuts: int = 6, seed: int = 42) -> None:
    """Delete every row after a random cut-off minute and check the extra features up to it do not change."""
    rng = np.random.default_rng(seed)
    full = add_extra_features(df)
    cols = [c for c in full.columns if c.startswith(("cal_", "hist_", "tick_", "ix_"))]
    ts = df["timestamp"].sort_values().unique()
    for cut in rng.choice(ts[len(ts) // 10:], size=n_cuts, replace=False):
        part = add_extra_features(df[df["timestamp"] <= cut])
        a = full.loc[full["timestamp"] <= cut, cols].to_numpy()
        b = part[cols].to_numpy()
        same = np.allclose(a, b, equal_nan=True)
        if not same:
            raise AssertionError(f"extra features changed when rows after {cut} were deleted")
    print(f"PASS no look-ahead: {len(cols)} extra columns unchanged after deleting later rows ({n_cuts} cut-offs)")

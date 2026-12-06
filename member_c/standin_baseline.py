"""Stand-in for Ricky's historical-volatility baseline, used only for quick comparisons in run summaries.

Forecast for the next H minutes = log(RV of the past H minutes + eps), where the past-H RV uses the
one-minute returns at t-H+1 ... t. Windows stay inside the day; any missing return makes it NaN.
Reported results must use Ricky's baseline files and metric functions.
"""

import numpy as np

from member_c.features_activity import _rolling

EPS = 1e-6  # Brant's provisional epsilon in y_H; change together with the team decision


def baseline_log_rv(df, H):
    """Array aligned to df: log(past-H realized volatility + EPS)."""
    ret = df["ret"].to_numpy(dtype=float)
    past_sum_sq = _rolling(ret ** 2, df["minute_of_session"].to_numpy(), H, "sum")
    return np.log(np.sqrt(past_sum_sq) + EPS)

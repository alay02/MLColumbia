"""Temporary fold splitter until Ben's real one arrives. Same interface Haocheng's code expects:

    for fold, train_mask, val_mask in standin_folds(df["timestamp"]):
        ...

Expanding monthly windows: fold m trains on every month before the validation month.
Boundaries are midnight, so they fall between trading days. Rows whose forward window crosses the
close have no valid target (Brant's table), so no training target overlaps a validation minute:
the overnight break is the gap of at least H minutes.

Replace with Ben's splitter for any result that is reported.
"""

import pandas as pd

TZ = "America/New_York"

# fold name -> (first validation day, first day after validation)
FOLDS = {
    "1": ("2021-03-01", "2021-04-01"),
    "2": ("2021-04-01", "2021-05-01"),
    "3": ("2021-05-01", "2021-06-01"),
    "4": ("2021-06-01", "2021-07-01"),
    "test": ("2021-07-01", "2021-08-01"),  # July: do not use until the team freezes all decisions
}
VALIDATION_FOLDS = ("1", "2", "3", "4")


def standin_folds(timestamps, folds=VALIDATION_FOLDS):
    """Yield (fold_name, train_mask, val_mask) as boolean Series aligned to timestamps."""
    for name in folds:
        start, end = (pd.Timestamp(d, tz=TZ) for d in FOLDS[name])
        yield name, timestamps < start, (timestamps >= start) & (timestamps < end)

"""Regression checks for time boundaries, shared inputs, and count failure."""
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from member_a import run_random_forest as rf
from member_d.folds import folds


class ProtocolTests(unittest.TestCase):
    def table(self):
        ts = pd.Series(pd.date_range("2021-01-01 10:00", "2021-08-02 10:00", freq="B",
                                     tz="America/New_York"))
        frame = pd.DataFrame({"asset": "A", "timestamp": ts})
        for column in rf.FEATURES + ["y_5", "y_15", "y_30"]:
            frame[column] = 1.0
        return frame

    def test_july_removed_before_all_splits(self):
        table = rf.validation_table(self.table())
        self.assertEqual(len(rf.FEATURES), 45)
        self.assertEqual(sum(f.startswith("act_") for f in rf.FEATURES), 26)
        self.assertTrue(table.timestamp.dt.month.le(6).all())
        for h in rf.EXPECTED_ROWS:
            for name, train, val in folds(table.timestamp, include_test=False):
                self.assertTrue(table.timestamp[val].dt.month.eq(int(name) + 2).all())
                fit, hold = rf.inner_masks(table, train, h)
                np.testing.assert_array_equal(fit | hold, train)
                self.assertFalse((fit & hold).any())
                self.assertLess(table.timestamp[fit].max(), table.timestamp[hold].min())
                self.assertLess(table.timestamp[hold].max(), table.timestamp[val].min())

    def test_counts_fail_before_reference_read_or_training(self):
        with patch.object(rf.pd, "read_parquet") as reader, patch.object(rf, "estimator") as model:
            with self.assertRaisesRegex(ValueError, "STOP"):
                rf.preflight(rf.validation_table(self.table()))
            reader.assert_not_called()
            model.assert_not_called()

    def test_shared_missing_feature_row_is_ineligible(self):
        frame = rf.validation_table(self.table())
        frame.loc[0, "act_log_volume"] = np.nan
        for h in rf.EXPECTED_ROWS:
            self.assertEqual(len(rf.horizon_rows(frame, h)), len(frame) - 1)

    def test_prediction_verification_rejects_july(self):
        p = pd.DataFrame({"asset": ["A"] * 3,
                          "timestamp": pd.to_datetime(["2021-07-01"] * 3).tz_localize("America/New_York"),
                          "horizon": [5, 15, 30], "fold": ["test"] * 3, "model": "rf",
                          "setup": "pooled", "variant": "main", "y_pred": 0.0})
        with patch.object(rf, "load_predictions", return_value=p):
            with self.assertRaises(AssertionError):
                rf.verify_predictions(rf.validation_table(self.table()), "unused")


if __name__ == "__main__":
    unittest.main()

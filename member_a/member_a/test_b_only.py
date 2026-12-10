import unittest
from types import SimpleNamespace
import numpy as np
import pandas as pd
from member_a.run_random_forest import FEATURES, candidate_configs, model_params
from member_b.features_price_vol import add_price_vol_features, model_features
from member_d.folds import folds, inner_holdout_days

class BOnlyTests(unittest.TestCase):
    def test_exact_b_inputs_and_exhaustive_search(self):
        self.assertEqual(FEATURES, model_features())
        self.assertEqual(len(FEATURES), 19)
        self.assertFalse(any(f.startswith('act_') for f in FEATURES))
        configs = candidate_configs()
        self.assertEqual(len(configs), 27)
        self.assertEqual(len({(c['min_samples_leaf'], c['max_features'], c['max_depth']) for c in configs}), 27)
        params = model_params(configs[0], 500000, SimpleNamespace(trees=300,jobs=8))
        self.assertTrue(params['bootstrap'])
        self.assertIsNone(params['max_samples'])

    def test_july_is_test_only_and_inner_training_precedes_it(self):
        ts=pd.Series(pd.date_range('2021-01-01','2021-08-15',freq='B',tz='America/New_York'))
        items=list(folds(ts,include_test=True))
        self.assertEqual([x[0] for x in items],['1','2','3','4','test'])
        for name,train,val in items:
            self.assertFalse(ts[train].dt.month.ge(7).any())
            self.assertTrue(ts[val].dt.month.eq(7 if name=='test' else int(name)+2).all())
            fit,hold=inner_holdout_days(ts[train].dt.date)
            self.assertLess(max(fit),min(hold))
            self.assertLess(pd.Timestamp(max(hold)),pd.Timestamp('2021-07-01'))

    def test_causal_and_daily_reset(self):
        parts=[]
        for day in ['2021-01-04','2021-01-05']:
            ts=pd.date_range(day+' 09:30',periods=65,freq='min',tz='America/New_York')
            price=100*np.exp(np.arange(65)*0.001)
            parts.append(pd.DataFrame({'asset':'A','timestamp':ts,'ret':0.001,'high':price*1.01,'low':price*.99,'close':price}))
        raw=pd.concat(parts,ignore_index=True)
        first=add_price_vol_features(raw)
        changed=raw.copy(); future=changed.timestamp>pd.Timestamp('2021-01-04 10:15',tz='America/New_York')
        changed.loc[future,['ret','high','low','close']]*=2
        second=add_price_vol_features(changed)
        np.testing.assert_allclose(first.loc[~future,FEATURES],second.loc[~future,FEATURES],equal_nan=True)
        self.assertTrue(first.loc[65:93,'log_rv_30'].isna().all())

if __name__=='__main__':unittest.main()

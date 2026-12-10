"""Use only Member B's 19 price/volatility inputs; no Member C imports."""
from pathlib import Path
import numpy as np
import pandas as pd
from member_b.base_table import drop_zero_volatility
from member_b.features_price_vol import add_price_vol_features, model_features

FEATURES = model_features()
PRICE_VOL_FEATURES = FEATURES.copy()

def load_feature_table(path: Path | str):
    raw = pd.read_csv(path, low_memory=False)
    raw['timestamp'] = pd.to_datetime(raw.timestamp, utc=True).dt.tz_convert('America/New_York')
    # Restrict before generating features. August never enters this experiment.
    df = raw.loc[raw.timestamp.ge(pd.Timestamp('2021-01-01', tz='America/New_York')) &
                 raw.timestamp.lt(pd.Timestamp('2021-08-01', tz='America/New_York'))].copy()
    df['asset'] = df.asset.astype(str)
    df['session_date'] = df.timestamp.dt.date
    if df.duplicated(['asset', 'timestamp']).any():
        raise ValueError('Duplicate base-table key')
    for h in (5, 15, 30):
        flag = df[f'target_valid_{h}']
        if not pd.api.types.is_bool_dtype(flag):
            flag = flag.astype(str).str.lower().map({'true': True, 'false': False})
        if flag.isna().any():
            raise ValueError('Unknown target-valid flag')
        df[f'y_{h}'] = df[f'y_{h}'].where(flag)
    df = add_price_vol_features(df)
    df[FEATURES] = df[FEATURES].replace([np.inf, -np.inf], np.nan)
    return drop_zero_volatility(df)

Base table from Brant (data pipeline), all 17 assets.

- File: `trade_data.csv.gz` (gzip CSV, 103 MB), attached to the GitHub release `data-v1`
- 873,210 rows × 53 columns; one row per (asset, timestamp), regular hours 9:30–15:59 ET, complete minute grid per day
- SHA256: `6b0ff2de10cf1b951f8fc876e870697a7cb22c905bdf615c3ebac20d7e8afcd9`

**Provisional:** ε = 1e-6 in `y_5`, `y_15`, `y_30` until the team settles Decision 1. Targets are not final.

**Never use as features:** `rv_fwd_*`, `y_*`, `target_valid_*`, `source_edge_unavailable`.

Download and check (run from the repo root):

```bash
gh release download data-v1 --repo alay02/MLColumbia --dir data
shasum -a 256 data/trade_data.csv.gz
```

Load:

```python
import pandas as pd
df = pd.read_csv("data/trade_data.csv.gz", low_memory=False)
df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True).dt.tz_convert("America/New_York")
```

Empty fields mean missing; do not fill them all with 0. The data file itself is git-ignored; only this README is committed.

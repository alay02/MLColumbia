# Member A — B19 Random Forest

This directory preserves the standalone Member A experiment, including its own Python package (`member_a/`) and shared B/D dependencies. Run commands from this directory.

## Completed validation

`results_validation_H15_H30/` contains the completed H15/H30 March–June validation: 216 search fits, 8 refits, 300 trees, 8 workers, and 19 Member B price/volatility features. July was excluded before training and was not scored.

| Horizon | RF RMSE | Baseline RMSE | MSE improvement |
|---|---:|---:|---:|
| H15 | 0.295933 | 0.345015 | 26.43% |
| H30 | 0.258741 | 0.291390 | 21.15% |

Scores combine all four validation folds. Detailed metrics, predictions, search logs, checkpoints and the completion manifest are included.

## Reproduce validation only

Place `trade_data.csv.gz` and `feature_table_Jan_Jul_B19.parquet` in a local `data/` directory. Raw data, prepared tables, virtual environments and caches are excluded from Git.

```sh
cd member_a
uv sync --frozen
uv run python -m unittest -v member_a.test_b_only
uv run python -m member_a.run_validation_only --data data/trade_data.csv.gz --prepared-table data/feature_table_Jan_Jul_B19.parquet --output-dir results_validation_H15_H30 --trees 300 --jobs 8
```

## Historical files

`results/` and `logs/rf_b19_full_snapshot.log` are partial historical full-protocol snapshots, not completed H15/H30 validation results. `README_zh.txt` describes that earlier full protocol, including July testing; it does not describe the scope of the completed validation-only run. Use the validation-only command above for this hand-in.

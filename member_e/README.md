# Member E (Ricky): PLS (main model) and PCR (comparison)

Pooled over all stocks, the 45 shared features, H = 5 / 15 / 30, folds 1-4. One command, from the repo root:

    uv run python -m member_e.pipeline --model both --horizons 5 15 30 --publish

- `pipeline.py`: search on the inner holdout, refit, self-checks, tables, figures, prediction files. Details in its docstring.
- `test_pipeline.py`: `uv run pytest member_e/test_pipeline.py`.
- `preds/`: the hand-in files `E_pls_pooled_main_H{5,15,30}.parquet`. Run outputs (summary.md, tables, PCR files) go to `results/` (git-ignored).
- `figures/`: `pls_*.png` from the pipeline; `eda_*.png` from `eda.ipynb`.

PCR grid widened from 1-30 to 1-45 because the chosen k sat at the upper edge in 7 of 12 fold-horizon cases; PLS grid unchanged.

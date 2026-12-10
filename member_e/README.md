# Member E (Ricky): PLS (main model) and PCR (comparison)

Pooled over all stocks, the 45 shared features, H = 5 / 15 / 30, folds 1-4. One command, from the repo root:

    uv run python -m member_e.pipeline --model both --horizons 5 15 30 --publish

- `pipeline.py`: search on the inner holdout, refit, self-checks, tables, figures, prediction files. Details in its docstring.
- `test_pipeline.py`: `uv run --with pytest pytest member_e/test_pipeline.py`.
- `preds/`: the hand-in files `E_pls_pooled_main_H{5,15,30}.parquet`. Run outputs (summary.md, tables, PCR files) go to `results/` (git-ignored).
- `figures/`: `pls_*.png` from the pipeline; `eda_*.png` from `eda.ipynb`.

PCR grid widened from 1-30 to 1-45 because the chosen k sat at the upper edge in 7 of 12 fold-horizon cases; PLS grid unchanged.

## Variants (Stage 2)

    uv run python -m member_e.pipeline --stage2

Runs every feature-set variant at H = 15 (main re-scored, tod, tod_close, cal, hist, hist_cal, hist_cal_ix, the four
hist_cal leave-one-group-out variants, hist_cal_rawdummies) and main + hist_cal at H = 5 and 30, both models. Extra
features come from `features_extra.add_extra_features` on the full table; all variants and main are scored on the
same common rows (target and every hist_cal_ix column present). k grid 1..p per variant (k = p is OLS, selectable).

Scaling: StandardScaler on every column, as in Stage 1. `hist_cal_rawdummies` (H = 15 only) centers the 0/1 columns
(`cal_tod_*`, `cal_fomc_*`) without dividing by their std, as a robustness check.

Reports in `member_e/report/`: `variants_H*.md`, `ladder_H*.md`, `slices_H*.md`, `practical_k.md`, `sparsity.md`,
`fomc.md`, `rows.md`, `hyperparameters_variants.csv`, plus Stage 1's `stage1_summary.md` and
`stage1_hyperparameters.csv`. Variant predictions go to `results/stage2/preds/` (git-ignored) and are not
published; the main re-score is named `main_common` there.

## Published variant (not part of the team comparison unless the team decides so)

`preds_variants/E_pls_pooled_hist_cal_H{5,15,30}.parquet`: PLS on the 45 shared features + history + time-of-day +
closing-overlap + FOMC columns (`variant="hist_cal"`), folds 1-4, shared prediction format. Written by

    uv run python -m member_e.pipeline --publish-variants     # after --stage2; validates, then copies

It lives in its own folder so a merge over `member_e/preds/` (the hand-in, `variant="main"`) never picks it up.
It covers fewer rows than main (440,107 / 427,872 / 407,628: history drops each stock's first trading day), so
compare it with main only on its own rows (`report/variants_H*.md`). The main result in `preds/` is unchanged.

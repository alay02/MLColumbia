# Member A: shared-feature Random Forest validation

This is the team's pooled Random Forest hand-in on all **45 shared features**.
Read [HAND_IN.md](HAND_IN.md) for results, settings and limitations. The three
prediction files are in `preds/`; machine-readable audits and metrics are in `results/`.

Use the unchanged environment at the repository root:

```sh
uv sync --locked
uv run python -m unittest -v member_a.test_protocol
uv run python -m member_a.verify_hand_in --data data/trade_data.csv.gz
```

The verifier rebuilds the shared feature table from the raw input and recomputes
the metrics without training or using July predictions. Obtain the base table
as described in the repository's `data/README.md`. Data and local caches are not
part of this hand-in.

To retrain, first preserve/move aside the published `member_a/results/` and
`member_a/preds/`, and any local `member_a/.cache/` from a previous run. Then run:

```sh
uv run python -m member_a.run_random_forest --data data/trade_data.csv.gz --prepare-only
uv run python -m member_a.run_random_forest --data data/trade_data.csv.gz --jobs 8
```

There is no July/test option. Preflight aborts before fitting if any expected
count or Member B validation key differs. The training runner records byte-level
data/source/environment hashes and refuses to resume incompatible outputs
(including source line-ending changes); use a fresh results/cache directory in
that case. It checkpoints completed candidates and refits for same-protocol resumes.

Shared code is imported from the repository root. No shared package copies,
nested environment definitions, or nested lock files are included. The old
19-feature experiment remains on the old `member-a` branch and is not this hand-in.

# Decision: Big-Vul GPU run

> English translation of [`QUYET_DINH_GPU_BIGVUL.md`](QUYET_DINH_GPU_BIGVUL.md). The original is kept unchanged because
> `../bigvul_gpu/gpu.lock.json` records its SHA-256.

- Written: 12 Dec 2026, before reading the TF-IDF result of the multi-donor design (at the time of writing, that scoring run was running in the background and nobody had seen its result).
- Decided by: the student. The supervisor had delegated the decision because they were busy.

## Decision

Run **UniXcoder** for the Big-Vul pilot, **one-donor design**, using exactly the locked design:
- `design.json` with SHA-256 `75f49855171542dd57aca4bbd340388cf9644a2e25898b924b7b5b7ec30e20b6`;
- 2 arms (exposed, control), seed 42;
- the `UNIX` configuration and `fit_unixcoder` from `base/fit.py` (same as the Devign pilot), pretrained checkpoint `microsoft/unixcoder-base-nine` at revision `5f0dc256eb0904af496d427451da5d7f90261676`;
- scoring with exactly the functions of `bigvul/score_cpu.py` (`evaluate_cohort`, `donor_baseline`, `rank_strata`), paired cluster-bootstrap CI, 1,000 draws, seed 42.

The primary metric is unchanged from the Big-Vul protocol: ROC-AUC of the exposed arm minus the control arm over all anchors. The main secondary metric is the mean within-commit AUC over commits that still have both labels.

## Rationale

UniXcoder is the main model of the Devign pilot, so the Devign–Big-Vul comparison must use the same model. This decision is **not based** on the sign or significance of the TF-IDF result, as `bigvul/protocol.json` requires.

## Known at decision time

- TF-IDF result of the one-donor design: ΔAUC +0.0004 [−0.0086, +0.0075].
- All Devign results so far (pilot, formatting cue, TF-IDF R2).

## Later

Whether to run UniXcoder on the multi-donor design is not decided yet; it will be weighed later against cost and sample size.

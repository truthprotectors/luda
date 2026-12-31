# ZeRO-1 / ZeRO-2 optimizer-state sharding — implementation report

Date: 2026-12-07 · Commit: `3c5386b` ("ZeRO-1/ZeRO-2 optimizer-state sharding")

## What was built

**`luda/zero.py` — `ZeroOptimizer`** (new): an AdamW-compatible optimizer that shards
optimizer state across data-parallel ranks, following the spec:

- All trainable parameters (`mlx.utils.tree_flatten(model.trainable_parameters())`) are
  flattened into ONE contiguous fp32 buffer, zero-padded to a multiple of `world_size`.
  Rank *r* owns the slice `[r*S, (r+1)*S)` with `S = ceil(N/world)`; each rank keeps fp32
  `m` and `v` of size `S` only — never the full-size moments.
- **stage=1**: gradients are all-reduced with mean semantics (same as
  `dist.average_gradients`), then each rank runs AdamW only on its own parameter slice.
- **stage=2**: the flattened gradient is `reduce_scatter`ed with `op="mean"`
  (mean = sum/world, fp32 accumulation in LCCL), so a rank only ever receives its own
  gradient slice.
- After the local AdamW step, updated slices are `all_gather`ed (rank-major) so every
  rank ends the step with the full, identical parameters, which are unflattened back into
  the model (`model.update`), preserving original shapes/dtypes.
- AdamW math replicates `mlx.optimizers.AdamW` exactly: decoupled weight decay applied to
  the parameter before the Adam update, same betas/eps, optional bias correction with the
  step incremented before `apply_single` reads it (mlx's convention), lr cast to fp32.
  `learning_rate` accepts a float or a schedule callable of the step (e.g. the
  warmup+cosine from `train.py`); the schedule is evaluated at the pre-increment step,
  like mlx.
- Gradient-norm clipping on the **global** norm: each rank sums squares over its slice,
  one scalar `all_reduce` (sum), then `scale = min(clip/(norm+1e-6), 1)`, matching
  `optim.clip_grad_norm`'s formula.
- `state_dict()`/`load_state_dict()` handle **only the local shard** (`m`, `v`, `step`) —
  one file per rank (`optimizer.rank<r>.safetensors`), so checkpoints shrink by
  construction.
- World size 1 takes no collectives at all; multi-rank works through
  `LUDA_COLLECTIVES=lccl` (`env_comm`) and through the mx.distributed ring fallback.

**`luda/dist.py`**: added `reduce_scatter(x, op="mean")` — LCCL env-comm path plus a
ring fallback (`all_sum` then contiguous slice; identity at world 1), mirroring the
existing wrapper style.

**`luda/train.py`** (wire-in, `TrainConfig.zero: int = 0`):
- `zero=0` keeps the previous behavior; the previous code paths are untouched
  (gradient averaging + clipping stay in the step loop, full-replica AdamW,
  single `optimizer.safetensors` checkpoint, rank-0-broadcast resume).
- `zero=1`/`2` constructs `ZeroOptimizer` (same schedule/weight_decay, `clip=cfg.clip`,
  `comm_dtype` from `comm_bf16` — gradient collectives only, parameter all_gather stays
  fp32); gradient averaging/clipping move inside the optimizer step; checkpoints write
  `optimizer.rank<r>.safetensors` from every rank (rank 0 still writes the shared
  adapters/state.json); resume has every rank load its own shard (step is combined with a
  `max` all-reduce, not sum, since every rank reads the same `state.json`).
- `--zero` appears automatically via the existing dataclasses-fields argparse loop.

**`tests/test_zero.py`** (new, 13 tests):
- world 1: stage 1 and 2 vs `mlx.optimizers.AdamW` after 5 steps (tiny `nn.Module`,
  cosine-decay schedule callable, nondefault betas/weight_decay), parametrized over
  `bias_correction` False/True — within 1e-5; also lr-schedule value and step parity.
- world 1: clip equivalence vs manual `optim.clip_grad_norm` + AdamW, stages 1/2.
- checkpoint round trip: 5 steps → save shard → fresh `ZeroOptimizer` + model at the
  step-5 weights → load → 2 more steps == uninterrupted 7 steps.
- multi-process (spawned LCCL jobs on 127.0.0.1 exactly like `tests/test_lccl.py`):
  worlds **2 and 3** × stages **1 and 2** — each rank gets different data (real
  forward/backward), 5 steps, final params match a single-process reference that
  averages the same per-rank gradients (within 1e-5); each rank's moments hold exactly
  `ceil(N/world)` elements (N=58 exercises padding at world 3); plus a world-2 stage-2
  run with global-norm clipping, and a 2-rank `save_checkpoint`/`load_checkpoint` round
  trip through `luda.train` asserting per-rank shard files and no full optimizer file.

## Test commands and results

Environment: Python 3.12 venv at `.venv`; `pip install mlx numpy pytest` plus, because of
Linux wheel gaps (see "Environment notes"), `mlx-cpu==0.32.5`, `mlx_lm`, `gguf`, and
`clang==18.1.8` + `libclang==18.1.1` (venv-local only; nothing system-wide).

Baseline gate (the task's precondition command):

    python -m pytest -q tests/test_lccl.py tests/test_core.py
    → 50 passed, 1 skipped in 26.76s

New feature tests:

    python -m pytest -q tests/test_zero.py
    → 13 passed in ~1.2s   (each multi-rank job also asserts all spawned ranks exit 0)

Full suite (final state of the repo):

    export LD_LIBRARY_PATH="$PWD/.venv/lib/python3.12/site-packages/clang/native:${LD_LIBRARY_PATH}"
    python -m pytest -q tests
    → 206 passed, 319 skipped in 29.2s     (0 failures)

The 319 skips are the pre-existing Metal/macOS-only tests. Without the `LD_LIBRARY_PATH`
above, `tests/ludacc/test_ludacc.py` fails to *collect* (no libclang for the pre-existing
JIT-compiler tests) — see below; this is unrelated to the ZeRO change.

## Environment notes (pre-existing gaps I had to close, honestly listed)

- Stock `pip install mlx` on Linux installs a wheel that links `libmlx.so` but does not
  ship it (`RUNPATH=$ORIGIN/lib`, file missing). The companion package **`mlx-cpu`** (the
  `mlx[cpu]` extra) provides it. Without this, nothing MLX imports.
- `tests/test_core.py` needs `mlx_lm`; `tests/test_lublas.py` needs `gguf`;
  `tests/ludacc/test_ludacc.py` needs clang python bindings + libclang (`clang==18.1.8`
  with `libclang==18.1.1`; bindings 19+ are incompatible with the libclang 18 wheel).
  These are test-only prerequisites of the existing suite; the feature itself adds no
  dependencies beyond mlx/numpy/pytest.
- Also added a root `.gitignore` (`.venv/`, `__pycache__/`, `*.pyc`) so the venv stays
  out of the repo; `git add -A` then stages only the 5 intended files.

## Known numerical nuance (not a failure, but worth knowing)

With `clip>0`, the ZeRO global norm is a single sum over each rank's flat slice
(per the spec: slice sum-of-squares + scalar all-reduce), whereas
`optim.clip_grad_norm` sums per-tensor then accumulates over the tree. The two norms
differ by ~2e-7 relative (fp32 summation order). In an unstable toy training run this
amplifies chaotically: an 8-step `tiny_llama` run with default `clip=1.0` ends with
params ~5e-5 apart and losses ~6e-4 apart between `zero=0` and `zero=1`. With `clip=0`
the trajectories are **bitwise identical** (max param diff 0.0). Isolated checks confirm
the clip math itself matches to 7e-8 over 3 steps, and the world-1 clip test stays
within 1e-5 over 5 steps. In real LoRA training (lr≈1e-5, clip rarely active, stable
dynamics) this noise floor is far below run-to-run variation; multi-rank ZeRO cannot
reproduce per-tensor grouping anyway, so nothing is planned here.

## What is NOT covered / uncertain

- `comm_dtype=mx.bfloat16` (from `--comm-bf16`) is plumbed through for the gradient
  collectives in zero mode but has **no test** (all tests run fp32).
- Multi-rank resume is tested at the `save_checkpoint`/`load_checkpoint` level
  (2-rank LCCL job) but not as a full end-to-end multi-rank `luda train --resume`
  (that would need the whole mlx_lm LoRA stack spawned across ranks; the train-loop
  resume branch is short and reuses the tested load path).
- `zero` combined with `--balance` (re-splitting) and with the thermal sit-out path has
  no dedicated test; both only change *which/how many* rows produce token-weighted
  gradients, which the zero path treats uniformly.
- No performance work: stage 2's benefit (halved optimizer-step communication) is real
  on paper but was not benchmarked on the 4-Mac fleet; correctness was the goal.

## Verification beyond the test suite

End-to-end smoke (throwaway script, not committed): `luda.train.train` on `tiny_llama`
at world 1 with `zero=1` and `zero=2`, incl. `stop_at` + `--resume` — resumed run
matches uninterrupted (allclose 1e-5), and the checkpoint dir contains
`optimizer.rank0.safetensors` and *no* `optimizer.safetensors`.

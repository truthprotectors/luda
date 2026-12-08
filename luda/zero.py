"""ZeRO-1/ZeRO-2 optimizer-state sharding for the LUDA data-parallel trainer.

All trainable parameters are flattened into one contiguous fp32 buffer, padded to a
multiple of world_size; rank r owns the slice [r*S, (r+1)*S) and keeps AdamW moments
(m, v) for that slice only. Stage 1 all-reduces gradients exactly like plain data
parallel, then shards the optimizer step; stage 2 reduce-scatters the flattened
gradient so a rank only ever materializes its own slice. Updated slices are
all-gathered after the step, so every rank ends with the full, identical parameters.
"""

from __future__ import annotations

import mlx.core as mx
from mlx.utils import tree_flatten, tree_unflatten

from . import dist


class ZeroOptimizer:
    """AdamW with sharded optimizer state (ZeRO stage 1 or 2).

    Numerically matches mlx.optimizers.AdamW (same lr, betas, eps, weight_decay and
    bias correction) on the averaged gradient. ``learning_rate`` may be a float or a
    schedule callable of the step, like mlx optimizers accept.
    """

    def __init__(self, learning_rate, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01,
                 bias_correction=False, stage=1, clip=0.0, comm_dtype=None):
        if stage not in (1, 2):
            raise ValueError(f"stage must be 1 or 2, got {stage}")
        self._lr_config = learning_rate
        self.betas = tuple(betas)
        self.eps = eps
        self.weight_decay = weight_decay
        self.bias_correction = bias_correction
        self.stage = stage
        self.clip = clip
        self.comm_dtype = comm_dtype   # wire dtype for gradient collectives only (e.g. mx.bfloat16)
        self._initialized = False

    # ---- layout ---------------------------------------------------------

    def init(self, parameters):
        """Build the flat fp32 master copy and zero moments from a parameter tree."""
        flat = tree_flatten(parameters)
        self._keys = [k for k, _ in flat]
        self._shapes = [v.shape for _, v in flat]
        self._dtypes = [v.dtype for _, v in flat]
        self._cum = [0]
        for _, v in flat:
            self._cum.append(self._cum[-1] + v.size)
        self._n = self._cum[-1]
        world = dist.world_size()
        self._shard = -(-self._n // world)   # ceil(n / world)
        self._flat = _cat_fp32([v for _, v in flat], self._shard * world)
        self._m = mx.zeros(self._shard, dtype=mx.float32)
        self._v = mx.zeros(self._shard, dtype=mx.float32)
        self._step = 0
        self._lr_value = mx.array(self._lr(0))
        self._initialized = True
        return self

    def _lr(self, step: int):
        cfg = self._lr_config
        return cfg(mx.array(step, mx.uint64)) if callable(cfg) else cfg

    def _grad_vector(self, gradients) -> mx.array:
        flat = tree_flatten(gradients)
        if [k for k, _ in flat] != self._keys:
            raise ValueError("gradient tree does not match the parameter layout")
        return _cat_fp32([g for _, g in flat], self._shard * dist.world_size())

    def _unflatten(self, vec):
        out = []
        for i, key in enumerate(self._keys):
            off, end = self._cum[i], self._cum[i + 1]
            out.append((key, vec[off:end].reshape(self._shapes[i]).astype(self._dtypes[i])))
        return tree_unflatten(out)

    # ---- mlx-style surface used by train.py ------------------------------

    @property
    def state(self):
        return {"step": mx.array(self._step, mx.uint64), "learning_rate": self._lr_value,
                "m": self._m, "v": self._v}

    @property
    def step(self) -> int:
        return self._step

    @property
    def learning_rate(self):
        return self._lr_value

    def update(self, model, gradients):
        if not self._initialized:
            self.init(model.trainable_parameters())
        rank, world = dist.rank(), dist.world_size()
        s0 = rank * self._shard

        grad = self._grad_vector(gradients)
        if self.comm_dtype is not None:
            grad = grad.astype(self.comm_dtype)
        if self.stage == 1:
            if world > 1:
                grad = dist.all_reduce(grad, "mean")   # same mean semantics as dist.average_gradients
            g = grad[s0:s0 + self._shard]
        else:
            if world > 1:
                g = dist.reduce_scatter(grad, "mean")  # this rank's slice of the mean gradient
            else:
                g = grad
        if self.comm_dtype is not None:
            g = g.astype(mx.float32)

        if self.clip > 0:
            total_sq = dist.all_reduce(g.square().sum())   # global norm from per-rank slice sums
            g = g * mx.minimum(self.clip / (mx.sqrt(total_sq) + 1e-6), 1.0)

        lr = mx.array(self._lr(self._step)).astype(mx.float32)   # schedule at the pre-increment step, like mlx
        self._lr_value = lr
        self._step += 1                                          # mlx increments step before apply_single reads it
        b1, b2 = self.betas

        p = self._flat[s0:s0 + self._shard]
        if self.weight_decay != 0:
            p = p * (1 - lr * self.weight_decay)                 # AdamW decoupled decay, as mlx.optimizers.AdamW
        m = b1 * self._m + (1 - b1) * g
        v = b2 * self._v + (1 - b2) * mx.square(g)
        self._m, self._v = m, v
        if self.bias_correction:
            t = self._step
            p = p - (lr / (1 - b1 ** t)) * m / (mx.sqrt(v) * mx.rsqrt(1 - b2 ** t) + self.eps)
        else:
            p = p - lr * m / (mx.sqrt(v) + self.eps)

        if world > 1:
            p = mx.reshape(dist.all_gather(p), (-1,))   # each rank contributes its slice; all end identical
        self._flat = p
        model.update(self._unflatten(p))

    # ---- checkpointing (local shard only) ---------------------------------

    def state_dict(self):
        """This rank's shard: moments for its slice plus the step (world_size files total)."""
        if not self._initialized:
            raise RuntimeError("ZeroOptimizer is not initialized; call init() or update() first")
        return {"m": self._m, "v": self._v, "step": mx.array(self._step, mx.uint64)}

    def load_state_dict(self, state):
        if not self._initialized:
            raise RuntimeError("ZeroOptimizer is not initialized; call init() before load_state_dict()")
        m, v = state["m"], state["v"]
        if m.size != self._shard or v.size != self._shard:
            raise ValueError(f"shard size mismatch: got m={m.size}, v={v.size}, expected {self._shard}")
        self._m, self._v = m.astype(mx.float32), v.astype(mx.float32)
        self._step = int(state["step"])
        self._lr_value = mx.array(self._lr(self._step))


def _cat_fp32(arrays, total: int) -> mx.array:
    """Concatenate flattened arrays into one fp32 vector of exactly ``total`` elements (zero-padded)."""
    parts = [a.reshape(-1).astype(mx.float32) for a in arrays]
    pad = total - sum(p.size for p in parts)
    if pad:
        parts.append(mx.zeros(pad, dtype=mx.float32))
    if not parts:
        return mx.zeros(0, dtype=mx.float32)
    return mx.concatenate(parts) if len(parts) > 1 else parts[0]

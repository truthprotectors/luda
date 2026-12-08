"""Data-parallel LoRA/QLoRA trainer across Macs (milestone 1).

Every rank loads the model, gets 1/world of the data, computes token-weighted
gradients, LUDA all-reduces them, and all ranks step the same optimizer.
"""

from __future__ import annotations

import json
import os
import math
import time
from dataclasses import dataclass, asdict, field
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from functools import partial

from mlx.utils import tree_map, tree_flatten, tree_unflatten

from . import dist
from .data import Dataset
from .lora import apply_lora, save_adapters, trainable_count
from .runtime import memory_stats, reset_peak_memory
from .prof import Profiler
from .zero import ZeroOptimizer
from contextlib import nullcontext


@dataclass
class TrainConfig:
    model: str = ""
    data: str = ""               # train.jsonl
    valid: str = ""              # optional valid.jsonl
    out: str = "adapters"
    steps: int = 200
    batch_size: int = 4          # per rank, per micro-step
    grad_accum: int = 1
    max_len: int = 2048
    lr: float = 1e-5             # with lora_scale=20 (mlx_lm convention); 2e-4 diverged on TC-Mini 2026-12-07
    warmup: int = 20
    weight_decay: float = 0.0
    clip: float = 1.0
    lora_layers: int = 16
    lora_rank: int = 16
    lora_scale: float = 20.0
    lora_dropout: float = 0.0
    lora_keys: list = field(default_factory=list)
    grad_checkpoint: bool = False
    comm_bf16: bool = False
    log_every: int = 10
    eval_every: int = 100
    save_every: int = 100
    seed: int = 0
    backend: str = "any"
    step_timeout: float = 0.0    # seconds; >0 = watchdog kills this rank if one step hangs (stuck peer)
    resume: bool = False         # continue from out/checkpoint (adapters + optimizer + step)
    compile: bool = False        # mx.compile the forward/backward micro-step
    profile: str = ""            # write a Perfetto/Chrome trace of step phases (adds syncs)
    stop_at: int = 0             # stop after this step (time-boxed runs); schedule still uses `steps`
    mem_limit_gb: float = 96.0   # MLX allocation cap on each Mac (0 = MLX default). Macs serve live models too:
    cache_limit_gb: float = 4.0  # an uncapped run grew past what macOS would keep and got low-swap killed (12-07)
    footprint_cap_gb: float = 80.0  # this process's physical footprint cap (MemoryGuard); 0 = off
    wired_limit_gb: float = 64.0 # keep LUDA's buffers wired (resident): unwired MLX memory gets compressed and a
                                 # low-swap Mac jetsams the biggest killable process = the trainer (Mac 4, 12-07)
    thermal_pause: int = 2       # pause this Mac while macOS thermal state >= this (2 serious, 3 critical; 0 = off)
    balance: int = 0             # >0: every N steps re-split the global batch (batch_size*world rows) across Macs
                                 # by measured speed (shared/unequal GPUs). Gradients are token-weighted, so the
                                 # objective is unchanged; only who computes which rows changes.
    zero: int = 0                # 0 = full replica (AdamW everywhere), 1/2 = ZeRO optimizer-state sharding
                                 # (1: all-reduce grads + sharded AdamW, 2: reduce-scatter grads; see luda/zero.py)


CE_CHUNK = int(os.environ.get("LUDA_CE_CHUNK", "512"))   # tokens per loss chunk; 0 = full logits


def chunked_ce_sum(head, h, targets, mask, chunk: int = CE_CHUNK):
    """Sum of masked cross-entropy without ever holding the full [B, L, vocab] logits.

    Each chunk of `chunk` tokens runs head -> fp32 logits -> CE inside mx.checkpoint, so backward recomputes that
    chunk's logits instead of keeping them: peak logit memory is one chunk (Muse: 512 x 201,088 x 4 B = 0.4 GB) instead
    of the whole sequence (3,072 tokens: 2.5 GB per copy, several copies with soft-cap and grads)."""
    L = h.shape[1]

    def piece(hc, tc, mc):
        logits = head(hc).astype(mx.float32)
        return (nn.losses.cross_entropy(logits, tc) * mc).sum()

    if not chunk or L <= chunk:
        return piece(h, targets, mask)
    total = mx.array(0.0)
    for s in range(0, L, chunk):
        tc, mc = mx.stop_gradient(targets[:, s:s + chunk]), mx.stop_gradient(mask[:, s:s + chunk])
        # only the hidden chunk is a checkpoint argument: targets/mask are integer/constant (no VJP)
        ck = mx.checkpoint(lambda hc, tc=tc, mc=mc: piece(hc, tc, mc))
        total = total + ck(h[:, s:s + chunk])
    return total


def _frozen_head(model) -> bool:
    """Chunked CE captures the head's weights as constants inside mx.checkpoint, so it gives NO gradient to the head:
    use it only when lm_head is frozen (LoRA on the layers; Muse's lm_head is raw Q6_K blocks)."""
    from mlx.utils import tree_flatten
    lm = getattr(model, "lm_head", None)
    return (hasattr(model, "hidden") and hasattr(model, "head") and lm is not None
            and not tree_flatten(lm.trainable_parameters()))


def _ce_loss(model, inputs, targets, mask):
    ntok = mask.sum()
    if CE_CHUNK and _frozen_head(model):
        tot = chunked_ce_sum(model.head, model.hidden(inputs), targets, mask)
    else:
        logits = model(inputs).astype(mx.float32)
        tot = (nn.losses.cross_entropy(logits, targets) * mask).sum()
    return tot / mx.maximum(ntok, 1), ntok


def _grad_checkpoint(layer):
    fn = type(layer).__call__

    def checkpointed(model, *a, **kw):
        def inner(params, *a, **kw):
            model.update(params)
            return fn(model, *a, **kw)
        return mx.checkpoint(inner)(model.trainable_parameters(), *a, **kw)

    type(layer).__call__ = checkpointed


def _schedule(cfg: TrainConfig):
    decay = optim.cosine_decay(cfg.lr, max(cfg.steps - cfg.warmup, 1), cfg.lr * 0.1)
    if cfg.warmup <= 0:
        return decay
    return optim.join_schedules([optim.linear_schedule(cfg.lr * 0.01, cfg.lr, cfg.warmup), decay], [cfg.warmup])


def save_checkpoint(model, opt, step: int, cfg: "TrainConfig", lcfg: dict) -> None:
    d = Path(cfg.out) / "checkpoint"
    if isinstance(opt, ZeroOptimizer):
        # one file per rank: every Mac stores only its own optimizer shard; the shared
        # adapter/state files are written once by rank 0
        if dist.is_main():
            save_adapters(model, d, lcfg)
            (d / "state.json").write_text(json.dumps({"step": step, "seed": cfg.seed}))
        d.mkdir(parents=True, exist_ok=True)
        mx.save_safetensors(str(d / f"optimizer.rank{dist.rank()}.safetensors"), opt.state_dict())
        return
    save_adapters(model, d, lcfg)
    mx.save_safetensors(str(d / "optimizer.safetensors"), dict(tree_flatten(opt.state)))
    (d / "state.json").write_text(json.dumps({"step": step, "seed": cfg.seed}))


def load_checkpoint(model, opt, cfg: "TrainConfig") -> int:
    d = Path(cfg.out) / "checkpoint"
    if not (d / "state.json").exists():
        return 0
    model.load_weights(str(d / "adapters.safetensors"), strict=False)
    if isinstance(opt, ZeroOptimizer):
        # every rank restores its own shard (the flat layout is rebuilt from the loaded params)
        opt.init(model.trainable_parameters())
        opt.load_state_dict(mx.load(str(d / f"optimizer.rank{dist.rank()}.safetensors")))
    else:
        opt.state = tree_unflatten(list(mx.load(str(d / "optimizer.safetensors")).items()))
    return json.loads((d / "state.json").read_text())["step"]


def evaluate(model, ds: Dataset, batch_size: int, max_batches: int = 25) -> float:
    tot, ntok = mx.array(0.0), mx.array(0.0)
    for i, (x, y, m) in enumerate(ds.batches(batch_size, loop=False)):
        if i >= max_batches:
            break
        l, n = _ce_loss(model, x, y, m)
        tot, ntok = tot + l * n, ntok + n
        mx.eval(tot, ntok)                       # one forward at a time, not a graph of all of them
        mx.clear_cache()
    tot, ntok = dist.all_reduce(tot), dist.all_reduce(ntok)
    mx.eval(tot, ntok)
    return (tot / mx.maximum(ntok, 1)).item()


class _Watchdog:
    """Exit the process if a step takes longer than `timeout` (a hung, not dead, peer)."""

    def __init__(self, timeout: float, rank: int):
        import threading
        self.timeout, self.rank, self.last = timeout, rank, time.monotonic()
        if timeout > 0:
            threading.Thread(target=self._run, daemon=True).start()

    def beat(self):
        self.last = time.monotonic()

    def _run(self):
        import os, sys
        while True:
            time.sleep(min(5.0, self.timeout / 4))
            if time.monotonic() - self.last > self.timeout:
                print(f"[luda] rank {self.rank}: step exceeded {self.timeout:.0f}s, a peer is stuck; "
                      f"exiting so the job stops (resume with --resume)", file=sys.stderr, flush=True)
                os._exit(75)


def _onehot(v: float, rank: int, world: int) -> mx.array:
    x = [0.0] * world
    x[rank] = float(v)
    return mx.array(x)


def _rebalance(sec_per_row: float, batch_size: int, rank: int, world: int, min_rows: int = 1) -> int:
    """Split world*batch_size rows in proportion to each Mac's rows/second (every rank computes the same split).
    min_rows=0 lets a Mac whose single row costs more than the others' whole step sit out (zero-token grads)."""
    t = dist.all_reduce(_onehot(sec_per_row, rank, world))
    speed = [1.0 / max(v, 1e-6) for v in t.tolist()]
    total, tot_speed = batch_size * world, sum(speed)
    share = [max(min_rows, int(total * sp / tot_speed)) for sp in speed]
    # hand leftover rows to the fastest Macs so the global batch stays exactly batch_size*world
    for i in sorted(range(world), key=lambda i: -speed[i])[: max(0, total - sum(share))]:
        share[i] += 1
    return share[rank]


def train(cfg: TrainConfig, model=None, tokenizer=None, log=print) -> dict:
    try:
        return _train(cfg, model, tokenizer, log)
    except RuntimeError as e:
        if "peer" in str(e) or "[ring]" in str(e) or "jaccl" in str(e).lower():
            raise RuntimeError(f"[luda] lost a peer Mac during training ({e}). The last checkpoint is in "
                               f"{cfg.out}/checkpoint; fix the host and rerun with --resume.") from e
        raise


def _train(cfg: TrainConfig, model=None, tokenizer=None, log=print) -> dict:
    g = dist.init(cfg.backend)
    rank, world = g.rank(), g.size()
    say = (lambda *a: log(*a)) if rank == 0 else (lambda *a: None)
    mx.random.seed(cfg.seed)
    _cap = mx if hasattr(mx, "set_cache_limit") else mx.metal
    if cfg.mem_limit_gb:
        _cap.set_memory_limit(int(cfg.mem_limit_gb * 2**30))
    if cfg.cache_limit_gb >= 0:
        _cap.set_cache_limit(int(cfg.cache_limit_gb * 2**30))
    if cfg.wired_limit_gb and hasattr(mx, "set_wired_limit"):
        mx.set_wired_limit(int(cfg.wired_limit_gb * 2**30))
    from .runtime import MemoryGuard
    MemoryGuard(int(cfg.footprint_cap_gb * 2**30), label=f"rank {rank}: ").start()

    if model is None:
        if cfg.model.endswith(".gguf"):
            from .gguf import load_gguf
            model, tokenizer = load_gguf(cfg.model)   # base stays quantized (QLoRA on the GGUF)
            from .lublas import QuantLinearK
            nk = sum(isinstance(m, QuantLinearK) for _, m in model.named_modules())
            if nk:
                say(f"[luda] {nk} GGUF K-quant layers run on LUBLAS kernels (raw Q4_K/Q6_K blocks)")
        else:
            from mlx_lm import load
            model, tokenizer = load(cfg.model)
    lcfg = apply_lora(model, cfg.lora_layers, cfg.lora_rank, cfg.lora_scale, cfg.lora_dropout,
                      cfg.lora_keys or None)
    if cfg.grad_checkpoint:
        layers = model.layers if hasattr(model, "layers") else model.model.layers
        _grad_checkpoint(layers[0])
    # identical start on every Mac
    model.update(dist.broadcast_tree(model.trainable_parameters()))
    tr, tot = trainable_count(model)
    say(f"[luda] world={world} trainable={tr/1e6:.2f}M / {tot/1e6:.1f}M params")

    ds = Dataset(cfg.data, tokenizer, cfg.max_len, rank, world)
    vds = Dataset(cfg.valid, tokenizer, cfg.max_len, rank, world) if cfg.valid else None
    say(f"[luda] train rows={ds.n_total} (this rank {len(ds)})")

    comm_dtype = mx.bfloat16 if cfg.comm_bf16 else None
    if cfg.zero:
        opt = ZeroOptimizer(learning_rate=_schedule(cfg), weight_decay=cfg.weight_decay,
                            clip=cfg.clip, stage=cfg.zero, comm_dtype=comm_dtype)
    else:
        opt = optim.AdamW(learning_rate=_schedule(cfg), weight_decay=cfg.weight_decay)
    vg = nn.value_and_grad(model, _ce_loss)
    start = 0
    if cfg.resume:
        if cfg.zero:
            # every rank reads its own optimizer shard (adapters/state.json are the shared files)
            start = load_checkpoint(model, opt, cfg)
            start = int(dist.all_reduce(mx.array(start), "max").item())   # all ranks read the same step
            model.update(dist.broadcast_tree(model.trainable_parameters()))
        else:
            # every rank reads the same files from its own disk (copy out/ to each Mac) or rank 0 broadcasts
            start = load_checkpoint(model, opt, cfg) if rank == 0 else 0
            start = int(dist.all_reduce(mx.array(start)).item())
            model.update(dist.broadcast_tree(model.trainable_parameters()))
            if start:
                # all ranks need the optimizer state; rank 0's is broadcast
                if rank != 0:
                    opt.init(model.trainable_parameters())
                opt.state = dist.broadcast_tree(opt.state)
        say(f"[luda] resumed at step {start}")
    if cfg.compile:
        state = [model.state, mx.random.state]

        @partial(mx.compile, inputs=state, outputs=state)
        def micro(x, y, m):
            return vg(model, x, y, m)
    else:
        micro = lambda x, y, m: vg(model, x, y, m)  # noqa: E731
    my_bs, sec_per_row = cfg.batch_size, 1.0
    it = ds.batches(my_bs, seed=cfg.seed + rank)
    for _ in range(start * cfg.grad_accum):   # fast-forward the data stream on resume
        next(it)
    history = []
    reset_peak_memory()
    t_log, tok_log, loss_log, n_log = time.perf_counter(), 0.0, 0.0, 0

    if vds and start == 0:
        v0 = evaluate(model, vds, cfg.batch_size)
        mx.clear_cache()
        say(f"[luda] step 0 val_loss {v0:.4f} (base model)")
        history.append({"step": 0, "val_loss": v0})
    dog = _Watchdog(cfg.step_timeout, rank)
    prof = Profiler(cfg.profile.replace(".json", f".rank{rank}.json")) if cfg.profile else None
    region = (lambda n: prof.region(n, kernels=False)) if prof else (lambda n: nullcontext())
    from .runtime import thermal_state, thermal_name
    hot_steps = 0
    for step in range(start + 1, cfg.steps + 1):
        # Heat guard: a Mac at/above `thermal_pause` sits this step out (zero rows, zero-token grads) so it cools
        # while the other Macs keep training; nobody waits on it. With world=1 it sleeps instead.
        hot = bool(cfg.thermal_pause) and thermal_state() >= cfg.thermal_pause
        if hot:
            hot_steps += 1
            if hot_steps % 10 == 1:
                log(f"[luda] rank {rank}: heat {thermal_name(thermal_state())} - sitting out to cool "
                    f"({hot_steps} steps so far)")
            if world == 1:
                time.sleep(30)
        dog.beat()
        acc, ntok_local, loss_sum = None, mx.array(0.0), mx.array(0.0)
        t_fb, rows = time.perf_counter(), 0
        with region("forward_backward"):
            for _ in range(cfg.grad_accum if my_bs > 0 and not hot else 0):   # 0 rows / hot: sit out
                x, y, m = next(it)
                rows += x.shape[0]
                (loss, ntok), grads = micro(x, y, m)
                grads = tree_map(lambda g_: g_ * ntok, grads)   # token-weighted
                acc = grads if acc is None else tree_map(mx.add, acc, grads)
                ntok_local, loss_sum = ntok_local + ntok, loss_sum + loss * ntok
                mx.eval(acc, ntok_local, loss_sum)
        if acc is None:   # sat out: contribute zero gradients and zero tokens
            acc = tree_map(mx.zeros_like, model.trainable_parameters())
        t_fb = time.perf_counter() - t_fb
        if rows:
            sec_per_row = t_fb / rows      # a Mac that sat out keeps its last measurement
        if cfg.balance and world > 1 and step % cfg.balance == 0 and step < cfg.steps:
            probe = (step // cfg.balance) % 5 == 0     # every 5th re-split: everyone works >=1 row (re-measure)
            new_bs = _rebalance(sec_per_row, cfg.batch_size, rank, world, min_rows=1 if probe else 0)
            if new_bs != my_bs:
                my_bs = new_bs
                if my_bs:
                    it = ds.batches(my_bs, seed=cfg.seed + rank + 7919 * step)
            shares = dist.all_reduce(_onehot(my_bs, rank, world))
            say(f"[luda] balance step {step}: rows/step per Mac {[int(v) for v in shares.tolist()]}")
        # all ranks: sum of token-weighted grads / global tokens
        with region("all_reduce"):
            glob_tok = dist.all_reduce(ntok_local)
            if not cfg.zero:
                acc = dist.average_gradients(acc, comm_dtype=comm_dtype)   # mean over ranks
            # ZeRO modes average the gradients inside the optimizer step instead
        with region("optimizer"):
            acc = tree_map(lambda g_: g_ * (world / mx.maximum(glob_tok, 1)), acc)
            if cfg.clip > 0 and not cfg.zero:
                acc, gnorm = optim.clip_grad_norm(acc, cfg.clip)
            opt.update(model, acc)
            gloss = dist.all_reduce(loss_sum) / mx.maximum(glob_tok, 1)
            mx.eval(model.trainable_parameters(), opt.state, gloss, glob_tok)
        mx.clear_cache()

        tok_log += glob_tok.item(); loss_log += gloss.item(); n_log += 1
        if step % cfg.log_every == 0 or step == cfg.steps:
            dt = time.perf_counter() - t_log
            rec = {"step": step, "loss": loss_log / n_log, "lr": float(opt.learning_rate),
                   "tok_per_s": tok_log / dt, "peak_gb": memory_stats()["peak_bytes"] / 1e9}
            history.append(rec)
            say(f"[luda] step {step} loss {rec['loss']:.4f} lr {rec['lr']:.2e} "
                f"{rec['tok_per_s']:.0f} tok/s (all Macs) peak {rec['peak_gb']:.1f} GB "
                f"heat {thermal_name(thermal_state())}")
            t_log, tok_log, loss_log, n_log = time.perf_counter(), 0.0, 0.0, 0
        if vds and (step % cfg.eval_every == 0 or step == cfg.steps):
            vl = evaluate(model, vds, cfg.batch_size)
            say(f"[luda] step {step} val_loss {vl:.4f} ppl {math.exp(min(vl, 20)):.2f}")
            history.append({"step": step, "val_loss": vl})
        if (rank == 0 or cfg.zero) and (step % cfg.save_every == 0 or step == cfg.steps):
            if rank == 0:
                save_adapters(model, cfg.out, lcfg)
            save_checkpoint(model, opt, step, cfg, lcfg)
        if cfg.stop_at and step >= cfg.stop_at:
            if rank == 0:
                save_adapters(model, cfg.out, lcfg)
            if rank == 0 or cfg.zero:
                save_checkpoint(model, opt, step, cfg, lcfg)
            say(f"[luda] stop_at {step}: checkpoint saved, resume with --resume")
            break
    if prof:
        Path(cfg.profile).parent.mkdir(parents=True, exist_ok=True) if Path(cfg.profile).parent != Path("") else None
        say(f"[luda] profile: {json.dumps({k: round(v['mean_ms'], 2) for k, v in prof.summary().items()})} ms/step "
            f"-> {prof.save()}")
    if rank == 0:
        Path(cfg.out).mkdir(parents=True, exist_ok=True)
        (Path(cfg.out) / "luda_train.json").write_text(json.dumps({"config": asdict(cfg), "history": history}, indent=2))
    dist.barrier()
    return {"history": history, "world": world}

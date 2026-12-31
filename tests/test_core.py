import json

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx.utils import tree_flatten

import luda
from luda import dist
from luda.lora import apply_lora, save_adapters, load_adapters, trainable_count, LoRALinear
from luda.train import TrainConfig, train
from luda.data import Dataset
from conftest import tiny_llama


def test_device_info():
    info = luda.device_info()
    assert info["luda_backend"] in ("metal", "cpu") and "mlx_version" in info
    assert set(luda.memory_stats()) == {"active_bytes", "peak_bytes", "cache_bytes"}


def test_stream():
    with luda.Stream("gpu") as s:
        y = mx.ones((4, 4)) @ mx.ones((4, 4))
    mx.eval(y)
    assert y[0, 0].item() == 4


def test_single_process_collectives():
    dist.init()
    x = mx.arange(10.0)
    assert mx.array_equal(dist.all_reduce(x), x)
    g = {"a": mx.ones((3,)), "b": [mx.zeros((2, 2))]}
    out = dist.average_gradients(g)
    assert mx.array_equal(out["a"], g["a"])


def test_lora_wraps_and_counts():
    m = tiny_llama()
    cfg = apply_lora(m, num_layers=1, rank=4)
    wrapped = [k for k, v in m.named_modules() if isinstance(v, LoRALinear)]
    assert len(wrapped) == 7 and all(".layers.1." in "." + k for k in wrapped)
    tr, tot = trainable_count(m)
    assert 0 < tr < tot and cfg["num_layers"] == 1


def test_lora_on_quantized_base():
    m = tiny_llama()
    nn.quantize(m, group_size=32, bits=4)
    apply_lora(m, num_layers=2, rank=4)
    y = m(mx.array([[1, 2, 3]]))
    assert y.shape == (1, 3, 260)


def test_adapter_roundtrip(tmp_path):
    mx.random.seed(1)
    m = tiny_llama()
    cfg = apply_lora(m, 2, 4)
    for _, mod in m.named_modules():
        if isinstance(mod, LoRALinear):
            mod.lora_b = mx.random.normal(mod.lora_b.shape)
    x = mx.array([[5, 6, 7, 8]])
    ref = m(x)
    save_adapters(m, tmp_path, cfg)
    mx.random.seed(1)
    m2 = tiny_llama()           # same seed -> same base weights
    load_adapters(m2, tmp_path)
    assert mx.allclose(m2(x), ref, atol=1e-4)
    assert json.loads((tmp_path / "adapter_config.json").read_text())["fine_tune_type"] == "lora"
    # mlx_lm must load LUDA adapters too
    from mlx_lm.tuner.utils import load_adapters as mlxlm_load
    mx.random.seed(1)
    m3 = mlxlm_load(tiny_llama(), str(tmp_path))
    assert mx.allclose(m3(x), ref, atol=1e-4)


def test_dataset_shards_and_masks(data, tok):
    d0 = Dataset(data, tok, 64, rank=0, world=2)
    d1 = Dataset(data, tok, 64, rank=1, world=2)
    assert len(d0) + len(d1) == d0.n_total
    x, y, m = next(d0.batches(4))
    assert x.shape == y.shape == m.shape and x.shape[1] % 8 == 7


def test_train_loss_goes_down(data, tok, tmp_path):
    mx.random.seed(0)
    m = tiny_llama()
    cfg = TrainConfig(data=data, out=str(tmp_path / "ad"), steps=60, batch_size=8, lr=3e-3, warmup=5,
                      lora_layers=2, lora_rank=8, log_every=10, save_every=60, max_len=64)
    res = train(cfg, model=m, tokenizer=tok, log=lambda *a: None)
    h = [r for r in res["history"] if "loss" in r]
    assert h[-1]["loss"] < h[0]["loss"] * 0.8, h
    assert (tmp_path / "ad" / "adapters.safetensors").exists()


@pytest.mark.skipif(not luda.is_metal(), reason="custom kernels need Metal")
def test_cuda_style_kernel():
    add = luda.Kernel("luda_add", ["a", "b"], ["out"], scalars=["n"],
                      source="uint i = LUDA_TID_X; if (i < n) out[i] = a[i] + b[i];")
    a, b = mx.arange(1000.0), mx.ones((1000,))
    (o,) = add[(1000,), (256,)](a, b, n=1000)
    assert mx.allclose(o, a + b)
    (o2,) = add[(4,), (256,), True](a, b, n=1000)   # CUDA-style: 4 blocks x 256
    assert mx.allclose(o2, a + b)


def test_resume_matches_uninterrupted(data, tok, tmp_path):
    def run(steps, out, resume=False, stop_at=0):
        mx.random.seed(0)
        m = tiny_llama()
        cfg = TrainConfig(data=data, out=str(out), steps=steps, batch_size=8, lr=3e-3, warmup=2,
                          lora_layers=2, lora_rank=4, log_every=1, save_every=1, max_len=64, resume=resume, stop_at=stop_at)
        train(cfg, model=m, tokenizer=tok, log=lambda *a: None)
        return mx.concatenate([v.reshape(-1) for _, v in tree_flatten(m.trainable_parameters())])
    full = run(12, tmp_path / "a")
    run(12, tmp_path / "b", stop_at=6)
    resumed = run(12, tmp_path / "b", resume=True)
    assert mx.allclose(full, resumed, atol=1e-5).item()


def test_compiled_step_matches(data, tok, tmp_path):
    out = []
    for c in (False, True):
        mx.random.seed(0)
        m = tiny_llama()
        cfg = TrainConfig(data=data, out=str(tmp_path / str(c)), steps=8, batch_size=8, lr=3e-3, warmup=2,
                          lora_layers=2, lora_rank=4, log_every=1, max_len=64, compile=c)
        res = train(cfg, model=m, tokenizer=tok, log=lambda *a: None)
        out.append([r["loss"] for r in res["history"] if "loss" in r])
    assert all(abs(a - b) < 1e-3 for a, b in zip(*out)), out


def test_event_and_profile(tmp_path):
    a = mx.ones((256, 256))
    s, e = luda.Event().record(), None
    mx.eval(a @ a)
    e = luda.Event().record()
    assert s.elapsed_ms(e) >= 0
    with luda.profile(str(tmp_path / "t.json")) as p:
        for _ in range(3):
            with p.region("matmul", n=256):
                mx.eval(a @ a)
    tr = json.loads((tmp_path / "t.json").read_text())
    assert len(tr["traceEvents"]) == 3 and p.summary()["matmul"]["count"] == 3


def test_train_profile(data, tok, tmp_path):
    mx.random.seed(0)
    cfg = TrainConfig(data=data, out=str(tmp_path / "ad"), steps=4, batch_size=4, lora_layers=1, lora_rank=4,
                      max_len=64, profile=str(tmp_path / "tr.json"))
    train(cfg, model=tiny_llama(), tokenizer=tok, log=lambda *a: None)
    tr = json.loads((tmp_path / "tr.rank0.json").read_text())
    names = {e["name"] for e in tr["traceEvents"]}
    assert {"forward_backward", "all_reduce", "optimizer"} <= names


def test_rebalance_split(monkeypatch):
    """4 Macs, two 8x slower (shared GPUs): the global batch is kept and split by speed."""
    import mlx.core as mx
    from luda import train as T
    sec_per_row = [0.1, 0.8, 0.8, 0.1]
    monkeypatch.setattr(T.dist, "all_reduce", lambda x, op="sum": mx.array(sec_per_row))
    shares = [T._rebalance(sec_per_row[r], 8, r, 4) for r in range(4)]
    assert sum(shares) == 32
    assert shares[0] == shares[3] and shares[0] >= 6 * shares[1] and min(shares) >= 1


def test_rebalance_can_drop_a_hopeless_mac(monkeypatch):
    import mlx.core as mx
    from luda import train as T
    sec_per_row = [0.1, 3.0, 3.0, 0.1]          # a single row on Mac 2/3 costs more than Mac 1/4's whole share
    monkeypatch.setattr(T.dist, "all_reduce", lambda x, op="sum": mx.array(sec_per_row))
    shares = [T._rebalance(sec_per_row[r], 8, r, 4, min_rows=0) for r in range(4)]
    assert sum(shares) == 32 and shares[1] == 0 and shares[2] == 0

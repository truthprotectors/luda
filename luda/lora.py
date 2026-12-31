"""LoRA for LUDA. Adapter files load in mlx_lm too (same names + config)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten

DEFAULT_KEYS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")


def _dims(layer) -> tuple[int, int]:
    from .lublas import QuantLinearK
    if isinstance(layer, QuantLinearK):
        return layer.input_dims, layer.output_dims
    if isinstance(layer, nn.QuantizedLinear):
        out_d, packed = layer.weight.shape
        return packed * 32 // layer.bits, out_d
    out_d, in_d = layer.weight.shape
    return in_d, out_d


class LoRALinear(nn.Module):
    """y = base(x) + scale * (dropout(x) @ A) @ B ; base frozen (fp or quantized = QLoRA)."""

    def __init__(self, base: nn.Module, r: int = 16, scale: float = 20.0, dropout: float = 0.0):
        super().__init__()
        in_d, out_d = _dims(base)
        self.linear = base
        self.dropout = nn.Dropout(p=dropout)
        self.scale = scale
        s = 1 / math.sqrt(in_d)
        self.lora_a = mx.random.uniform(low=-s, high=s, shape=(in_d, r))
        self.lora_b = mx.zeros((r, out_d))

    def __call__(self, x):
        y = self.linear(x)
        z = (self.dropout(x) @ self.lora_a) @ self.lora_b
        return y + (self.scale * z).astype(x.dtype)


def _wrappable():
    from .lublas import QuantLinearK   # GGUF Q4_K/Q6_K blocks read directly (LUBLAS)
    return (nn.Linear, nn.QuantizedLinear, QuantLinearK)


def apply_lora(model: nn.Module, num_layers: int = 16, rank: int = 16, scale: float = 20.0,
               dropout: float = 0.0, keys=None) -> dict:
    """Freeze model, wrap matching Linear/QuantizedLinear in the last num_layers blocks."""
    keys = set(keys or DEFAULT_KEYS)
    model.freeze()
    layers = model.layers if hasattr(model, "layers") else model.model.layers
    n = len(layers) if num_layers < 0 else min(num_layers, len(layers))
    wrapped = 0
    for blk in layers[len(layers) - n:]:
        new = [(k, LoRALinear(m, rank, scale, dropout)) for k, m in blk.named_modules()
               if k in keys and isinstance(m, _wrappable())]
        if new:
            blk.update_modules(tree_unflatten(new))
            wrapped += len(new)
    if wrapped == 0:
        raise ValueError(f"no layers matched keys {sorted(keys)}")
    cfg = {"fine_tune_type": "lora", "num_layers": n,
           "lora_parameters": {"rank": rank, "scale": scale, "dropout": dropout, "keys": sorted(keys)}}
    return cfg


def trainable_count(model) -> tuple[int, int]:
    tr = sum(v.size for _, v in tree_flatten(model.trainable_parameters()))
    tot = sum(v.size for _, v in tree_flatten(model.parameters()))
    return tr, tot


def save_adapters(model, path, cfg: dict) -> None:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(p / "adapters.safetensors"), dict(tree_flatten(model.trainable_parameters())))
    (p / "adapter_config.json").write_text(json.dumps(cfg, indent=2))


def load_adapters(model, path) -> None:
    p = Path(path)
    cfg = json.loads((p / "adapter_config.json").read_text())
    lp = cfg["lora_parameters"]
    apply_lora(model, cfg["num_layers"], lp["rank"], lp["scale"], lp.get("dropout", 0.0), lp.get("keys"))
    model.load_weights(str(p / "adapters.safetensors"), strict=False)

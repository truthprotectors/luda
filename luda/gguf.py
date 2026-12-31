"""Load llama.cpp GGUF models for LUDA training (QLoRA straight on the fleet's GGUFs).

MLX reads Q4_0 / Q4_1 / Q8_0 tensors natively into its affine-quantized layout
(uint32 weight + scales + biases, group 32), so the base stays quantized and LoRA trains on
top. Q4_K / Q6_K projection weights (Q4_K_M, Q4_K_S, Q6_K files ...) are kept as raw GGUF blocks
in LUBLAS `QuantLinearK` layers (kquant="direct", default) and multiplied by LUDA's own Metal
kernels, so a K-quant model trains at ~4.5-6.5 bits/weight. kquant="dequant" gives the old fp16 path.
v0 gap: mx.load still dequantizes K-quant tensors on the way in (transient fp16 copy at load).

    from luda.gguf import load_gguf
    model, tokenizer = load_gguf("/path/model-Q8_0.gguf")
"""

from __future__ import annotations

import re
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

# llama.cpp tensor name -> mlx_lm (HF) name, per block
_BLOCK = {
    "attn_norm": "input_layernorm",
    "ffn_norm": "post_attention_layernorm",
    "attn_q": "self_attn.q_proj",
    "attn_k": "self_attn.k_proj",
    "attn_v": "self_attn.v_proj",
    "attn_output": "self_attn.o_proj",
    "attn_q_norm": "self_attn.q_norm",
    "attn_k_norm": "self_attn.k_norm",
    "ffn_gate": "mlp.gate_proj",
    "ffn_up": "mlp.up_proj",
    "ffn_down": "mlp.down_proj",
}
_TOP = {"token_embd": "model.embed_tokens", "output_norm": "model.norm", "output": "lm_head"}
SUPPORTED_ARCH = ("qwen3", "qwen2", "llama")


def _val(v):
    if hasattr(v, "item") and getattr(v, "size", 2) == 1:
        return v.item()
    return v


def hf_name(name: str) -> str | None:
    m = re.match(r"blk\.(\d+)\.([a-z_]+)\.(weight|scales|biases|bias)$", name)
    if m:
        i, part, leaf = m.groups()
        if part not in _BLOCK:
            return None
        return f"model.layers.{i}.{_BLOCK[part]}.{leaf}"
    m = re.match(r"([a-z_]+)\.(weight|scales|biases)$", name)
    if m and m.group(1) in _TOP:
        return f"{_TOP[m.group(1)]}.{m.group(2)}"
    return None


def config_from_metadata(meta: dict, weights: dict) -> dict:
    arch = str(meta["general.architecture"])
    if arch not in SUPPORTED_ARCH:
        raise ValueError(f"GGUF architecture {arch!r} not supported yet ({SUPPORTED_ARCH})")
    g = lambda k, d=None: _val(meta.get(f"{arch}.{k}", d))  # noqa: E731
    heads = int(g("attention.head_count"))
    hidden = int(g("embedding_length"))
    emb = weights["token_embd.weight"]
    vocab = emb.shape[0]
    cfg = {
        "model_type": arch,
        "hidden_size": hidden,
        "num_hidden_layers": int(g("block_count")),
        "intermediate_size": int(g("feed_forward_length")),
        "num_attention_heads": heads,
        "num_key_value_heads": int(g("attention.head_count_kv", heads)),
        "head_dim": int(g("attention.key_length", hidden // heads)),
        "rms_norm_eps": float(g("attention.layer_norm_rms_epsilon", 1e-6)),
        "rope_theta": float(g("rope.freq_base", 10000.0)),
        "max_position_embeddings": int(g("context_length", 32768)),
        "vocab_size": vocab,
        "tie_word_embeddings": "output.weight" not in weights,
    }
    return cfg


def _quant_params(weights: dict, key: str) -> tuple[int, int] | None:
    """Infer (group_size, bits) of an MLX-quantized GGUF tensor from its shapes."""
    s = weights.get(key.replace(".weight", ".scales"))
    if s is None:
        return None
    w = weights[key]
    in_dims_packed = w.shape[-1]
    n_groups = s.shape[-1]
    for bits in (8, 4):
        in_dims = in_dims_packed * 32 // bits
        if in_dims % n_groups == 0 and in_dims // n_groups in (32, 64, 128):
            return in_dims // n_groups, bits
    raise ValueError(f"cannot infer quantization of {key}: {w.shape} scales {s.shape}")


KQUANT = ("Q4_K", "Q6_K")


def _kquant_blocks(path: str, weights: dict) -> dict:
    """{hf module path: (kind, uint8 blocks [rows, row_bytes])} for K-quant block projections."""
    import numpy as np
    from gguf import GGUFReader
    out = {}
    for t in GGUFReader(path).tensors:
        kind = t.tensor_type.name
        n = hf_name(t.name)
        if kind not in KQUANT or n is None or not n.startswith("model.layers.") or not n.endswith(".weight"):
            continue
        mod = n[: -len(".weight")]
        if f"{mod}.bias" in weights:      # QuantLinearK has no bias (qwen2 q/k/v): keep those dequantized
            continue
        out[mod] = (kind, mx.array(np.ascontiguousarray(t.data)))
    return out


def _fix_mlx_q4k(path: str, weights: dict, skip: dict) -> None:
    """MLX 0.32.5 mx.load decodes GGUF Q4_K wrongly (max error ~ the weights' own scale, measured 2026-12-07 on
    TC-Mini-1.7B-Q4_K_M; its Q6_K decode is right). Re-decode every Q4_K tensor not kept as raw blocks with gguf-py."""
    from gguf import GGUFReader
    from gguf.quants import dequantize
    for t in GGUFReader(path).tensors:
        if t.tensor_type.name != "Q4_K":
            continue
        n = hf_name(t.name)
        if n is None or n not in weights or n[: -len(".weight")] in skip:
            continue
        ref = dequantize(t.data, t.tensor_type).reshape(weights[n].shape)
        weights[n] = mx.array(ref).astype(weights[n].dtype)


def load_gguf(path: str, tokenizer: bool = True, kquant: str = "direct"):
    from mlx.utils import tree_unflatten
    from mlx_lm.utils import _get_classes  # model class lookup by model_type

    path = str(path)
    if Path(path).is_file():
        from gguf import GGUFReader
        f = GGUFReader(path).fields.get("general.architecture")
        if f is not None and bytes(f.parts[f.data[0]]).decode() == "muse-glimmer":
            from .models.muse_glimmer import load_muse_gguf
            return load_muse_gguf(path, tokenizer)
    raw, meta = mx.load(path, return_metadata=True)
    cfg = config_from_metadata(meta, raw)
    weights = {}
    for k, v in raw.items():
        n = hf_name(k)
        if n is not None:
            weights[n] = v
    del raw
    model_cls, args_cls = _get_classes(cfg)
    model = model_cls(args_cls.from_dict(cfg))

    real_file = Path(path).is_file()    # tests feed mx.load from memory; K-quant handling needs the file
    kq = _kquant_blocks(path, weights) if kquant == "direct" and real_file else {}
    if real_file:
        _fix_mlx_q4k(path, weights, skip=kq)
    if kq:
        from .lublas import QuantLinearK
        model.update_modules(tree_unflatten([(m, QuantLinearK(b, kind)) for m, (kind, b) in kq.items()]))
        for m, (_, b) in kq.items():
            weights[f"{m}.weight"] = b         # replaces MLX's fp16 dequant of the same tensor

    # quantize the skeleton exactly like the file (per layer: some GGUF tensors stay float)
    qinfo = {}
    for k in weights:
        if k.endswith(".weight"):
            q = _quant_params(weights, k)
            if q:
                qinfo[k[: -len(".weight")]] = q
    for m in kq:
        qinfo.pop(m, None)
    if qinfo:
        def pred(p, m):
            return p in qinfo and isinstance(m, (nn.Linear, nn.Embedding))

        # nn.quantize takes one (group, bits); quantize per distinct setting
        for gs, bits in sorted(set(qinfo.values())):
            nn.quantize(model, group_size=gs, bits=bits,
                        class_predicate=lambda p, m, gs=gs, bits=bits: pred(p, m) and qinfo[p] == (gs, bits))
    model.load_weights(list(weights.items()), strict=True)
    mx.eval(model.parameters())
    model.eval()

    tok = tokenizer_from_gguf(meta) if tokenizer else None
    return model, tok


# Pre-tokenizer split patterns by tokenizer.ggml.pre (same as llama.cpp / HF)
_PRE = {
    # GPT-4o / o200k split (llama.cpp LLAMA_VOCAB_PRE_TYPE_GPT4O, original tokenizer.json regex): llama4 + Muse Glimmer
    "llama4": r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
    "qwen2": r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
    "llama-bpe": r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
}


def tokenizer_from_gguf(meta: dict):
    """Build a fast BPE tokenizer from GGUF metadata (no PyTorch needed)."""
    from tokenizers import Tokenizer, Regex, AddedToken, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    from mlx_lm.tokenizer_utils import TokenizerWrapper

    kind, pre = str(meta.get("tokenizer.ggml.model", "")), str(meta.get("tokenizer.ggml.pre", ""))
    if kind != "gpt2" or pre not in _PRE:
        raise ValueError(f"GGUF tokenizer {kind}/{pre} not supported yet (have gpt2 + {sorted(_PRE)})")
    tokens = list(meta["tokenizer.ggml.tokens"])
    merges = [tuple(m.split(" ", 1)) for m in meta["tokenizer.ggml.merges"]]
    types = meta["tokenizer.ggml.token_type"].tolist()
    tk = Tokenizer(models.BPE(vocab={t: i for i, t in enumerate(tokens)}, merges=merges, ignore_merges=False))
    tk.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(_PRE[pre]), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tk.decoder = decoders.ByteLevel()
    # token_type 3 = control, 4 = user-defined: never split by BPE
    special = [AddedToken(tokens[i], special=(t == 3), normalized=False) for i, t in enumerate(types) if t in (3, 4)]
    tk.add_tokens(special)
    idv = lambda k: _val(meta[k]) if k in meta else None  # noqa: E731
    name = lambda i: tokens[int(i)] if i is not None else None  # noqa: E731
    hf = PreTrainedTokenizerFast(
        tokenizer_object=tk,
        eos_token=name(idv("tokenizer.ggml.eos_token_id")),
        bos_token=name(idv("tokenizer.ggml.bos_token_id")),
        pad_token=name(idv("tokenizer.ggml.padding_token_id")),
    )
    if "tokenizer.chat_template" in meta:
        hf.chat_template = str(meta["tokenizer.chat_template"])
    return TokenizerWrapper(hf)

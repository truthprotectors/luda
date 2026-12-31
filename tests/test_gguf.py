import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from luda.gguf import load_gguf, hf_name


def _to_gguf_name(k):
    inv = {"input_layernorm": "attn_norm", "post_attention_layernorm": "ffn_norm",
           "self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k", "self_attn.v_proj": "attn_v",
           "self_attn.o_proj": "attn_output", "self_attn.q_norm": "attn_q_norm", "self_attn.k_norm": "attn_k_norm",
           "mlp.gate_proj": "ffn_gate", "mlp.up_proj": "ffn_up", "mlp.down_proj": "ffn_down"}
    if k.startswith("model.layers."):
        _, _, i, rest = k.split(".", 3)
        mod, leaf = rest.rsplit(".", 1)
        return f"blk.{i}.{inv[mod]}.{leaf}"
    top = {"model.embed_tokens": "token_embd", "model.norm": "output_norm", "lm_head": "output"}
    mod, leaf = k.rsplit(".", 1)
    return f"{top[mod]}.{leaf}"


def test_gguf_roundtrip_quantized(tmp_path, monkeypatch):
    from mlx_lm.models import qwen3
    args = qwen3.ModelArgs(model_type="qwen3", hidden_size=128, num_hidden_layers=2, intermediate_size=256,
                           num_attention_heads=4, num_key_value_heads=2, head_dim=32, rms_norm_eps=1e-6,
                           vocab_size=300, max_position_embeddings=512, rope_theta=1e6, tie_word_embeddings=True)
    mx.random.seed(3)
    m = qwen3.Model(args)
    nn.quantize(m, group_size=32, bits=8)
    flat = dict(tree_flatten(m.parameters()))
    out = {_to_gguf_name(k): v for k, v in flat.items()}
    assert all(hf_name(g) == k for k, g in ((k, _to_gguf_name(k)) for k in flat))
    meta = {"general.architecture": "qwen3", "qwen3.block_count": mx.array(2, dtype=mx.uint32),
            "qwen3.embedding_length": mx.array(128, dtype=mx.uint32),
            "qwen3.feed_forward_length": mx.array(256, dtype=mx.uint32),
            "qwen3.attention.head_count": mx.array(4, dtype=mx.uint32),
            "qwen3.attention.head_count_kv": mx.array(2, dtype=mx.uint32),
            "qwen3.attention.key_length": mx.array(32, dtype=mx.uint32),
            "qwen3.attention.layer_norm_rms_epsilon": mx.array(1e-6),
            "qwen3.rope.freq_base": mx.array(1e6), "qwen3.context_length": mx.array(512, dtype=mx.uint32)}
    # MLX reads Q8_0 GGUF into exactly this (weight uint32, scales, biases) layout but cannot write it,
    # so hand load_gguf what mx.load returns for such a file.
    import luda.gguf as G
    monkeypatch.setattr(G.mx, "load", lambda path, return_metadata=False: (out, meta))
    m2, _ = load_gguf("tiny.gguf", tokenizer=False)
    x = mx.array([[1, 5, 9, 200]])
    assert mx.allclose(m(x), m2(x), atol=1e-4)
    assert isinstance(m2.model.layers[0].self_attn.q_proj, nn.QuantizedLinear)

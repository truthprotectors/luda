"""Export a LUDA LoRA adapter to llama.cpp's GGUF LoRA format (`llama-server --lora file.gguf`).

LUDA:      y = W x + s * (x @ A) @ B          A [in, r], B [r, out], s = lora_scale
llama.cpp: y = W x + (alpha / r) * B' (A' x)  lora_a ggml {in, r} = numpy [r, in], lora_b ggml {r, out} = numpy [out, r]
So lora_a = A.T, lora_b = B.T, alpha = s * r. The base GGUF is untouched; the adapter applies to the exact file.

    python -m luda.export runs/muse-r1 models/Muse-Glimmer-30B-Abliterated-Q4_K_M.gguf runs/muse-r1/muse-r1-lora.gguf
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

# HF-style module path (LUDA) -> llama.cpp tensor base name, per architecture family
_MUSE = {
    "self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k", "self_attn.v_proj": "attn_v",
    "self_attn.o_proj": "attn_output", "self_attn.g_proj": "attn_gate",
    "mlp.gate_proj": "ffn_gate", "mlp.up_proj": "ffn_up", "mlp.down_proj": "ffn_down",
}


def gguf_name(hf_module: str) -> str:
    m = re.match(r"model\.layers\.(\d+)\.(.+)$", hf_module)
    if not m or m.group(2) not in _MUSE:
        raise ValueError(f"no llama.cpp name for {hf_module}")
    return f"blk.{m.group(1)}.{_MUSE[m.group(2)]}.weight"


def export_lora(adapter_dir: str, base_gguf: str, out_path: str) -> dict:
    import mlx.core as mx
    from gguf import GGUFReader, GGUFWriter

    adir = Path(adapter_dir)
    cfg = json.loads((adir / "adapter_config.json").read_text())
    lp = cfg["lora_parameters"]
    rank, scale = int(lp["rank"]), float(lp["scale"])
    tensors = mx.load(str(adir / "adapters.safetensors"))
    arch_f = GGUFReader(base_gguf).fields["general.architecture"]
    arch = bytes(arch_f.parts[arch_f.data[0]]).decode()

    w = GGUFWriter(out_path, arch)
    w.add_string("general.type", "adapter")
    w.add_string("adapter.type", "lora")
    w.add_float32("adapter.lora.alpha", scale * rank)
    w.add_string("general.name", f"luda-lora-{adir.name}")
    n = 0
    for key in sorted(k for k in tensors if k.endswith(".lora_a")):
        mod = key[: -len(".lora_a")].removesuffix(".linear")
        mod = mod[: -len(".lora_a")] if mod.endswith(".lora_a") else mod
        base = gguf_name(mod)
        a = np.asarray(tensors[key].astype(mx.float32))                 # [in, r]
        b = np.asarray(tensors[key[: -len("lora_a")] + "lora_b"].astype(mx.float32))   # [r, out]
        w.add_tensor(base + ".lora_a", np.ascontiguousarray(a.T))        # [r, in]
        w.add_tensor(base + ".lora_b", np.ascontiguousarray(b.T))        # [out, r]
        n += 1
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return {"pairs": n, "rank": rank, "alpha": scale * rank, "out": out_path}


def main(argv=None):
    p = argparse.ArgumentParser("luda.export")
    p.add_argument("adapter_dir")
    p.add_argument("base_gguf")
    p.add_argument("out")
    a = p.parse_args(argv)
    print(json.dumps(export_lora(a.adapter_dir, a.base_gguf, a.out)))


if __name__ == "__main__":
    main()

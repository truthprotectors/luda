# LUDA: CUDA-style training for Apple Silicon

LUDA is a training stack for Apple Silicon Macs (M-series, tested on M3 Ultra Mac Studios) built on
[MLX](https://github.com/ml-explore/mlx) and Metal. It brings the pieces you expect from the CUDA world to the Mac:
a CUDA-to-Metal kernel compiler, a CUDA-runtime-style C API, NCCL-style collectives over Thunderbolt 5, quantized GEMM
kernels, and multi-Mac LoRA / full fine-tuning with the tools around it.

**Status: early and moving fast.** It trains real models (a 30B dense model with QLoRA across two Macs over
Thunderbolt 5), but it covers a small part of what CUDA does. See "What works" and "Not yet" below.

## Components

| Piece | CUDA analogue | What it does |
|---|---|---|
| `luda/` (`luda train`, `luda launch`) | PyTorch + torchrun | LoRA / QLoRA / full training on MLX, data parallel across Macs, speed-proportional batch balancing for Macs that are busy with other work, checkpoints and resume |
| `lccl/` | NCCL | C++ collectives (all-reduce, all-gather, reduce-scatter, broadcast) over TCP on Thunderbolt 5 point-to-point links; ~7.5 GB/s bus bandwidth on a 4-Mac mesh |
| `luda/lublas/` | cuBLAS | GEMM / GEMV that read GGUF Q4_K and Q6_K blocks directly (no dequantized copy), ~16 TFLOPS on M3 Ultra at large M |
| `luda/zero.py` | DeepSpeed ZeRO | ZeRO-1 / ZeRO-2 optimizer-state sharding (`--zero 1|2`) |
| `luda/ludacc/` | nvcc | Compiles a subset of CUDA C++ kernels to Metal Shading Language (libclang front end) |
| `libluda/` | CUDA runtime | `lu*` C API in Objective-C++ over Metal: memory, streams, events, kernel launch |
| `luda smi`, `luda prof`, `luda doctor` | nvidia-smi, Nsight | GPU / memory status per Mac, Chrome-trace profiling across ranks, preflight checks before a multi-Mac launch |

Models: loads Hugging Face safetensors (via `mlx-lm` architectures) and GGUF files (llama / qwen families, and
`muse-glimmer`), training K-quant GGUF weights in place as QLoRA. `python -m luda.export` writes a trained adapter as a
llama.cpp GGUF LoRA.

## Quick start

```bash
# on every Mac (same path everywhere)
git clone https://github.com/truthprotectors/luda /Users/Shared/luda
cd /Users/Shared/luda && sh scripts/setup-mac.sh

# one Mac
luda train --model <hf-dir-or-gguf> --data train.jsonl --steps 500 --lora-rank 16 --grad-checkpoint

# several Macs: preflight, then launch (each rank runs detached on its own Mac)
luda doctor --hostfile hosts/example-2mac.json --mesh hosts/example-mesh-2mac.json
luda launch --detached --hostfile hosts/example-2mac.json \
  --env LUDA_COLLECTIVES=lccl --env LUDA_LCCL_MESH=$PWD/hosts/example-mesh-2mac.json \
  --env LUDA_LCCL_BOOTSTRAP=<rank0-lan-ip>:5555 -- train --model <model> --data train.jsonl --balance 10
```

Data: JSONL with `{"text": ...}` or chat `{"messages": [...]}` rows.

## Running on Macs that do other work

LUDA was built on Macs that also serve models, so it guards the machine:
- `--balance N` re-splits each step's rows by measured speed; a busy Mac can drop to zero rows and sit out.
- Memory caps (`--mem-limit-gb`, `--cache-limit-gb`), wired buffers (`--wired-limit-gb`) and an in-process guard
  (`--footprint-cap-gb`) that stops the trainer before macOS has to kill something.
- `--thermal-pause`: a Mac at macOS thermal state "serious" sits steps out to cool.

macOS gotchas found the hard way (`luda doctor` checks them):
- Local Network privacy blocks LAN/Thunderbolt traffic from processes whose ssh session has ended; detached ranks
  run inside an `ssh 127.0.0.1` session (needs passwordless self-ssh).
- The application firewall can block incoming connections to the venv's Python.
- Do not profile large-model training with per-kernel timing: it forces evaluation inside autograd and defeats
  gradient checkpointing.

## Not yet

Fused training kernels (flash-attention backward, fused norms), ZeRO-3 / FSDP, broad model coverage, a PyTorch
compatibility layer ("Barricuda", in progress), self-healing restarts, and much of the tooling CUDA users expect.
GEMM reaches ~16 of the chip's ~25 FP16 TFLOPS.

## Tests

```bash
python -m pytest -q tests      # Metal tests run on macOS, are skipped elsewhere
```

## License

LUDA and Barricuda are licensed under the **GNU Affero General Public License v3.0** (AGPL-3.0, see `LICENSE`).
You may use, modify and distribute them; if you distribute a modified version or run one as a network service, you
must publish your changes under the AGPL-3.0.

**Commercial license:** to use LUDA or Barricuda in closed-source products or services without the AGPL obligations,
contact the truthprotectors organization (open a GitHub issue titled "Commercial license").

Built with help from several AI coding agents (Claude, Codex, Kimi, DeepSeek).

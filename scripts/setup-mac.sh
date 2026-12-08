#!/bin/bash
# Install LUDA on one Mac at /Users/Shared/luda (same path on every Mac, so `luda launch` works).
# Run ON the Mac after the source is in /Users/Shared/luda:  bash scripts/setup-mac.sh
# User-local only: uv in ~/.local/bin, Python 3.12 via uv, venv in /Users/Shared/luda/.venv. No sudo, no services.
set -euo pipefail
LUDA_HOME=${LUDA_HOME:-/Users/Shared/luda}
MLX_VERSION=${MLX_VERSION:-0.32.5}       # identical on every Mac (collectives need matching builds)
MLX_LM_VERSION=${MLX_LM_VERSION:-0.32.2}
cd "$LUDA_HOME"
UV=~/.local/bin/uv
if [ ! -x "$UV" ]; then
  curl -LsSf https://astral.sh/uv/install.sh | env UV_NO_MODIFY_PATH=1 sh
fi
[ -x .venv/bin/python ] || "$UV" venv -q --python 3.12 .venv
"$UV" pip install -q --python .venv/bin/python "mlx==$MLX_VERSION" "mlx-lm==$MLX_LM_VERSION" pytest numpy gguf libclang==18.1.1 pyobjc-framework-Metal
"$UV" pip install -q --python .venv/bin/python -e .
.venv/bin/luda info
.venv/bin/python -m pytest -q tests

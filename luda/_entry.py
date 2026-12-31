"""Script entry for mlx.launch (it runs a file, not -m)."""
import os
import sys

# Python puts this file's directory (luda/) first on sys.path, so `import gguf` would find luda/gguf.py instead of
# the gguf package. Drop it; the package itself is importable from the install.
_here = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != _here]

from luda.cli import main  # noqa: E402

main()

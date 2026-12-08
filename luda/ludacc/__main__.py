"""Command line entry point (no Apple tools or CUDA SDK required)."""
import argparse
from pathlib import Path
import sys

from . import CompileError, compile_file


def main() -> int:
    parser = argparse.ArgumentParser(description="Compile the ludacc CUDA subset to Metal")
    parser.add_argument("source", type=Path)
    parser.add_argument("--emit-msl", required=True, type=Path)
    parser.add_argument("--emit-abi", required=True, type=Path)
    args = parser.parse_args()
    try:
        msl, abi = compile_file(args.source)
        args.emit_msl.write_text(msl, encoding="utf-8")
        args.emit_abi.write_text(abi, encoding="utf-8")
    except (CompileError, OSError) as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

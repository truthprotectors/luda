"""nccl-tests-style all-reduce sweep: python -m luda.lccl_perf --help."""
import argparse
from contextlib import ExitStack, closing
import time
import numpy as np
from .lccl import Comm


def size(text):
    text = text.upper().rstrip("B")
    scale = {"K": 1024, "M": 1024**2, "G": 1024**3}
    return int(float(text[:-1]) * scale[text[-1]]) if text[-1:] in scale else int(text)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("-b", "--min-bytes", type=size, default=8)
    p.add_argument("-e", "--max-bytes", type=size, default=256 * 1024**2)
    p.add_argument("-f", "--factor", type=float, default=2)
    p.add_argument("-i", "--iters", type=int, default=20)
    p.add_argument("-w", "--warmup", type=int, default=5)
    p.add_argument("--dtype", choices=["f32", "f16", "bf16"], default="f32")
    p.add_argument("--op", choices=["sum", "avg", "max"], default="sum")
    p.add_argument("--verify", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--raw-tcp", action="store_true", help="socket-only two-phase payload ceiling (no reduction)")
    args = p.parse_args()
    if args.min_bytes < 1 or args.max_bytes < args.min_bytes or args.factor <= 1 or args.iters < 1 or args.warmup < 0:
        p.error("invalid size range, factor, or iteration count")
    if args.raw_tcp and (args.dtype != "f32" or args.op != "sum"):
        p.error("--raw-tcp measures byte traffic; use default --dtype f32 --op sum")
    with Comm.from_env() as comm, ExitStack() as stack:
        raw = None
        if args.raw_tcp:
            from .lccl_raw import RawTCP
            raw = stack.enter_context(closing(RawTCP(comm)))
        if comm.rank == 0:
            print(f"# {"RAW TCP" if raw else "LCCL TCP CPU"} ranks={comm.nranks} dtype={args.dtype} op={args.op}", flush=True)
            print("# bytes count mode time_us algbw_GB/s busbw_GB/s verify", flush=True)
        nbytes = args.min_bytes
        dt = {"f32": np.float32, "f16": np.float16, "bf16": np.uint16}[args.dtype]
        while nbytes <= args.max_bytes:
            count = max(1, nbytes // np.dtype(dt).itemsize)
            # Identical exactly representable rank inputs avoid overflow at large worlds.
            values = np.resize(np.arange(17, dtype=np.float32) / 32, count)
            x = ((values.view(np.uint32) >> 16).astype(np.uint16) if args.dtype == "bf16" else values.astype(dt, copy=False))
            expected = values * (comm.nranks if args.op == "sum" else 1)
            if args.dtype == "bf16":
                bits = expected.view(np.uint32)
                expected = ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16).astype(np.uint16)
            else:
                expected = expected.astype(dt)
            if raw:
                raw.prepare(x.nbytes)
            for inplace in ((False,) if raw else (False, True)):
                out = x.copy() if inplace else np.empty_like(x)
                for _ in range(args.warmup):
                    if inplace:
                        out[:] = x
                    raw.run() if raw else comm.all_reduce(out if inplace else x, args.op, out=out)
                comm.barrier()
                elapsed = 0.0
                for _ in range(args.iters):
                    if inplace:
                        out[:] = x
                    start = time.perf_counter()
                    raw.run() if raw else comm.all_reduce(out if inplace else x, args.op, out=out)
                    elapsed += time.perf_counter() - start
                failed = args.verify and (not raw.verify() if raw else not np.array_equal(out, expected))
                # Every rank reports correctness; rank 0 reports the slowest rank's time.
                summary = comm.all_reduce(np.array([elapsed / args.iters, float(failed)], np.float32), "max")
                sec = float(summary[0])
                bw = x.nbytes / sec / 1e9
                if comm.rank == 0:
                    print(f"{x.nbytes:10d} {count:10d} {'raw' if raw else ('in' if inplace else 'out'):3s} {sec*1e6:10.2f} {bw:10.4f} {bw*2*(comm.nranks-1)/comm.nranks:10.4f} {'FAIL' if summary[1] else ('OK' if args.verify else 'off')}", flush=True)
                if summary[1]:
                    raise RuntimeError("verification failed")
            nbytes = max(nbytes + 1, int(nbytes * args.factor))



if __name__ == "__main__":
    main()

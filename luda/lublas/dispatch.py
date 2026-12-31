"""Shared, measurement-free launch policy (also usable without MLX)."""

def choose_tile(m, c):
    """Shape-only dispatch; c is the output width (K for dX).

    Double the group count below 1024 baseline groups on the 80-core GPU.
    No timings or array values participate in tracing this decision.
    """
    if m <= 8:
        return (1, 16)
    # Measured on M3 Ultra (2026-12-07, N=K=4096): 32x64 helps only below 512 groups (M<=256: 5.9-8.2 vs ~3-6
    # TFLOPS); at M=512 (512 groups) 64x64 was faster (11.8 vs 10.6). So the threshold is 512 groups, not 1024.
    return (32 if ((m+63)//64)*((c+63)//64) < 512 else 64, 64)



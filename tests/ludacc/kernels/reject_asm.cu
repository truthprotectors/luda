__global__ void bad(float* out) {
    asm volatile("mov.f32 %0, 0;" : "=f"(out[0]));
}

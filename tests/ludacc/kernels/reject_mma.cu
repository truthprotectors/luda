__global__ void bad() {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32;");
}

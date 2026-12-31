__global__ void bad() {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;");
}

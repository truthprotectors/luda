__global__ void child() {}
__global__ void bad() {
    child<<<1, 1>>>();
}

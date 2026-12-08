__global__ void bad(float* out) {
    double value = 1.0;
    out[0] = value;
}

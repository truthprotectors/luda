__global__ void bad() {
    nvcuda::wmma::fragment<int> fragment;
}

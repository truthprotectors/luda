__global__ void bad() {
    cooperative_groups::this_grid().sync();
}

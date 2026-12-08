// Raw pointer tables cannot become Metal buffer arguments.
__global__ void bad(float** table) {}

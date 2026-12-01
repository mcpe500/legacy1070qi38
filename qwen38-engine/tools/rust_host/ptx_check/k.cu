extern "C" __global__ void gemv_row(const int* w, const int* x, const float* scale, float* y, int k4) {
    int acc = 0; const int* row = w + (size_t)blockIdx.x * k4;
    for (int i = threadIdx.x; i < k4; i += blockDim.x) acc = __dp4a(row[i], x[i], acc);
    atomicAdd(y + blockIdx.x, (float)acc * scale[blockIdx.x]);
}

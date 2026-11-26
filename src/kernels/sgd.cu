#include "kernel/cuda_utils.cuh"
#include "kernel/linear.cuh"
#include "optim/sgd.cuh"

__global__ void sgd_kernel(float *d_param, const float *d_grad, float lr,
                           int n) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;

  if (idx < n) {
    d_param[idx] -= lr * d_grad[idx];
  }
}

void gpuSgdStep(GpuMlp &gpu_mlp, float lr, cudaStream_t stream) {
  const int n = sizeof(gpu_mlp.layers) / sizeof(gpu_mlp.layers[0]);
  for (int i = 0; i < n; i++) {
    GpuLinearLayer &layer = gpu_mlp.layers[i];
    const int w_count = layer.in_dim * layer.out_dim;
    const int b_count = layer.out_dim;

    sgd_kernel<<<compute_grid_size(w_count), THREADS_PER_BLOCK, 0, stream>>>(
        layer.weight, layer.grad_weight, lr, w_count);
    CUDA_CHECK_LAST_ERROR();

    transpose_weight_kernel<<<compute_grid_size(w_count), THREADS_PER_BLOCK, 0, stream>>>(
        layer.weight, layer.weight_T, layer.in_dim, layer.out_dim);
    CUDA_CHECK_LAST_ERROR();

    sgd_kernel<<<compute_grid_size(b_count), THREADS_PER_BLOCK, 0, stream>>>(
        layer.bias, layer.grad_bias, lr, b_count);
    CUDA_CHECK_LAST_ERROR();
  }
}

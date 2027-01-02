#include "kernel/latent_coordinate_attention.cuh"

void gpuProjectKV(const GpuAttentionWeights &weights, const float *d_latents,
                  const GpuAttentionCache &cache, cudaStream_t stream) {
  const int rows = cache.batch * cache.latents;
  const int out_dim = 2 * cache.latent_dim;
  const dim3 tiled_block(TILE_SIZE, TILE_SIZE);

  linear_forward_kernel<<<tiled_grid(rows, out_dim), tiled_block, 0, stream>>>(
      d_latents, weights.w_KV, weights.b_KV, cache.KV, rows, cache.latent_dim,
      out_dim);
  CUDA_CHECK_LAST_ERROR();
}

void gpuAttend(const GpuAttentionWeights &weights, const float *d_features,
               const GpuAttentionCache &cache, cudaStream_t stream) {
  const int rows = cache.batch * cache.points;
  const int out_dim = 2 * cache.latent_dim;
  dim3 tiled_block(TILE_SIZE, TILE_SIZE);

  linear_forward_kernel<<<tiled_grid(rows, out_dim), tiled_block, 0, stream>>>(
      d_features, weights.w_Q, weights.b_Q, cache.Q, rows, cache.input_dim,
      cache.latent_dim);
  CUDA_CHECK_LAST_ERROR();
}

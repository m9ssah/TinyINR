#pragma once

#include "kernel/cuda_utils.cuh"

#include "kernel/linear.cuh"
#include "ops/attention.h"

struct GpuAttentionWeights {
  float *w_Q;  // [input_dim, latent_dim]
  float *b_Q;  // [latent_dim]
  float *w_KV; // [latent_dim, 2 * latent_dim]
  float *b_KV; // [2 * latent_dim]
  float *w_O;  // [latent_dim, latent_dim]
  float *b_O;  // [latent_dim]
};

struct GpuAttentionCache {
  float *Q;
  float *KV;
  float *scores;
  float *heads;
  float *output;
  int batch;
  int points;
  int latents;
  int input_dim;
  int latent_dim;
  int num_heads;
};

// computes KV = latents * w_KV + b_KV
void gpuProjectKV(const GpuAttentionWeights &weights, const float *d_latents,
                  const GpuAttentionCache &cache, cudaStream_t stream = 0);

// computes Q = features * w_Q + b_Q
void gpuAttend(const GpuAttentionWeights &weights, const float *d_features,
               const GpuAttentionCache &cache, cudaStream_t stream = 0);

inline GpuAttentionWeights
uploadAttentionWeights(const AttentionWeights &weights) {
  GpuAttentionWeights gpu;
  const size_t w_Q_count = static_cast<size_t>(weights.w_Q.numel());
  gpu.w_Q = cuda_alloc(w_Q_count);
  cuda_h2d(gpu.w_Q, weights.w_Q.data(), w_Q_count);

  const size_t b_Q_count = static_cast<size_t>(weights.b_Q.numel());
  gpu.b_Q = cuda_alloc(b_Q_count);
  cuda_h2d(gpu.b_Q, weights.b_Q.data(), b_Q_count);

  const size_t w_KV_count = static_cast<size_t>(weights.w_KV.numel());
  gpu.w_KV = cuda_alloc(w_KV_count);
  cuda_h2d(gpu.w_KV, weights.w_KV.data(), w_KV_count);

  const size_t b_KV_count = static_cast<size_t>(weights.b_KV.numel());
  gpu.b_KV = cuda_alloc(b_KV_count);
  cuda_h2d(gpu.b_KV, weights.b_KV.data(), b_KV_count);

  const size_t w_O_count = static_cast<size_t>(weights.w_O.numel());
  gpu.w_O = cuda_alloc(w_O_count);
  cuda_h2d(gpu.w_O, weights.w_O.data(), w_O_count);

  const size_t b_O_count = static_cast<size_t>(weights.b_O.numel());
  gpu.b_O = cuda_alloc(b_O_count);
  cuda_h2d(gpu.b_O, weights.b_O.data(), b_O_count);

  return gpu;
}

inline void freeGpuAttentionWeights(GpuAttentionWeights &weights) {
  cudaFree(weights.w_Q);
  cudaFree(weights.b_Q);
  cudaFree(weights.w_KV);
  cudaFree(weights.b_KV);
  cudaFree(weights.w_O);
  cudaFree(weights.b_O);
}

inline GpuAttentionCache allocAttentionCache(const AttentionConfig &config,
                                             int batch, int points) {
  GpuAttentionCache cache;

  cache.batch = batch;
  cache.points = points;
  cache.latents = int64t_to_int(config.num_latents);
  cache.input_dim = int64t_to_int(config.input_dim);
  cache.latent_dim = int64t_to_int(config.latent_dim);
  cache.num_heads = int64t_to_int(config.num_heads);

  const size_t Q_count = static_cast<size_t>(batch) * points * cache.latent_dim;
  cache.Q = cuda_alloc(Q_count);

  const size_t KV_count =
      static_cast<size_t>(batch) * cache.latents * (2 * cache.latent_dim);
  cache.KV = cuda_alloc(KV_count);

  const size_t scores_count =
      int64t_to_int(static_cast<int64_t>(batch) * cache.num_heads *
                    cache.points * cache.latents);
  cache.scores = cuda_alloc(scores_count);

  const size_t heads_count =
      static_cast<size_t>(batch) * points * cache.latent_dim;
  cache.heads = cuda_alloc(heads_count);

  const size_t output_count =
      static_cast<size_t>(batch) * cache.points * cache.latent_dim;
  cache.output = cuda_alloc(output_count);

  return cache;
}

inline void freeGpuAttentionCache(GpuAttentionCache &cache) {
  cudaFree(cache.Q);
  cudaFree(cache.KV);
  cudaFree(cache.scores);
  cudaFree(cache.heads);
  cudaFree(cache.output);
}

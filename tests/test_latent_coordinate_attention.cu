#undef NDEBUG

#include <cassert>
#include <iostream>
#include <random>
#include <vector>

#include "kernel/cuda_utils.cuh"
#include "kernel/latent_coordinate_attention.cuh"
#include "ops/attention.h"

static void fill_random(Tensor &t, std::mt19937 &rng) {
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  for (int64_t i = 0; i < t.numel(); ++i) {
    t.data()[static_cast<size_t>(i)] = dist(rng);
  }
}

void testProjections(int B, int N, int L, int in, int D, int H, uint32_t seed) {
  std::mt19937 rng(seed);

  Tensor w_Q({in, D});
  Tensor b_Q({D});
  Tensor w_KV({D, 2 * D});
  Tensor b_KV({2 * D});
  Tensor w_O({D, D});
  Tensor b_O({D});

  fill_random(w_Q, rng);
  fill_random(b_Q, rng);
  fill_random(w_KV, rng);
  fill_random(b_KV, rng);
  fill_random(w_O, rng);
  fill_random(b_O, rng);

  Tensor features({B, N, in}); // Q
  Tensor latents({B, L, D});   // KV
  fill_random(features, rng);
  fill_random(latents, rng);

  AttentionWeights weights{w_Q, b_Q, w_KV, b_KV, w_O, b_O};
  AttentionInputs inputs{features, latents};
  AttentionConfig config{in, D, H, L};

  AttentionDebug debug;
  attention(weights, inputs, config, &debug);

  GpuAttentionWeights gpu = uploadAttentionWeights(weights);
  GpuAttentionCache cache = allocAttentionCache(config, B, N);

  const size_t features_count = static_cast<size_t>(features.numel());
  float *d_features = cuda_alloc(features_count);
  cuda_h2d(d_features, features.data(), features_count);

  const size_t latents_count = static_cast<size_t>(latents.numel());
  float *d_latents = cuda_alloc(latents_count);
  cuda_h2d(d_latents, latents.data(), latents_count);

  gpuProjectKV(gpu, d_latents, cache);
  gpuAttend(gpu, d_features, cache);

  std::vector<float> KV(debug.KV.size());
  std::vector<float> Q(debug.Q.size());
  cuda_d2h(KV.data(), cache.KV, KV.size());
  cuda_d2h(Q.data(), cache.Q, Q.size());

  assert(check_parity(debug.KV.data(), KV.data(), KV.size()));
  assert(check_parity(debug.Q.data(), Q.data(), Q.size()));

  freeGpuAttentionWeights(gpu);
  freeGpuAttentionCache(cache);
  cudaFree(d_features);
  cudaFree(d_latents);
}

int main() {
  testProjections(2, 3, 4, 5, 8, 2, 42);
  testProjections(2, 37, 5, 34, 12, 3, 123);

  std::cout << "test_latent_coordinate_attention PASS\n";
}
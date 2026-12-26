#include "kernel/cicfm.cuh"
#include "kernel/cuda_utils.cuh"
#include "kernel/philox.cuh"

__global__ void cicfm_assembly_kernel(const float *d_features,
                                      const float *d_z0, const float *d_z1,
                                      const float *d_t, float *d_zt,
                                      float *d_target_velocity, float *d_input,
                                      int rows, int feature_dim, int channels) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= rows) {
    return;
  }

  const int in_dim = feature_dim + channels + 1;
  const float time = d_t[idx];

  // input row layout: [features | zt | t]
  for (int f = 0; f < feature_dim; f++) {
    d_input[idx * in_dim + f] = d_features[idx * feature_dim + f];
  }

  for (int c = 0; c < channels; c++) {
    const float z0 = d_z0[idx * channels + c];
    const float z1 = d_z1[idx * channels + c];
    const float zt = (1.0f - time) * z0 + time * z1;

    d_zt[idx * channels + c] = zt;
    d_target_velocity[idx * channels + c] = z1 - z0;
    d_input[idx * in_dim + feature_dim + c] = zt;
  }

  d_input[idx * in_dim + feature_dim + channels] = time;
}

__global__ void cicfm_noise_kernel(float *d_z0, float *d_t, uint64_t seed,
                                   uint64_t step, int rows, int channels) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;

  if (idx < rows) {
    uint4_rng rng = philox_sample(seed, idx, step, kPhiloxCicfmNoise);
    for (int c = 0; c < channels; c++) {
      uint32_t rand_val = (c == 0) ? rng.x : (c == 1) ? rng.y : rng.z;
      d_z0[idx * channels + c] = uint_to_uniform_float(rand_val);
    }
    d_t[idx] = uint_to_uniform_float(rng.w);
  }
}

void gpuCicfmAssembly(const float *d_features, const float *d_z0,
                      const float *d_z1, const float *d_t, float *d_zt,
                      float *d_target_velocity, float *d_input, int rows,
                      int feature_dim, int channels, cudaStream_t stream) {
  cicfm_assembly_kernel<<<compute_grid_size(rows), THREADS_PER_BLOCK, 0,
                          stream>>>(d_features, d_z0, d_z1, d_t, d_zt,
                                    d_target_velocity, d_input, rows,
                                    feature_dim, channels);
  CUDA_CHECK_LAST_ERROR();
}

void gpuCicfmNoise(float *d_z0, float *d_t, uint64_t seed, uint64_t step,
                   int rows, int channels, cudaStream_t stream) {

  if (channels > 3) {
    throw std::invalid_argument("gpuCicfmNoise: at most 3 channels");
  }
  cicfm_noise_kernel<<<compute_grid_size(rows), THREADS_PER_BLOCK, 0, stream>>>(
      d_z0, d_t, seed, step, rows, channels);
  CUDA_CHECK_LAST_ERROR();
}
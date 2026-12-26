#pragma once

#include <cuda_runtime.h>
#include <limits>
#include <math.h>
#include <stdexcept>
#include <stdio.h>
#include <stdlib.h>
#include <string>

// usage example: CUDA_CHECK(cudaMalloc(...));
#define CUDA_CHECK(call)                                                       \
  do {                                                                         \
    cudaError_t _err = (call);                                                 \
    if (_err != cudaSuccess) {                                                 \
      fprintf(stderr, "[CUDA ERROR] %s:%d  %s\n", __FILE__, __LINE__,          \
              cudaGetErrorString(_err));                                       \
      exit(EXIT_FAILURE);                                                      \
    }                                                                          \
  } while (0)

// usage example: CUDA_CHECK_LAST_ERROR()
#define CUDA_CHECK_LAST_ERROR()                                                \
  do {                                                                         \
    cudaError_t _err = cudaGetLastError();                                     \
    if (_err != cudaSuccess) {                                                 \
      fprintf(stderr, "[KERNEL LAUNCH ERROR] %s:%d  %s\n", __FILE__, __LINE__, \
              cudaGetErrorString(_err));                                       \
      exit(EXIT_FAILURE);                                                      \
    }                                                                          \
  } while (0)

// default num, can be overwritten
#ifndef THREADS_PER_BLOCK
#define THREADS_PER_BLOCK 256
#endif

inline int compute_grid_size(int total_elements,
                             int threads_per_block = THREADS_PER_BLOCK) {
  return (total_elements + threads_per_block - 1) / threads_per_block;
}

inline float *cuda_alloc(size_t count) {
  float *ptr = nullptr;
  CUDA_CHECK(cudaMalloc((void **)&ptr, count * sizeof(float)));
  return ptr;
}

inline float *cuda_alloc_pinned(size_t count) {
  float *ptr = nullptr;
  CUDA_CHECK(cudaMallocHost((void **)&ptr, count * sizeof(float)));
  return ptr;
}

inline void cuda_h2d(float *d_dst, const float *h_src, size_t count) {
  CUDA_CHECK(
      cudaMemcpy(d_dst, h_src, count * sizeof(float), cudaMemcpyHostToDevice));
}

inline void cuda_h2d_async(float *d_dst, const float *h_src, size_t count,
                           cudaStream_t stream) {
  CUDA_CHECK(cudaMemcpyAsync(d_dst, h_src, count * sizeof(float),
                             cudaMemcpyHostToDevice, stream));
}

inline void cuda_d2h(float *h_dst, const float *d_src, size_t count) {
  CUDA_CHECK(
      cudaMemcpy(h_dst, d_src, count * sizeof(float), cudaMemcpyDeviceToHost));
}

inline void cuda_d2h_async(float *h_dst, const float *d_src, size_t count,
                           cudaStream_t stream) {
  CUDA_CHECK(cudaMemcpyAsync(h_dst, d_src, count * sizeof(float),
                             cudaMemcpyDeviceToHost, stream));
}

inline void cuda_free_pinned(float *p) { CUDA_CHECK(cudaFreeHost(p)); }

inline int int64t_to_int(int64_t in, const char *name = "value") {
  if (in > std::numeric_limits<int>::max() ||
      in < std::numeric_limits<int>::min()) {
    throw std::overflow_error(std::string(name) + " = " + std::to_string(in) +
                              " does not fit in int");
  }
  return static_cast<int>(in);
}

inline bool check_parity(const float *cpu_out, const float *gpu_out, int count,
                         float tol = 1e-5f) {
  double max_err = 0.0;
  for (int i = 0; i < count; i++) {
    double diff = fabs((double)cpu_out[i] - (double)gpu_out[i]);
    if (diff > max_err)
      max_err = diff;
    if (diff > tol) {
      fprintf(stderr, "[PARITY FAIL] index %d: cpu=%f  gpu=%f  diff=%e\n", i,
              cpu_out[i], gpu_out[i], diff);
      return false;
    }
  }
  printf("[PARITY PASS] max absolute error = %e\n", max_err);
  return true;
}

inline bool check_parity_rel(const float *cpu_out, const float *gpu_out,
                             int count, float rel, float abs_tol = 1e-5f) {
  double max_err = 0.0;
  for (int i = 0; i < count; i++) {
    double diff = fabs((double)cpu_out[i] - (double)gpu_out[i]);
    double tol = abs_tol + rel * fabs((double)cpu_out[i]);
    if (diff > max_err)
      max_err = diff;
    if (diff > tol) {
      fprintf(stderr, "[PARITY REL FAIL] index %d: cpu=%f  gpu=%f  diff=%e\n",
              i, cpu_out[i], gpu_out[i], diff);
      return false;
    }
  }
  printf("[PARITY REL PASS] max absolute error = %e\n", max_err);
  return true;
}

struct GpuTimer {
  cudaEvent_t t_start, t_stop;

  GpuTimer() {
    CUDA_CHECK(cudaEventCreate(&t_start));
    CUDA_CHECK(cudaEventCreate(&t_stop));
  }

  ~GpuTimer() {
    cudaEventDestroy(t_start);
    cudaEventDestroy(t_stop);
  }

  void start() { CUDA_CHECK(cudaEventRecord(t_start)); }

  void stop() {
    CUDA_CHECK(cudaEventRecord(t_stop));
    CUDA_CHECK(cudaEventSynchronize(t_stop));
  }

  float elapsed_ms() const {
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, t_start, t_stop));
    return ms;
  }
};

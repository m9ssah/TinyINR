#pragma once
#include "nn/gpu_mlp.cuh"

void gpuMlpForward(const GpuMlp &mlp, const GpuForwardCache &cache,
                   cudaStream_t stream = 0);

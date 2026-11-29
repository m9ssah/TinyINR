#pragma once

#include "kernel/coordinate_priority.cuh"
#include "kernel/train_step.cuh"
#include "training/train_step.h"

// Owns all three contexts. Do not copy or modify configuration/dimensions.
// Default stream on the creating device. step advances only on success.
struct GpuSampledTrainContext {
  GpuCoordinateSampler sampler;
  GpuCoordinatePriority priority;
  GpuTrainContext training;
  TrainStepConfig config;
  float beta;
  uint64_t step;
  bool failed;
};

// Optional borrowed device probes for CPU/GPU parity. Supply each pair together.
// indices/probabilities [B,K] override selection; z0 [B,K,C], t [B,K,1]
// override CICFM generation. No probes may alias context-owned buffers.
struct GpuSampledTrainProbes {
  const int64_t *indices = nullptr;
  const double *probabilities = nullptr;
  const float *z0 = nullptr;
  const float *t = nullptr;
};

struct GpuSampledTrainResult {
  GpuTrainStepResult training;
  const int64_t *indices;
  const double *probabilities;
  const float *residuals;
};

GpuSampledTrainContext createGpuSampledTrainContext(const Mlp &model,
    const Tensor &coordinates, const Tensor &targets, int K,
    const TrainStepConfig &config, const SamplingConfig &sampling = {},
    uint64_t selection_seed = 0, float beta = 0.90f);
void freeGpuSampledTrainContext(GpuSampledTrainContext &context);

// sample -> fused gather/embedding -> SGD training -> residuals -> priority EMA.
// Result views last until next call/free. No per-step allocations, input uploads,
// or compulsory loss download; validation status readbacks synchronize stages.
// A validation exception inside the step poisons the context: free/recreate.
// CUDA runtime/launch failures retain the project's process-exit behavior.
// Late failures do not roll back model weights; priorities publish atomically.
GpuSampledTrainResult gpuSampledTrainStep(GpuSampledTrainContext &context,
    const GpuSampledTrainProbes &probes = {});

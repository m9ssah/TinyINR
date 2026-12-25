#pragma once
#include "nn/gpu_mlp.cuh"
#include "optim/adamw.cuh"
#include "training/loss.h"

struct GpuTrainContext {
  GpuMlp mlp;
  GpuForwardCache cache;
  float *d_features; // [rows, feature_dim]
  float *d_targets;  // [rows, channels]
  float *d_z0;       // uploaded per step (cicfm input) starting point
  float *d_t;        // uploaded per step (cicfm input) time/clock
  float *d_zt;       // kernel assembly (cicfm output)  current position
  float *d_velocity; // kernel assembly (cicfm output)
  float *d_loss;     // [1]
  float *h_loss;     // [1] pinned host copy of d_loss
  int rows;
  int feature_dim;
  int channels;
  cudaStream_t stream;
  LossMode mode;
};

GpuTrainContext createGpuTrainContext(const Mlp &model, const MlpConfig &config,
                                      int rows, int feature_dim, int channels);

void gpuUploadTrainData(GpuTrainContext &ctx, const Tensor &features,
                        const Tensor &targets, LossMode mode = LossMode::MSE);

void gpuTrainStepResident(GpuTrainContext &ctx, GpuAdamW &adamw,
                          const AdamWConfig &cfg, uint64_t noise_seed = 0);

float gpuReadLoss(const GpuTrainContext &ctx);

void freeGpuTrainContext(GpuTrainContext &ctx);

float gpuTrainStep(GpuTrainContext &ctx, LossMode mode, const Tensor &features,
                   const Tensor &targets, const Tensor *z0, const Tensor *t,
                   float lr);

void gpuForwardBackward(GpuTrainContext &ctx, const float *loss_target);

const float *gpuPrepareBatch(GpuTrainContext &ctx, uint64_t noise_seed,
                             uint64_t step);
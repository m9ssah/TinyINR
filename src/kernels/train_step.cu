#include "kernel/train_step.cuh"

#include <cassert>
#include <stdexcept>

#include "kernel/cicfm.cuh"
#include "kernel/cuda_utils.cuh"
#include "kernel/mlp_backward.cuh"
#include "kernel/mlp_forward.cuh"
#include "kernel/mse.cuh"
#include "optim/sgd.cuh"

GpuTrainContext createGpuTrainContext(const Mlp &model, const MlpConfig &config,
                                      int rows, int feature_dim, int channels) {
  GpuTrainContext ctx;
  ctx.mlp = uploadMlp(model);
  ctx.cache = allocForwardCache(config, rows);
  ctx.d_features = cuda_alloc(static_cast<size_t>(rows) * feature_dim);
  ctx.d_targets = cuda_alloc(static_cast<size_t>(rows) * channels);
  ctx.d_z0 = cuda_alloc(static_cast<size_t>(rows) * channels);
  ctx.d_t = cuda_alloc(static_cast<size_t>(rows));
  ctx.d_zt = cuda_alloc(static_cast<size_t>(rows) * channels);
  ctx.d_velocity = cuda_alloc(static_cast<size_t>(rows) * channels);
  ctx.d_loss = cuda_alloc(1);
  ctx.h_loss = cuda_alloc_pinned(1);
  ctx.rows = rows;
  ctx.feature_dim = feature_dim;
  ctx.channels = channels;
  CUDA_CHECK(cudaStreamCreate(&ctx.stream));
  return ctx;
}

void freeGpuTrainContext(GpuTrainContext &ctx) {
  freeGpuMlp(ctx.mlp);
  freeForwardCache(ctx.cache);
  cudaFree(ctx.d_features);
  cudaFree(ctx.d_targets);
  cudaFree(ctx.d_z0);
  cudaFree(ctx.d_t);
  cudaFree(ctx.d_zt);
  cudaFree(ctx.d_velocity);
  cudaFree(ctx.d_loss);
  cuda_free_pinned(ctx.h_loss);
  cudaStreamDestroy(ctx.stream);
}

float gpuTrainStep(GpuTrainContext &ctx, LossMode mode, const Tensor &features,
                   const Tensor &targets, const Tensor *z0, const Tensor *t,
                   float lr) { // TODO: will retire this soon
  const int rows = ctx.rows;
  const int out_count = rows * ctx.channels;

  // choose the model input and the loss target
  const float *loss_target;
  if (mode == LossMode::CICFM) {
    assert(z0 != nullptr && t != nullptr);
    cuda_h2d(ctx.d_targets, targets.data(), static_cast<size_t>(out_count));
    cuda_h2d(ctx.d_features, features.data(),
             static_cast<size_t>(rows) * ctx.feature_dim);
    cuda_h2d(ctx.d_z0, z0->data(), static_cast<size_t>(out_count));
    cuda_h2d(ctx.d_t, t->data(), static_cast<size_t>(rows));
    gpuCicfmAssembly(ctx.d_features, ctx.d_z0, ctx.d_targets, ctx.d_t, ctx.d_zt,
                     ctx.d_velocity, ctx.cache.input, rows, ctx.feature_dim,
                     ctx.channels, ctx.stream);
    loss_target = ctx.d_velocity;
  } else {
    assert(z0 == nullptr && t == nullptr);
    gpuUploadTrainData(ctx, features, targets);
    loss_target = ctx.d_targets;
  }

  gpuForwardBackward(ctx, loss_target);
  gpuSgdStep(ctx.mlp, lr, ctx.stream);
  return gpuReadLoss(ctx);
}

void gpuUploadTrainData(GpuTrainContext &ctx, const Tensor &features,
                        const Tensor &targets, LossMode mode) {
  const int expected_in = (mode == LossMode::CICFM)
                              ? ctx.feature_dim + ctx.channels + 1
                              : ctx.feature_dim;
  if (ctx.mlp.layers[0].in_dim != expected_in) {
    throw std::invalid_argument(
        "gpuUploadTrainData: model input width != expected input width");
  }

  const size_t feature_count = static_cast<size_t>(ctx.rows) * ctx.feature_dim;
  const size_t target_count = static_cast<size_t>(ctx.rows) * ctx.channels;

  if (static_cast<size_t>(features.numel()) != feature_count ||
      static_cast<size_t>(targets.numel()) != target_count) {
    throw std::invalid_argument(
        "gpuUploadTrainData: features/targets don't match context shape");
  }

  ctx.mode = mode;

  float *d_dst = (mode == LossMode::CICFM) ? ctx.d_features : ctx.cache.input;
  cuda_h2d_async(d_dst, features.data(), feature_count, ctx.stream);
  cuda_h2d_async(ctx.d_targets, targets.data(), target_count, ctx.stream);
}

void gpuTrainStepResident(GpuTrainContext &ctx, GpuAdamW &adamw,
                          const AdamWConfig &cfg, uint64_t noise_seed) {
  const float *loss_target = gpuPrepareBatch(ctx, noise_seed, adamw.step);
  gpuForwardBackward(ctx, loss_target);
  gpuAdamWStep(ctx.mlp, adamw, cfg, ctx.stream);
}

float gpuReadLoss(const GpuTrainContext &ctx) {
  cuda_d2h_async(ctx.h_loss, ctx.d_loss, 1, ctx.stream);
  CUDA_CHECK(cudaStreamSynchronize(ctx.stream));
  return *(ctx.h_loss) / static_cast<float>(ctx.rows * ctx.channels);
}

const float *gpuPrepareBatch(GpuTrainContext &ctx, uint64_t noise_seed,
                             uint64_t step) {
  if (ctx.mode == LossMode::MSE) {
    return ctx.d_targets;
  }

  gpuCicfmNoise(ctx.d_z0, ctx.d_t, noise_seed, step, ctx.rows, ctx.channels,
                ctx.stream);
  gpuCicfmAssembly(ctx.d_features, ctx.d_z0, ctx.d_targets, ctx.d_t, ctx.d_zt,
                   ctx.d_velocity, ctx.cache.input, ctx.rows, ctx.feature_dim,
                   ctx.channels, ctx.stream);

  return ctx.d_velocity;
}

void gpuForwardBackward(GpuTrainContext &ctx, const float *loss_target) {
  gpuZeroGrad(ctx.mlp, ctx.stream);
  gpuMlpForward(ctx.mlp, ctx.cache, ctx.stream);
  gpuMseLossAndGrad(ctx.cache.output, loss_target, ctx.d_loss,
                    ctx.cache.grad_output, ctx.rows * ctx.channels, ctx.stream);
  gpuMlpBackward(ctx.mlp, ctx.cache, ctx.stream);
}
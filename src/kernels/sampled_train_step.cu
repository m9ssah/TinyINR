#include "kernel/sampled_train_step.cuh"

#include <cmath>
#include <curand_kernel.h>

#include "kernel/coordinate_gather.cuh"
#include "kernel/sampling_utils.cuh"

namespace {
// Domain bits match the sampler's sequence packing; noise and time never use
// domain 0, even when the selection and training seeds happen to be identical.
__global__ void cicfmProbes(float *z0, float *t, int values, int rows,
                            uint64_t seed, uint64_t step, bool deterministic) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= values) return;
  if (deterministic) {
    z0[i] = 0;
    if (i < rows) t[i] = 0.5f;
    return;
  }
  curandStatePhilox4_32_10_t rng;
  const uint64_t base = (step << 32) | (uint64_t(i) << 2);
  curand_init(seed, base | 1, 0, &rng);
  z0[i] = float(curand(&rng) >> 8) * (1.0f / 16777216.0f);
  if (i < rows) {
    curand_init(seed, base | 2, 0, &rng);
    t[i] = float(curand(&rng) >> 8) * (1.0f / 16777216.0f);
  }
}

__global__ void validateSelection(const int64_t *indices, const double *probabilities,
                                  int draws, int N, int *status) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < draws && (indices[i] < 0 || indices[i] >= N ||
      !isfinite(probabilities[i]) || probabilities[i] <= 0 || probabilities[i] > 1))
    atomicExch(status, 1);
}

void validateProbes(const GpuSampledTrainContext &ctx, const GpuSampledTrainProbes &p) {
  using namespace gpu_sampling;
  require((p.indices != nullptr) == (p.probabilities != nullptr),
          "Provide both selection indices and probabilities");
  require((p.z0 != nullptr) == (p.t != nullptr), "Provide both CICFM z0 and t");
  require(ctx.config.loss_mode == LossMode::CICFM || !p.z0,
          "MSE does not accept CICFM probes");
  if (p.indices) { devicePointer(p.indices); devicePointer(p.probabilities); }
  if (p.z0) { devicePointer(p.z0); devicePointer(p.t); }
}
} // namespace

GpuSampledTrainContext createGpuSampledTrainContext(const Mlp &model,
    const Tensor &coordinates, const Tensor &targets, int K,
    const TrainStepConfig &config, const SamplingConfig &sampling,
    uint64_t selection_seed, float beta) {
  using namespace gpu_sampling;
  require(coordinates.ndim() == 3 && targets.ndim() == 3 &&
          coordinates.shape()[0] == targets.shape()[0] &&
          coordinates.shape()[1] == targets.shape()[1], "Invalid sampled dataset shapes");
  require(config.loss_mode == LossMode::MSE || config.loss_mode == LossMode::CICFM,
          "Unknown sampled loss mode");
  require(config.coord_dim == coordinates.shape()[2] &&
          config.value_dim == targets.shape()[2] && config.num_frequencies > 0 &&
          config.num_frequencies < 128, "Invalid sampled feature configuration");
  require(std::isfinite(config.learning_rate) && config.learning_rate > 0 &&
          std::isfinite(beta) && beta >= 0 && beta < 1, "Invalid learning rate or beta");
  require(K > 0 && K <= coordinates.shape()[1], "Sample count must be in [1,N]");
  const int rows = count(coordinates.shape()[0], K);
  const int E = count(config.coord_dim, 1 + 2 * config.num_frequencies);
  count(rows, E);
  const int values = count(rows, config.value_dim);
  const bool flow = config.loss_mode == LossMode::CICFM;
  require(!flow || values < (1 << 30), "CICFM random index exceeds reserved sequence bits");
  require(model.config.input_dim == int64_t(E) + (flow ? config.value_dim + 1 : 0) &&
          model.config.output_dim == config.value_dim, "Sampled model dimensions mismatch");
  GpuSampledTrainContext ctx{};
  ctx.config = config;
  ctx.beta = beta;
  try {
    ctx.sampler = createGpuCoordinateSampler(coordinates, targets, K, sampling, selection_seed);
    ctx.training = createGpuTrainContext(model, model.config, rows, E, ctx.sampler.C);
    ctx.priority = createGpuCoordinatePriority(ctx.sampler);
  } catch (...) {
    freeGpuSampledTrainContext(ctx);
    throw;
  }
  return ctx;
}

void freeGpuSampledTrainContext(GpuSampledTrainContext &ctx) {
  freeGpuCoordinatePriority(ctx.priority);
  freeGpuTrainContext(ctx.training);
  freeGpuCoordinateSampler(ctx.sampler);
  ctx = GpuSampledTrainContext{};
  ctx.failed = true;
}

GpuSampledTrainResult gpuSampledTrainStep(GpuSampledTrainContext &ctx,
                                         const GpuSampledTrainProbes &probes) {
  using namespace gpu_sampling;
  require(!ctx.failed, "Sampled context failed or was freed; recreate it");
  require(ctx.step <= UINT32_MAX, "Sampled step exceeds Philox sequence limit");
  validateProbes(ctx, probes);
  auto &s = ctx.sampler;
  auto &train = ctx.training;
  const int draws = count(s.B, s.K), values = count(draws, s.C);
  try {
    if (probes.indices) {
      gpuCoordinateSamplingProbabilities(s); // Validate all priorities even with supplied draws.
      validateSelection<<<compute_grid_size(draws), THREADS_PER_BLOCK>>>(
          probes.indices, probes.probabilities, draws, s.N, s.status);
      CUDA_CHECK_LAST_ERROR();
      checkStatus(s.status);
      CUDA_CHECK(cudaMemcpyAsync(s.indices, probes.indices, draws * sizeof(int64_t), cudaMemcpyDeviceToDevice));
      CUDA_CHECK(cudaMemcpyAsync(s.draw_probabilities, probes.probabilities,
                                draws * sizeof(double), cudaMemcpyDeviceToDevice));
    } else {
      gpuSampleCoordinateIndices(s, ctx.step);
    }
    gpuGatherCoordinateBatch(s.coordinates, s.targets, s.indices, s.B, s.N, s.K,
        s.D, s.C, static_cast<int>(ctx.config.num_frequencies), train.d_features,
        train.d_targets, s.status);
    const float *z0 = nullptr, *t = nullptr;
    if (ctx.config.loss_mode == LossMode::CICFM) {
      if (probes.z0) {
        z0 = probes.z0;
        t = probes.t;
      } else {
        cicfmProbes<<<compute_grid_size(values), THREADS_PER_BLOCK>>>(train.d_z0,
            train.d_t, values, draws, ctx.config.seed, ctx.step, ctx.config.deterministic_cicfm);
        CUDA_CHECK_LAST_ERROR();
        z0 = train.d_z0;
        t = train.d_t;
      }
    }
    const auto training = gpuTrainStepDevice(train, ctx.config.loss_mode,
        train.d_features, train.d_targets, z0, t, ctx.config.learning_rate);
    gpuCoordinateResiduals(ctx.priority, training.prediction, training.loss_target);
    gpuUpdateCoordinatePriorities(s, ctx.priority, ctx.beta);
    ++ctx.step;
    return {training, s.indices, s.draw_probabilities, ctx.priority.residuals};
  } catch (...) {
    ctx.failed = true;
    throw;
  }
}

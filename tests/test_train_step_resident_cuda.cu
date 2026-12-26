#undef NDEBUG
#include <cassert>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

#include "model/mlp.h"

#include "kernel/cicfm.cuh"
#include "kernel/cuda_utils.cuh"
#include "kernel/train_step.cuh"
#include "training/train_step.h"

namespace {

// 128 rows * 3 channels = 384 loss elements = 2 blocks of mse_loss_kernel
// when we have 3+ blocks, the atomic order might change the last bits run to
// run
constexpr int kRows = 128;
constexpr int kFeatureDim = 34;
constexpr int kChannels = 3;
constexpr int kSteps = 10;

struct Data {
  Tensor features{{1, kRows, kFeatureDim}};
  Tensor targets{{1, kRows, kChannels}};
};

Data makeData() {
  Data data;
  std::mt19937 rng(5);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  for (int64_t i = 0; i < data.features.numel(); ++i)
    data.features.data()[static_cast<size_t>(i)] = dist(rng);
  for (int64_t i = 0; i < data.targets.numel(); ++i)
    data.targets.data()[static_cast<size_t>(i)] = 0.5f * (dist(rng) + 1.0f);
  return data;
}

std::vector<float> downloadWeights(const GpuMlp &mlp) {
  size_t total_params = 0;
  for (int i = 0; i < 4; i++) {
    const GpuLinearLayer &layer = mlp.layers[i];
    total_params +=
        (static_cast<size_t>(layer.in_dim) * layer.out_dim) + layer.out_dim;
  }

  std::vector<float> all(total_params);
  size_t offset = 0;

  for (int i = 0; i < 4; i++) {
    const GpuLinearLayer &layer = mlp.layers[i];
    const size_t w_count = static_cast<size_t>(layer.in_dim) * layer.out_dim;
    const size_t b_count = static_cast<size_t>(layer.out_dim);

    cuda_d2h(all.data() + offset, layer.weight, w_count);
    offset += w_count;

    cuda_d2h(all.data() + offset, layer.bias, b_count);
    offset += b_count;
  }
  return all;
}

// catches features/targets uploaded into the wrong buffer or layout
void testStepZeroMatchesCpu(const MlpConfig &config, const Data &data) {
  Mlp cpu_model = createMlp(config, 42);
  const TrainStepConfig cpu_config{LossMode::MSE, 2,    kChannels, 8,
                                   1e-3f,         true, 42};
  const float cpu_loss =
      trainStep(cpu_model, data.features, data.targets, cpu_config).loss;

  GpuTrainContext resident = createGpuTrainContext(
      createMlp(config, 42), config, kRows, kFeatureDim, kChannels);
  GpuAdamW adamw = createGpuAdamW(resident.mlp);
  gpuUploadTrainData(resident, data.features, data.targets);
  gpuTrainStepResident(resident, adamw, AdamWConfig{});
  const float resident_loss = gpuReadLoss(resident);

  assert(std::fabs(cpu_loss - resident_loss) <= 1e-5f * std::fabs(cpu_loss));

  freeGpuAdamW(adamw);
  freeGpuTrainContext(resident);
  std::cout << "  step-0 loss matches trainStep: ok\n";
}

void testUploadOnceEqualsUploadEveryStep(const MlpConfig &config,
                                         const Data &data) {
  AdamWConfig cfg;
  cfg.lr = 1e-2f;

  GpuTrainContext once = createGpuTrainContext(createMlp(config, 7), config,
                                               kRows, kFeatureDim, kChannels);
  GpuAdamW adamw_once = createGpuAdamW(once.mlp);
  gpuUploadTrainData(once, data.features, data.targets);
  for (int step = 0; step < kSteps; step++)
    gpuTrainStepResident(once, adamw_once, cfg);

  GpuTrainContext every = createGpuTrainContext(createMlp(config, 7), config,
                                                kRows, kFeatureDim, kChannels);
  GpuAdamW adamw_every = createGpuAdamW(every.mlp);
  for (int step = 0; step < kSteps; step++) {
    gpuUploadTrainData(every, data.features, data.targets);
    gpuTrainStepResident(every, adamw_every, cfg);
  }

  const std::vector<float> w_once = downloadWeights(once.mlp);
  const std::vector<float> w_every = downloadWeights(every.mlp);
  assert(w_once.size() == w_every.size());
  assert(std::memcmp(w_once.data(), w_every.data(),
                     w_once.size() * sizeof(float)) == 0);

  freeGpuAdamW(adamw_once);
  freeGpuAdamW(adamw_every);
  freeGpuTrainContext(once);
  freeGpuTrainContext(every);
  std::cout << "  upload-once == upload-every-step after " << kSteps
            << " steps: ok\n";
}

// repeated steps on fixed data must actually fit it
void testLossDecreases(const MlpConfig &config, const Data &data) {
  GpuTrainContext ctx = createGpuTrainContext(createMlp(config, 3), config,
                                              kRows, kFeatureDim, kChannels);
  GpuAdamW adamw = createGpuAdamW(ctx.mlp);
  gpuUploadTrainData(ctx, data.features, data.targets);

  gpuTrainStepResident(ctx, adamw, AdamWConfig{});
  const float first = gpuReadLoss(ctx);
  for (int step = 1; step < 200; step++)
    gpuTrainStepResident(ctx, adamw, AdamWConfig{});
  const float last = gpuReadLoss(ctx);

  std::cout << "  loss " << first << " -> " << last << " over 200 steps\n";
  assert(last < 0.1f * first);

  freeGpuAdamW(adamw);
  freeGpuTrainContext(ctx);
}

struct Noise {
  std::vector<float> z0;
  std::vector<float> t;
};

Noise generateNoise(uint64_t seed, uint64_t step, int rows) {
  Noise noise{std::vector<float>(static_cast<size_t>(rows) * kChannels),
              std::vector<float>(static_cast<size_t>(rows))};
  float *d_z0 = cuda_alloc(noise.z0.size());
  float *d_t = cuda_alloc(noise.t.size());
  gpuCicfmNoise(d_z0, d_t, seed, step, rows, kChannels);
  cuda_d2h(noise.z0.data(), d_z0, noise.z0.size());
  cuda_d2h(noise.t.data(), d_t, noise.t.size());
  cudaFree(d_z0);
  cudaFree(d_t);
  return noise;
}

void checkUniform(const std::vector<float> &values) {
  double sum = 0.0;
  for (float v : values) {
    assert(v >= 0.0f && v < 1.0f);
    sum += v;
  }
  assert(std::fabs(sum / values.size() - 0.5) < 0.02);
}

int countEqual(const std::vector<float> &a, const std::vector<float> &b) {
  int equal = 0;
  for (size_t i = 0; i < a.size(); i++)
    equal += (a[i] == b[i]);
  return equal;
}

void testCicfmNoise() {
  constexpr int kNoiseRows = 4096;
  const Noise noise = generateNoise(0, 0, kNoiseRows);

  const float scale = 1.0f / 16777216.0f;
  assert(noise.z0[0] == 0x6627e8 * scale);
  assert(noise.z0[1] == 0xe169c5 * scale);
  assert(noise.z0[2] == 0xbc57ac * scale);
  assert(noise.t[0] == 0x9b00db * scale);

  checkUniform(noise.z0);
  checkUniform(noise.t);

  // check that t isnt a copy of one of the row's z0 channels
  for (int row = 0; row < kNoiseRows; row++)
    for (int c = 0; c < kChannels; c++)
      assert(noise.t[row] != noise.z0[row * kChannels + c]);

  const Noise again = generateNoise(0, 0, kNoiseRows);
  assert(noise.z0 == again.z0 && noise.t == again.t);
  assert(countEqual(noise.z0, generateNoise(0, 1, kNoiseRows).z0) == 0);
  assert(countEqual(noise.z0, generateNoise(1, 0, kNoiseRows).z0) == 0);

  // one philox call per row only has room for 3 channels + t
  bool threw = false;
  try {
    gpuCicfmNoise(nullptr, nullptr, 0, 0, 1, 4);
  } catch (const std::invalid_argument &) {
    threw = true;
  }
  assert(threw);
  std::cout << "  cicfm noise: ok\n";
}

// every step draws new noise, want to compare avgs bc single loss is noisy
void testCicfmLossDecreases(const Data &data) {
  constexpr int kTrainSteps = 200;
  constexpr int kWindow = 20;
  constexpr uint64_t kSeed = 5;
  const MlpConfig config =
      makeBaselineMlpConfig(kFeatureDim + kChannels + 1, kChannels);
  GpuTrainContext ctx = createGpuTrainContext(createMlp(config, 3), config,
                                              kRows, kFeatureDim, kChannels);
  GpuAdamW adamw = createGpuAdamW(ctx.mlp);
  gpuUploadTrainData(ctx, data.features, data.targets, LossMode::CICFM);

  float first = 0.0f;
  float last = 0.0f;
  for (int step = 0; step < kTrainSteps; step++) {
    gpuTrainStepResident(ctx, adamw, AdamWConfig{}, kSeed);
    const float loss = gpuReadLoss(ctx);
    if (step < kWindow)
      first += loss / kWindow;
    if (step >= kTrainSteps - kWindow)
      last += loss / kWindow;
  }
  std::cout << "  cicfm mean loss " << first << " -> " << last << " over "
            << kTrainSteps << " steps\n";
  assert(last < first);

  // the train step must pass its seed and step number on to the noise
  std::vector<float> t(kRows);
  cuda_d2h(t.data(), ctx.d_t, t.size());
  assert(t == generateNoise(kSeed, kTrainSteps - 1, kRows).t);

  freeGpuAdamW(adamw);
  freeGpuTrainContext(ctx);
}

void testUploadRejectsMismatches(const MlpConfig &config, const Data &data) {
  const MlpConfig cicfm_config =
      makeBaselineMlpConfig(kFeatureDim + 4, kChannels);
  GpuTrainContext cicfm_ctx = createGpuTrainContext(
      createMlp(cicfm_config, 1), cicfm_config, kRows, kFeatureDim, kChannels);
  bool threw = false;
  try {
    gpuUploadTrainData(cicfm_ctx, data.features, data.targets);
  } catch (const std::invalid_argument &) {
    threw = true;
  }
  assert(threw);
  freeGpuTrainContext(cicfm_ctx);

  GpuTrainContext ctx = createGpuTrainContext(createMlp(config, 1), config,
                                              kRows, kFeatureDim, kChannels);
  threw = false;
  try {
    gpuUploadTrainData(ctx, data.features, data.targets, LossMode::CICFM);
  } catch (const std::invalid_argument &) {
    threw = true;
  }
  assert(threw);

  Tensor short_targets({1, kRows - 1, kChannels});
  threw = false;
  try {
    gpuUploadTrainData(ctx, data.features, short_targets);
  } catch (const std::invalid_argument &) {
    threw = true;
  }
  assert(threw);
  freeGpuTrainContext(ctx);
  std::cout << "  upload rejects mode/width and shape mismatches: ok\n";
}

} // namespace

int main() {
  const MlpConfig config = makeBaselineMlpConfig(kFeatureDim, kChannels);
  const Data data = makeData();

  testStepZeroMatchesCpu(config, data);
  testUploadOnceEqualsUploadEveryStep(config, data);
  testLossDecreases(config, data);
  testCicfmNoise();
  testCicfmLossDecreases(data);
  testUploadRejectsMismatches(config, data);

  std::cout << "test_train_step_resident_cuda PASS\n";
  return 0;
}

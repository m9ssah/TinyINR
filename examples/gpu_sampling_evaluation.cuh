#pragma once
#include "adaptive_sampling_common.h"
#include "kernel/mlp_forward.cuh"
#include "kernel/linear.cuh"
#include "kernel/mse.cuh"
#include "kernel/sampling_utils.cuh"

// Separate cache and fixed probe buffers; borrows the current training model.
class GpuSamplingEvaluation {
  GpuForwardCache cache_{};
  std::vector<float *> inputs_, targets_;
  float *loss_ = nullptr;
  int values_ = 0;
public:
  GpuSamplingEvaluation(const MlpConfig &model, const adaptive_demo::Probes &probes) {
    using namespace gpu_sampling;
    require(!probes.empty(), "Evaluation needs at least one probe");
    const auto &shape = probes.front().first.shape();
    require(shape.size() == 3, "Evaluation probes require [B,N,E]");
    const int rows = count(shape[0], shape[1]);
    require(rows <= 65535 * TILE_SIZE, "Evaluation exceeds tiled grid-y limit");
    count(rows, model.input_dim); count(rows, model.hidden_width);
    values_ = count(rows, model.output_dim);
    for (const auto &p : probes)
      require(p.first.shape() == shape && shape[2] == model.input_dim &&
              p.second.shape() == std::vector<int64_t>({shape[0],shape[1],model.output_dim}),
              "Evaluation probe shape mismatch");
    inputs_.reserve(probes.size()); targets_.reserve(probes.size());
    cache_ = allocForwardCache(model, rows);
    loss_ = cuda_alloc(1);
    for (const auto &p : probes) {
      inputs_.push_back(cuda_alloc(p.first.numel()));
      targets_.push_back(cuda_alloc(p.second.numel()));
      cuda_h2d(inputs_.back(), p.first.data(), p.first.numel());
      cuda_h2d(targets_.back(), p.second.data(), p.second.numel());
    }
  }
  GpuSamplingEvaluation(const GpuSamplingEvaluation &) = delete;
  GpuSamplingEvaluation &operator=(const GpuSamplingEvaluation &) = delete;
  ~GpuSamplingEvaluation() {
    for (auto p : inputs_) cudaFree(p);
    for (auto p : targets_) cudaFree(p);
    cudaFree(loss_); freeForwardCache(cache_);
  }
  double evaluate(const GpuMlp &model) {
    double sum = 0;
    for (size_t p=0; p<inputs_.size(); ++p) {
      // A borrowed cache view avoids copying preassembled inputs every evaluation.
      auto view = cache_;
      view.input = inputs_[p];
      gpuMlpForward(model, view);
      CUDA_CHECK(cudaMemset(loss_, 0, sizeof(float)));
      mse_loss_kernel<<<compute_grid_size(values_), THREADS_PER_BLOCK>>>(
          view.output, targets_[p], loss_, values_);
      CUDA_CHECK_LAST_ERROR();
      float value;
      cuda_d2h(&value, loss_, 1);
      if (!std::isfinite(value) || value < 0)
        throw std::runtime_error("Nonfinite evaluation loss");
      sum += double(value) / values_;
    }
    return sum / inputs_.size();
  }
};

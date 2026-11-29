#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "adaptive_sampling_common.h"
#include "ops/fourier_embedding.h"
#include "training/sampled_train_step.h"
#include "training/cicfm.h"

namespace {
using Clock = std::chrono::steady_clock;

using namespace adaptive_demo;

double evaluate(const Mlp &model, const Probes &probes) {
  double sum = 0;
  for (const auto &probe : probes) {
    const auto prediction = mlpForward(model, probe.first);
    const float loss = mseLoss(prediction.output, probe.second);
    if (!std::isfinite(loss)) throw std::runtime_error("non-finite evaluation loss");
    sum += loss;
  }
  return sum / probes.size();
}

void run(Options o) {
  const auto batch = loadBatch(o);
  const auto probes = makeProbes(batch, o);
  const LossMode mode = o.mode == "mse" ? LossMode::MSE : LossMode::CICFM;
  const int64_t feature_dim = mseInputDim(2, o.frequencies);
  MlpConfig model_config{feature_dim + (mode == LossMode::CICFM ? 4 : 0),
                         o.hidden, 3, 3, ActivationKind::SiLU};
  Mlp model = createMlp(model_config, o.model_seed);
  Tensor priorities({1, o.points, 1});
  std::fill(priorities.data(), priorities.data() + priorities.numel(), 1.0f);
  SamplingConfig sampling;
  sampling.eta = o.sampling == "uniform" ? 1.0f : o.eta;
  std::mt19937 rng(o.sampling_seed);
  TrainStepConfig config{mode, 2, 3, o.frequencies, o.learning_rate, false, o.noise_seed};
  std::vector<bool> covered(static_cast<size_t>(o.points), false);
  int coverage = 0;
  std::ofstream csv;
  csv.exceptions(std::ios::failbit | std::ios::badbit);
  csv.open(o.csv);
  csv << std::setprecision(17);
  csv << "step,mode,sampling,points,samples,steps,hidden,frequencies,learning_rate,"
      "eta,epsilon,beta,model_seed,sampling_seed,noise_seed,step_noise_seed,eval_seed,"
      "eval_every,eval_probes,build_type,sampled_loss,eval_metric,eval_loss,unique_points,"
      "coverage_count,coverage_fraction,duplicate_rate,probability_min,probability_max,"
      "priority_min,priority_max,all_finite,sampling_ms,gather_ms,embedding_ms,train_ms,"
      "residual_ms,update_ms,step_ms,eval_ms\n";
  const char *build_type = TINYINR_BUILD_TYPE;
  const char *metric = mode == LossMode::MSE ? "rgb_mse" : "velocity_mse";
  double last_eval = 0;
  for (int64_t step = 0; step <= o.steps; ++step) {
    const auto probabilities = coordinateSamplingProbabilities(priorities, sampling);
    const auto probability_range = std::minmax_element(probabilities.begin(), probabilities.end());
    SampledTrainTimings timings;
    float sampled_loss = 0;
    int unique = 0;
    if (step > 0) {
      config.seed = static_cast<uint32_t>(o.noise_seed + 2ULL * (step - 1));
      const auto result = sampledTrainStep(model, batch, o.samples, config, priorities,
                                           sampling, rng, o.beta, &timings);
      sampled_loss = result.training.loss;
      if (!std::isfinite(sampled_loss) || !tensorStats(result.residuals).all_finite ||
          !tensorStats(priorities).all_finite) {
        throw std::runtime_error("non-finite training diagnostics");
      }
      std::vector<bool> seen(static_cast<size_t>(o.points), false);
      for (int64_t index : result.selection.indices) {
        const size_t i = static_cast<size_t>(index);
        if (!seen[i]) { seen[i] = true; ++unique; }
        if (!covered[i]) { covered[i] = true; ++coverage; }
      }
    }
    const bool evaluated = step == 0 || step % o.eval_every == 0 || step == o.steps;
    double eval_ms = 0;
    if (evaluated) {
      const auto start = Clock::now();
      last_eval = evaluate(model, probes);
      eval_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    }
    const auto priority_range = std::minmax_element(priorities.data(),
                                                   priorities.data() + priorities.numel());
    csv << step << ',' << o.mode << ',' << o.sampling << ',' << o.points << ','
        << o.samples << ',' << o.steps << ',' << o.hidden << ',' << o.frequencies << ','
        << o.learning_rate << ',' << sampling.eta << ',' << sampling.epsilon << ','
        << o.beta << ',' << o.model_seed << ',' << o.sampling_seed << ',' << o.noise_seed << ',';
    if (step > 0) csv << config.seed;
    csv << ',' << o.eval_seed << ',' << o.eval_every << ',' << probes.size() << ',' << build_type << ',';
    if (step > 0) csv << sampled_loss;
    csv << ',' << metric << ',';
    if (evaluated) csv << last_eval;
    csv << ',' << unique << ',' << coverage << ',' << static_cast<double>(coverage) / o.points
        << ',' << (step == 0 ? 0.0 : 1.0 - static_cast<double>(unique) / o.samples)
        << ',' << *probability_range.first << ',' << *probability_range.second
        << ',' << *priority_range.first << ',' << *priority_range.second << ",1,"
        << timings.sampling_ms << ',' << timings.gather_ms << ',' << timings.embedding_ms
        << ',' << timings.train_ms << ',' << timings.residual_ms << ',' << timings.update_ms
        << ',' << timings.step_ms << ',' << eval_ms << '\n';
  }
  csv.close();
  std::cout << o.mode << '/' << o.sampling << ": final " << metric << '=' << last_eval
            << ", coverage=" << coverage << '/' << o.points << "; CSV: " << o.csv << '\n';
}
} // namespace

int main(int argc, char **argv) {
  try {
    if (argc == 2 && std::string(argv[1]) == "--help") { usage(); return 0; }
    run(parse(argc, argv));
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "train_adaptive_sampling: " << error.what() << '\n';
    return 1;
  }
}

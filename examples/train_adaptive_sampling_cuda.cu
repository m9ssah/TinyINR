#include <algorithm>
#include <chrono>
#include <fstream>
#include <iomanip>
#include "adaptive_sampling_common.h"
#include "gpu_sampling_evaluation.cuh"
#include "kernel/sampled_train_step.cuh"

namespace {
using namespace adaptive_demo;
using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now()-start).count();
}
struct Diagnostics {
  int unique, coverage, finite;
  double probability_min, probability_max;
  float priority_min, priority_max;
};

// shortcut: serial diagnostics for the small demo; parallelize if profiling shows
// logging dominates. Kept outside the timed training step, with only scalar readback.
__global__ void diagnostics(const int64_t *indices, const double *probabilities,
    const float *priorities, int N, int K, int step, int *seen, Diagnostics *out) {
  if (blockIdx.x || threadIdx.x) return;
  Diagnostics d{};
  d.finite = 1;
  d.probability_min = 1; d.priority_min = INFINITY;
  if (step)
    for (int k=0; k<K; ++k) {
      const int i = static_cast<int>(indices[k]);
      if (seen[i] != step) { ++d.unique; seen[i] = step; }
    }
  for (int i=0; i<N; ++i) {
    d.coverage += seen[i] != 0;
    const double p = probabilities[i]; const float s = priorities[i];
    d.finite &= isfinite(p) && p > 0 && p <= 1 && isfinite(s) && s >= 0;
    d.probability_min = fmin(d.probability_min,p);
    d.probability_max = fmax(d.probability_max,p);
    d.priority_min = fminf(d.priority_min,s);
    d.priority_max = fmaxf(d.priority_max,s);
  }
  *out = d;
}

void run(Options o) {
  const auto setup_start = Clock::now();
  const auto batch = loadBatch(o);
  const auto probes = makeProbes(batch,o);
  const bool flow = o.mode == "cicfm";
  const int E = 2 + 4*o.frequencies;
  MlpConfig mc{E+(flow ? 4 : 0),o.hidden,3,3,ActivationKind::SiLU};
  const auto model = createMlp(mc,o.model_seed);
  TrainStepConfig tc{flow ? LossMode::CICFM : LossMode::MSE,2,3,o.frequencies,
                     o.learning_rate,false,o.noise_seed};
  SamplingConfig sc; sc.eta = o.sampling == "uniform" ? 1 : o.eta;
  auto ctx = createGpuSampledTrainContext(model,batch.coordinates(),batch.values(),
                                         o.samples,tc,sc,o.sampling_seed,o.beta);
  int *seen = nullptr;
  Diagnostics *device_stats = nullptr;
  try {
    GpuSamplingEvaluation evaluation(mc,probes);
    seen = gpu_sampling::allocate<int>(o.points);
    device_stats = gpu_sampling::allocate<Diagnostics>(1);
    CUDA_CHECK(cudaMemset(seen,0,size_t(o.points)*sizeof(int)));
    gpuCoordinateSamplingProbabilities(ctx.sampler);
    CUDA_CHECK(cudaDeviceSynchronize());
    const double setup_ms = elapsed(setup_start);
    std::ofstream csv;
    csv.exceptions(std::ios::failbit|std::ios::badbit);
    csv.open(o.csv);
    csv << std::setprecision(17)
        << "step,mode,sampling,points,samples,steps,hidden,frequencies,learning_rate,eta,epsilon,beta,"
        << "model_seed,sampling_seed,noise_seed,eval_seed,eval_every,eval_probes,build_type,"
        << "sampled_loss,eval_metric,eval_loss,psnr,unique_points,coverage_count,coverage_fraction,"
        << "duplicate_rate,probability_min,probability_max,priority_min,priority_max,all_finite,"
        << "setup_ms,step_gpu_ms,step_ms,training_elapsed_ms,eval_ms,diagnostics_ms,wall_ms\n";
    const auto wall_start = Clock::now();
    double training_ms = 0, last_eval = 0;
    GpuTimer timer;
    for (int64_t step=0; step<=o.steps; ++step) {
      double step_ms = 0, gpu_ms = 0, eval_ms = 0;
      float sampled_loss = 0;
      if (step) {
        const auto start = Clock::now();
        timer.start(); gpuSampledTrainStep(ctx); timer.stop();
        step_ms = elapsed(start); gpu_ms = timer.elapsed_ms(); training_ms += step_ms;
      }
      const auto diagnostic_start = Clock::now();
      if (step) sampled_loss = gpuReadLoss(ctx.training);
      diagnostics<<<1,1>>>(ctx.sampler.indices,ctx.sampler.probabilities,
          ctx.sampler.priorities,o.points,o.samples,static_cast<int>(step),seen,device_stats);
      CUDA_CHECK_LAST_ERROR();
      Diagnostics d;
      CUDA_CHECK(cudaMemcpy(&d,device_stats,sizeof(d),cudaMemcpyDeviceToHost));
      if (!d.finite || !std::isfinite(sampled_loss))
        throw std::runtime_error("Nonfinite training diagnostics");
      const double diagnostics_ms = elapsed(diagnostic_start);
      const bool evaluated = !step || step%o.eval_every == 0 || step == o.steps;
      if (evaluated) {
        const auto start = Clock::now();
        last_eval = evaluation.evaluate(ctx.training.mlp); eval_ms = elapsed(start);
      }
      csv << step << ',' << o.mode << ',' << o.sampling << ',' << o.points << ','
          << o.samples << ',' << o.steps << ',' << o.hidden << ',' << o.frequencies << ','
          << o.learning_rate << ',' << sc.eta << ',' << sc.epsilon << ',' << o.beta << ','
          << o.model_seed << ',' << o.sampling_seed << ',' << o.noise_seed << ','
          << o.eval_seed << ',' << o.eval_every << ',' << probes.size() << ',' << TINYINR_BUILD_TYPE << ',';
      if (step) csv << sampled_loss;
      csv << ',' << (flow ? "velocity_mse" : "rgb_mse") << ',';
      if (evaluated) csv << last_eval;
      csv << ',';
      if (evaluated && !flow) csv << -10*std::log10(std::max(last_eval,1e-12));
      csv << ',' << d.unique << ',' << d.coverage << ',' << double(d.coverage)/o.points
          << ',' << (step ? 1-double(d.unique)/o.samples : 0)
          << ',' << d.probability_min << ',' << d.probability_max << ',' << d.priority_min
          << ',' << d.priority_max << ",1," << setup_ms << ',' << gpu_ms << ',' << step_ms
          << ',' << training_ms << ',' << eval_ms << ',' << diagnostics_ms << ',' << elapsed(wall_start) << '\n';
    }
    csv.close();
    std::cout << o.mode << '/' << o.sampling << ": final full-grid error=" << last_eval
              << "; CSV: " << o.csv << '\n';
  } catch (...) {
    cudaFree(seen); cudaFree(device_stats); freeGpuSampledTrainContext(ctx); throw;
  }
  cudaFree(seen); cudaFree(device_stats); freeGpuSampledTrainContext(ctx);
}
} // namespace
int main(int argc,char **argv) {
  try {
    if (argc==2 && std::string(argv[1])=="--help") { usage(); return 0; }
    run(parse(argc,argv));
  } catch (const std::exception &e) { std::cerr << e.what() << '\n'; return 1; }
}

// Usage: bench_adaptive_sampling [N K B hidden trials output.csv mse|cicfm]
#include <iomanip>
#include "bench_utils.cuh"
#include "../examples/adaptive_sampling_common.h"
#include "kernel/coordinate_gather.cuh"
#include "kernel/sampling_utils.cuh"
#include "kernel/sampled_train_step.cuh"
#include "training/sampled_train_step.h"

namespace {
using Clock=std::chrono::steady_clock;
double ms(Clock::time_point start) {
  return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
}
float percentile90(std::vector<float> values) {
  std::sort(values.begin(),values.end());
  return values[static_cast<size_t>(std::ceil(values.size()*0.9))-1];
}
int positive(const char *value) {
  int n=static_cast<int>(adaptive_demo::integer(value,1000000));
  if (!n) throw std::invalid_argument("benchmark dimensions/trials must be positive");
  return n;
}
void run(int argc,char **argv) {
  if (argc>8) throw std::invalid_argument("usage: bench_adaptive_sampling [N K B hidden trials output.csv mse|cicfm]");
  const int N=argc>1 ? positive(argv[1]) : 256;
  const int K=argc>2 ? positive(argv[2]) : 64;
  const int B=argc>3 ? positive(argv[3]) : 1;
  const int hidden=argc>4 ? positive(argv[4]) : 16;
  const int trials=argc>5 ? positive(argv[5]) : 20;
  const std::string path=argc>6 ? argv[6] : "adaptive_sampling_benchmark.csv";
  const std::string mode=argc>7 ? argv[7] : "mse";
  if (K>N || (mode!="mse" && mode!="cicfm")) throw std::invalid_argument("invalid K or mode");
  const bool flow=mode=="cicfm";
  const int F=8,E=34;
  gpu_sampling::count(B,N); gpu_sampling::count(int64_t(B)*N,3);
  gpu_sampling::count(int64_t(B)*N,E);
  const auto image=adaptive_demo::syntheticImage(N);
  Tensor coordinates({B,N,2}), targets({B,N,3});
  for (int b=0;b<B;++b) {
    std::copy(image.coordinates().data(),image.coordinates().data()+N*2,coordinates.data()+int64_t(b)*N*2);
    std::copy(image.values().data(),image.values().data()+N*3,targets.data()+int64_t(b)*N*3);
  }
  CoordinateBatch batch(coordinates,targets);
  MlpConfig mc{E+(flow ? 4 : 0),hidden,3,3,ActivationKind::SiLU};
  TrainStepConfig tc{flow ? LossMode::CICFM : LossMode::MSE,2,3,F,0.001f,false,123};
  int device,driver,runtime;
  CUDA_CHECK(cudaGetDevice(&device));
  cudaDeviceProp prop{}; CUDA_CHECK(cudaGetDeviceProperties(&prop,device));
  CUDA_CHECK(cudaDriverGetVersion(&driver)); CUDA_CHECK(cudaRuntimeGetVersion(&runtime));
  CUDA_CHECK(cudaFree(nullptr));
  std::ofstream csv;
  csv.exceptions(std::ios::failbit|std::ios::badbit); csv.open(path);
  csv << std::setprecision(17)
      << "gpu,driver,runtime,build_type,mode,sampling,B,N,K,hidden,trials,metric,median_ms,p90_ms,context_device_bytes,setup_ms\n";
  for (bool uniform : {true,false}) {
    auto model=createMlp(mc,17);
    SamplingConfig sc; sc.eta=uniform ? 1 : 0.1f;
    size_t free_before,total,free_after;
    CUDA_CHECK(cudaMemGetInfo(&free_before,&total));
    const auto setup=Clock::now();
    auto ctx=createGpuSampledTrainContext(model,coordinates,targets,K,tc,sc,42);
    CUDA_CHECK(cudaDeviceSynchronize());
    const double setup_ms=ms(setup);
    CUDA_CHECK(cudaMemGetInfo(&free_after,&total));
    const size_t bytes=free_before>free_after ? free_before-free_after : 0;
    try {
      Tensor priorities({B,N,1}); std::fill(priorities.data(),priorities.data()+priorities.numel(),1);
      std::mt19937 rng(42);
      GpuTimer timer;
      std::vector<float> gpu_wall,gpu_events,cpu_wall,sampling,gather,training,residual,update;
      auto timed=[&](auto fn) { timer.start(); fn(); timer.stop(); return timer.elapsed_ms(); };
      for (int i=0;i<5;++i) gpuSampledTrainStep(ctx);
      for (int i=0;i<5;++i) {
        tc.seed=123+2*i; sampledTrainStep(model,batch,K,tc,priorities,sc,rng);
      }
      for (int i=0;i<trials;++i) {
        const auto start=Clock::now();
        gpu_events.push_back(timed([&] { gpuSampledTrainStep(ctx); }));
        gpu_wall.push_back(static_cast<float>(ms(start)));
        tc.seed=123+2*(i+5);
        const auto cpu_start=Clock::now();
        sampledTrainStep(model,batch,K,tc,priorities,sc,rng);
        cpu_wall.push_back(static_cast<float>(ms(cpu_start)));
      }
      // Isolated stages mutate a separate continuation after total-loop timings.
      // Their medians are diagnostics, not an additive decomposition of the loop.
      for (int i=0;i<trials;++i) {
        auto &s=ctx.sampler; auto &t=ctx.training;
        sampling.push_back(timed([&] { gpuSampleCoordinateIndices(s,ctx.step++); }));
        gather.push_back(timed([&] { gpuGatherCoordinateBatch(s.coordinates,s.targets,s.indices,
            B,N,K,2,3,F,t.d_features,t.d_targets,s.status); }));
        GpuTrainStepResult result{};
        training.push_back(timed([&] { result=gpuTrainStepDevice(t,tc.loss_mode,t.d_features,t.d_targets,
            flow ? t.d_z0 : nullptr,flow ? t.d_t : nullptr,tc.learning_rate); }));
        residual.push_back(timed([&] { gpuCoordinateResiduals(ctx.priority,result.prediction,result.loss_target); }));
        update.push_back(timed([&] { gpuUpdateCoordinatePriorities(s,ctx.priority); }));
      }
      auto row=[&](const char *metric,const std::vector<float> &values) {
        for (float v:values) if (!std::isfinite(v) || v<0) throw std::runtime_error("Invalid benchmark duration");
        csv << std::quoted(std::string(prop.name)) << ',' << driver << ',' << runtime << ','
            << TINYINR_BUILD_TYPE << ',' << mode << ',' << (uniform ? "uniform" : "adaptive") << ','
            << B << ',' << N << ',' << K << ',' << hidden << ',' << trials << ',' << metric << ','
            << median(values) << ',' << percentile90(values) << ',' << bytes << ',' << setup_ms << '\n';
      };
      row("gpu_step_wall",gpu_wall); row("gpu_step_events",gpu_events); row("cpu_step_wall",cpu_wall);
      row("sampling_events",sampling); row("gather_embedding_events",gather);
      row("training_fixed_probes_events",training); row("residual_events",residual); row("update_events",update);
    } catch (...) { freeGpuSampledTrainContext(ctx); throw; }
    freeGpuSampledTrainContext(ctx);
  }
  csv.close(); std::cout << "Wrote " << path << '\n';
}
}
int main(int argc,char **argv) {
  try { run(argc,argv); }
  catch (const std::exception &e) { std::cerr << e.what() << '\n'; return 1; }
}

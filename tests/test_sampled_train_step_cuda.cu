#include <iostream>
#include <limits>

#include "gpu_sampling_test_utils.cuh"
#include "kernel/sampled_train_step.cuh"
#include "ops/coordinate_batch.h"
#include "ops/fourier_embedding.h"
#include "training/cicfm.h"

using namespace sampling_test;

namespace {
template <typename T> std::vector<T> download(const T *pointer, int count) {
  std::vector<T> result(count);
  CUDA_CHECK(cudaMemcpy(result.data(), pointer, count * sizeof(T), cudaMemcpyDeviceToHost));
  return result;
}

Tensor tensorFromDevice(const float *pointer, const std::vector<int64_t> &shape) {
  Tensor result(shape);
  cuda_d2h(result.data(), pointer, result.numel());
  return result;
}

void compare(const Tensor &actual, const Tensor &expected, double absolute=1e-5,
             double relative=1e-3) {
  check(actual.shape()==expected.shape(), "Tensor shape mismatch");
  for (int64_t i=0; i<actual.numel(); ++i)
    near(actual.data()[i], expected.data()[i], absolute, relative);
}

void modelMatches(const GpuTrainContext &gpu, const Mlp &cpu) {
  for (int i=0; i<4; ++i) {
    compare(tensorFromDevice(gpu.mlp.layers[i].weight, cpu.layers[i].weight.shape()), cpu.layers[i].weight);
    compare(tensorFromDevice(gpu.mlp.layers[i].bias, cpu.layers[i].bias.shape()), cpu.layers[i].bias);
  }
}

void parity(LossMode mode, bool deterministic, bool uniform, bool supplied, bool large=false) {
  const int B=2, N=large ? 263 : 7, K=large ? 129 : 5, C=3, F=2, E=10;
  const bool flow=mode==LossMode::CICFM;
  Tensor coords=sampleUniform({B,N,2}, -1, 1, 1);
  Tensor rgb=sampleUniform({B,N,C}, 0, 1, 2);
  MlpConfig mc{flow ? E+C+1 : E,8,C,3,ActivationKind::SiLU};
  Mlp cpu=createMlp(mc,42);
  TrainStepConfig tc{mode,2,C,F,0.01f,deterministic,123};
  SamplingConfig sc; sc.eta=uniform ? 1 : 0.1f;
  auto ctx=createGpuSampledTrainContext(cpu,coords,rgb,K,tc,sc,123);
  Tensor cpu_priorities({B,N,1});
  for (int i=0; i<B*N; ++i) cpu_priorities.data()[i]=1;
  std::vector<int64_t> indices(B*K);
  for (int i=0; i<B*K; ++i) indices[i]=i%3==0 ? N-1 : 1;
  Buffer<int64_t> supplied_indices(indices);
  Buffer<double> supplied_probabilities(std::vector<double>(B*K,1.0/N));
  Buffer<float> supplied_z(std::vector<float>(B*K*C,0.2f));
  Buffer<float> supplied_t(std::vector<float>(B*K,0.3f));
  GpuSampledTrainProbes probes;
  if (supplied) {
    probes.indices=supplied_indices.data;
    probes.probabilities=supplied_probabilities.data;
    if (flow) { probes.z0=supplied_z.data; probes.t=supplied_t.data; }
  }
  std::vector<float> previous_noise;
  const auto features_pointer=ctx.training.d_features;
  const auto residual_pointer=ctx.priority.residuals;
  for (int step=0; step<3; ++step) {
    const auto result=gpuSampledTrainStep(ctx,probes);
    check(ctx.step==uint64_t(step+1) && !ctx.failed,"Step state failed");
    check(ctx.training.d_features==features_pointer && ctx.priority.residuals==residual_pointer,
          "Persistent buffer changed");
    const auto selected=download(result.indices,B*K);
    const auto probabilities=download(result.probabilities,B*K);
    const auto sampled=gatherCoordinateBatch(CoordinateBatch(coords,rgb),selected,K);
    Tensor features=fourierEmbedding(sampled.coordinates().reshape({B*K,2}),F)
                        .reshape({B,K,E});
    Tensor input=features, target=sampled.values();
    if (flow) {
      Tensor z=tensorFromDevice(supplied ? supplied_z.data : ctx.training.d_z0,{B,K,C});
      Tensor t=tensorFromDevice(supplied ? supplied_t.data : ctx.training.d_t,{B,K,1});
      auto noise=std::vector<float>(z.data(),z.data()+z.numel());
      for (int i=0; i<B*K*C; ++i) {
        check(z.data()[i]>=0 && z.data()[i]<1,"Noise outside [0,1)");
        if (deterministic && !supplied) check(z.data()[i]==0,"Deterministic z0 changed");
      }
      for (int i=0; i<B*K; ++i) {
        check(t.data()[i]>=0 && t.data()[i]<1,"Time outside [0,1)");
        if (deterministic && !supplied) check(t.data()[i]==0.5f,"Deterministic time changed");
      }
      if (!deterministic && !supplied && step>0)
        check(noise!=previous_noise,"Noise sequence did not advance");
      previous_noise=noise;
      auto batch=makeCicfmBatch(features,sampled.values(),z,t);
      input=batch.input; target=batch.target_velocity;
    }
    auto forward=mlpForward(cpu,input);
    auto loss=mseLossAndGradient(forward.output,target);
    zeroGrad(cpu);
    mlpBackward(cpu,forward.cache,loss.output_gradient);
    sgdStep(cpu,tc.learning_rate);
    compare(tensorFromDevice(ctx.training.cache.input,input.shape()),input);
    Tensor gpu_output=tensorFromDevice(result.training.prediction,{B,K,C});
    Tensor gpu_target=tensorFromDevice(result.training.loss_target,{B,K,C});
    compare(gpu_output,forward.output);
    compare(gpu_target,target);
    near(gpuReadLoss(ctx.training),loss.loss,1e-6,1e-3);
    auto errors=tensorFromDevice(result.residuals,{B,K,1});
    Tensor cpu_errors({B,K,1});
    for (int i=0; i<B*K; ++i) {
      double sum=0, gpu_sum=0;
      for (int c=0; c<C; ++c) {
        const double diff=double(forward.output.data()[i*C+c])-target.data()[i*C+c];
        const double gd=double(gpu_output.data()[i*C+c])-gpu_target.data()[i*C+c];
        sum+=diff*diff; gpu_sum+=gd*gd;
      }
      cpu_errors.data()[i]=float(sum/C);
      near(errors.data()[i],float(gpu_sum/C),1e-6,1e-5);
    }
    compare(errors,cpu_errors);
    if (!uniform)
      updateCoordinatePriorities(cpu_priorities,SampleSelection{B,N,K,selected,probabilities},cpu_errors);
    else
      for (double p: probabilities) near(p,1.0/N,0,0);
    compare(tensorFromDevice(ctx.sampler.priorities,{B,N,1}),cpu_priorities);
    modelMatches(ctx.training,cpu);
  }
  freeGpuSampledTrainContext(ctx);
  if (supplied) check(supplied_indices.read()==indices,"Borrowed probes were modified");
}

void replayAndFailure() {
  Tensor coords=sampleUniform({2,7,2},-1,1,3), rgb=sampleUniform({2,7,3},0,1,4);
  MlpConfig mc{14,8,3,3,ActivationKind::SiLU};
  const Mlp model=createMlp(mc,1);
  TrainStepConfig tc{LossMode::CICFM,2,3,2,0.01f,false,123};
  auto a=createGpuSampledTrainContext(model,coords,rgb,5,tc,{},123);
  auto b=createGpuSampledTrainContext(model,coords,rgb,5,tc,{},123);
  auto ra=gpuSampledTrainStep(a), rb=gpuSampledTrainStep(b);
  check(download(ra.indices,10)==download(rb.indices,10),"Selection replay failed");
  check(download(a.training.d_z0,30)==download(b.training.d_z0,30),"Noise replay failed");
  check(download(a.training.d_t,10)==download(b.training.d_t,10),"Time replay failed");
  check(download(a.training.d_t,10)!=download(a.training.d_z0,10),"Noise/time streams overlap");
  freeGpuSampledTrainContext(a); freeGpuSampledTrainContext(b);
  a=createGpuSampledTrainContext(model,coords,rgb,5,tc);
  Buffer<int64_t> indices(std::vector<int64_t>(10,0));
  Buffer<double> probabilities(std::vector<double>(10,1.0/7));
  Buffer<float> z(std::vector<float>(30,0)), t(std::vector<float>(10,0.5f));
  GpuSampledTrainProbes probes{indices.data,probabilities.data,z.data,t.data};
  auto bad=probabilities.read(); bad.back()=0; probabilities.upload(bad);
  rejects([&] { gpuSampledTrainStep(a,probes); });
  check(a.failed && a.step==0,"Failed context was not stopped");
  modelMatches(a.training,model);
  check(download(a.sampler.priorities,14)==std::vector<float>(14,1),"Failure changed priorities");
  rejects([&] { gpuSampledTrainStep(a); });
  freeGpuSampledTrainContext(a);
  a=createGpuSampledTrainContext(model,coords,rgb,5,tc);
  probabilities.upload(std::vector<double>(10,1.0/7));
  auto bad_t=t.read(); bad_t.back()=std::numeric_limits<float>::quiet_NaN(); t.upload(bad_t);
  rejects([&] { gpuSampledTrainStep(a,probes); });
  modelMatches(a.training,model);
  check(a.failed && a.step==0,"Invalid time did not stop context");
  freeGpuSampledTrainContext(a);
  rejects([&] { gpuSampledTrainStep(a); });
  auto invalid=tc; invalid.num_frequencies=128;
  rejects([&] { createGpuSampledTrainContext(model,coords,rgb,5,invalid); });
  rejects([&] { createGpuSampledTrainContext(model,coords,rgb,8,tc); });
}
} // namespace

int main() {
  try {
    parity(LossMode::MSE,false,false,true);
    parity(LossMode::MSE,false,false,false);
    parity(LossMode::CICFM,false,false,true);
    parity(LossMode::CICFM,true,false,false);
    parity(LossMode::CICFM,false,false,false,true);
    parity(LossMode::MSE,false,true,false);
    parity(LossMode::CICFM,false,true,false);
    replayAndFailure();
    std::cout << "test_sampled_train_step_cuda PASS\n";
  } catch (const std::exception &e) { std::cerr << e.what() << '\n'; return 1; }
}

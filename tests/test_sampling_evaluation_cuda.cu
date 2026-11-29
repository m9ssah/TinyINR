#include "../examples/gpu_sampling_evaluation.cuh"
#include "gpu_sampling_test_utils.cuh"
#include "kernel/sampled_train_step.cuh"
#include "training/loss.h"

using namespace sampling_test;
void parity(bool flow) {
  adaptive_demo::Options o;
  o.points=17; o.samples=7; o.hidden=8; o.frequencies=2; o.eval_probes=2;
  o.mode=flow ? "cicfm" : "mse";
  const auto batch=adaptive_demo::syntheticImage(o.points);
  const auto probes=adaptive_demo::makeProbes(batch,o);
  MlpConfig mc{flow ? 14 : 10,8,3,3,ActivationKind::SiLU};
  auto model=createMlp(mc,17);
  TrainStepConfig tc{flow ? LossMode::CICFM : LossMode::MSE,2,3,2,0.001f,false,123};
  auto a=createGpuSampledTrainContext(model,batch.coordinates(),batch.values(),7,tc);
  auto b=createGpuSampledTrainContext(model,batch.coordinates(),batch.values(),7,tc);
  GpuSamplingEvaluation evaluation(mc,probes);
  for (int step=0;step<3;++step) {
    double expected=0;
    downloadMlp(a.training.mlp,model);
    for (const auto &p:probes) expected+=mseLoss(mlpForward(model,p.first).output,p.second);
    near(evaluation.evaluate(a.training.mlp),expected/probes.size(),1e-5,1e-3);
    const auto ar=gpuSampledTrainStep(a), br=gpuSampledTrainStep(b);
    std::vector<float> av(21),bv(21);
    cuda_d2h(av.data(),ar.training.prediction,21);
    cuda_d2h(bv.data(),br.training.prediction,21);
    for (int i=0;i<21;++i) near(av[i],bv[i],1e-6,1e-5);
    std::vector<int64_t> ai(7),bi(7);
    CUDA_CHECK(cudaMemcpy(ai.data(),ar.indices,7*sizeof(int64_t),cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(bi.data(),br.indices,7*sizeof(int64_t),cudaMemcpyDeviceToHost));
    check(ai==bi,"Evaluation changed selected coordinates");
  }
  freeGpuSampledTrainContext(a); freeGpuSampledTrainContext(b);
}
int main() {
  try { parity(false); parity(true); std::cout << "test_sampling_evaluation_cuda PASS\n"; }
  catch (const std::exception &e) { std::cerr << e.what() << '\n'; return 1; }
}

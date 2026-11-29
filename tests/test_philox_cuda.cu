#include "gpu_sampling_test_utils.cuh"
#include "kernel/philox.cuh"

using namespace sampling_test;
__global__ void generate(uint4_rng *words, double *values) {
  if (threadIdx.x || blockIdx.x) return;
  words[0] = philox_sample(0,0,0,10);
  words[1] = philox_sample(123,4,7ULL<<32,10);
  words[2] = philox_sample(123,4,7ULL<<32,10);
  words[3] = philox_sample(123,5,7ULL<<32,10);
  words[4] = philox_sample(123,6,7ULL<<32,10);
  words[5] = philox_sample(123,4,(7ULL<<32)|1,10);
  words[6] = philox_sample(123,4,8ULL<<32,10);
  words[7] = philox_sample((1ULL<<32)|123,4,7ULL<<32,10);
  values[0] = uint_to_uniform_float(0);
  values[1] = uint_to_uniform_float(UINT32_MAX);
  values[2] = uint2_to_uniform_double(0,0);
  values[3] = uint2_to_uniform_double(UINT32_MAX,UINT32_MAX);
  values[4] = uint2_to_uniform_double(0,64);
}
bool equal(uint4_rng a,uint4_rng b) {
  return a.x==b.x && a.y==b.y && a.z==b.z && a.w==b.w;
}
int main() {
  try {
    Buffer<uint4_rng> words(8); Buffer<double> values(5);
    generate<<<1,1>>>(words.data,values.data); CUDA_CHECK_LAST_ERROR();
    const auto w=words.read(); const auto v=values.read();
    // Standard Philox4x32-10 zero-counter, zero-key known-answer vector.
    check(equal(w[0],{0x6627e8d5u,0xe169c58du,0xbc57ac4cu,0x9b00dbd8u}),"Philox known-answer failed");
    check(equal(w[1],w[2]),"Philox replay failed");
    for (int i=3;i<8;++i)
      for (int j=3;j<i;++j) check(!equal(w[i],w[j]),"Counter domains overlap");
    for (int i=3;i<8;++i) check(!equal(w[1],w[i]),"Seed/domain/step/retry not distinguished");
    check(v[0]==0 && v[2]==0,"Uniform lower endpoint");
    check(v[1]==1.0-1.0/16777216.0,"Float upper endpoint");
    check(v[3]==1.0-1.0/9007199254740992.0,"Double upper endpoint");
    check(v[4]==1.0/9007199254740992.0,"Double lost low bits");
    std::cout << "test_philox_cuda PASS\n";
  } catch (const std::exception &e) { std::cerr << e.what() << '\n'; return 1; }
}

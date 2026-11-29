#!/usr/bin/env bash
# Run on an NVIDIA host: bash scripts/validate_gpu_sampling.sh /tmp/tinyinr-validation
# Override CUDA_VISIBLE_DEVICES, CMAKE_CUDA_ARCHITECTURES and JOBS if needed.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
output="${1:?provide a new validation output directory}"
if [[ -e "$output" ]]; then
  echo "Refusing to overwrite existing validation directory: $output" >&2
  exit 1
fi
for command in cmake nvcc nvidia-smi compute-sanitizer python3; do
  command -v "$command" >/dev/null || { echo "Missing $command" >&2; exit 1; }
done
mkdir -p "$output"
output="$(cd "$output" && pwd)"
exec > >(tee "$output/validation.log") 2>&1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
nvidia-smi
nvcc --version
cmake --version
 git -C "$root" rev-parse HEAD
 git -C "$root" status --short
cpu_tests=(test_ppm test_fourier_embedding_tensor test_attention test_attention_reference
  test_mlp_forward test_loss test_cicfm test_mlp_backward test_training_debug
  test_train_step test_full_size_baseline test_coordinate_sampler test_coordinate_batch
  test_sampled_train_step)
gpu_tests=(test_philox_cuda test_fourier_embedding_cuda test_cpu_cuda_parity test_silu_cuda
  test_mlp_forward_cuda test_mse_cuda test_mlp_backward_cuda test_train_step_cuda
  test_train_step_device test_coordinate_gather_cuda test_coordinate_sampler_cuda
  test_coordinate_priority_cuda test_sampled_train_step_cuda test_sampling_evaluation_cuda
  test_adamw_cuda test_train_step_resident_cuda)
for configuration in Debug Release; do
  build="$output/$configuration"
  cmake -S "$root" -B "$build" -DCMAKE_BUILD_TYPE="$configuration" \
    -DCMAKE_CUDA_ARCHITECTURES="${CMAKE_CUDA_ARCHITECTURES:-native}"
  cmake --build "$build" -j "${JOBS:-4}"
  for name in "${cpu_tests[@]}" "${gpu_tests[@]}"; do "$build/$name"; done
  python3 "$root/tests/test_adaptive_sampling_demo.py" "$build/train_adaptive_sampling"
  python3 "$root/tests/test_adaptive_sampling_cuda_demo.py" "$build/train_adaptive_sampling_cuda"
  python3 "$root/tests/test_adaptive_sampling_benchmark.py" "$build/bench_adaptive_sampling"
done
for tool in memcheck racecheck synccheck; do
  for name in test_philox_cuda test_train_step_device test_coordinate_gather_cuda test_coordinate_sampler_cuda \
      test_coordinate_priority_cuda test_sampled_train_step_cuda test_sampling_evaluation_cuda; do
    compute-sanitizer --tool "$tool" --error-exitcode 99 "$output/Debug/$name"
  done
done
echo "GPU sampling validation PASS; results in $output"

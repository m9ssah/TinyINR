cmake_minimum_required(VERSION 3.28)
project(TinyINR LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

include(CheckLanguage)
check_language(CUDA)
if(CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 14)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES native)
    endif()
endif()


add_library(tinyinr_core STATIC
    src/tensor.cpp
    src/model/mlp.cpp
    src/ops/coordinate_batch.cpp
    src/ops/attention.cpp
    src/ops/fourier_embedding_raw.cpp
    src/ops/fourier_embedding.cpp
    src/sampling/coordinate_sampler.cpp
    src/training/cicfm.cpp
    src/training/loss.cpp
    src/training/train_debug.cpp
    src/training/train_step.cpp
    src/training/sampled_train_step.cpp
)
target_include_directories(tinyinr_core PUBLIC include)

add_library(tinyinr_io STATIC src/io/ppm.cpp)
target_include_directories(tinyinr_io PUBLIC include)

add_executable(test_ppm tests/test_ppm.cpp)
target_link_libraries(test_ppm PRIVATE tinyinr_io)

add_executable(test_fourier_embedding_tensor
    tests/test_fourier_embedding_tensor.cpp
)
target_link_libraries(test_fourier_embedding_tensor PRIVATE tinyinr_core)

add_executable(test_attention
    tests/test_attention.cpp
)
target_link_libraries(test_attention PRIVATE tinyinr_core)

add_executable(test_attention_reference
    tests/test_attention_reference.cpp
)
target_link_libraries(test_attention_reference PRIVATE tinyinr_core)

add_executable(test_mlp_forward
    tests/test_mlp_forward.cpp
)
target_link_libraries(test_mlp_forward PRIVATE tinyinr_core)

add_executable(test_loss
    tests/test_loss.cpp
)
target_link_libraries(test_loss PRIVATE tinyinr_core)

add_executable(test_cicfm
    tests/test_cicfm.cpp
)
target_link_libraries(test_cicfm PRIVATE tinyinr_core)

add_executable(test_mlp_backward
    tests/test_mlp_backward.cpp
)
target_link_libraries(test_mlp_backward PRIVATE tinyinr_core)

add_executable(test_training_debug
    tests/test_training_debug.cpp
)
target_link_libraries(test_training_debug PRIVATE tinyinr_core)

add_executable(test_train_step
    tests/test_train_step.cpp
)
target_link_libraries(test_train_step PRIVATE tinyinr_core)

add_executable(test_full_size_baseline
    tests/test_full_size_baseline.cpp
)
target_link_libraries(test_full_size_baseline PRIVATE tinyinr_core)

add_executable(test_coordinate_sampler
    tests/test_coordinate_sampler.cpp
)
target_link_libraries(test_coordinate_sampler PRIVATE tinyinr_core)

add_executable(test_coordinate_batch
    tests/test_coordinate_batch.cpp
)
target_link_libraries(test_coordinate_batch PRIVATE tinyinr_core)

add_executable(test_sampled_train_step
    tests/test_sampled_train_step.cpp
)
target_link_libraries(test_sampled_train_step PRIVATE tinyinr_core)


add_executable(train_adaptive_sampling examples/train_adaptive_sampling.cpp)
target_link_libraries(train_adaptive_sampling PRIVATE tinyinr_core tinyinr_io)
target_compile_definitions(train_adaptive_sampling PRIVATE TINYINR_BUILD_TYPE="$<CONFIG>")

if(CMAKE_CUDA_COMPILER)
    # CUDA kernel library:
    add_library(kernels STATIC
        src/kernels/coordinate_gather.cu
        src/kernels/coordinate_embedding.cu
        src/kernels/silu.cu
        src/kernels/linear_forward.cu
        src/kernels/linear_backward.cu
        src/kernels/mlp_forward.cu
        src/kernels/mse.cu
        src/kernels/sgd.cu
        src/kernels/mlp_backward.cu
        src/kernels/cicfm.cu
        src/kernels/train_step.cu
        src/kernels/adamw.cu
    )
    target_compile_options(kernels PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--generate-line-info>)
    target_include_directories(kernels PUBLIC src/kernels)
    target_link_libraries(kernels PUBLIC tinyinr_core)

    # CUDA tests:
    add_executable(test_fourier_embedding_cuda
        tests/test_fourier_embedding_cuda.cu
    )
    target_link_libraries(test_fourier_embedding_cuda PRIVATE kernels)
    target_include_directories(test_fourier_embedding_cuda PRIVATE src/kernels)

    add_executable(test_cpu_cuda_parity
        tests/test_cpu_cuda_parity.cu
    )
    target_link_libraries(test_cpu_cuda_parity PRIVATE kernels)
    target_include_directories(test_cpu_cuda_parity PRIVATE src/kernels)

    add_executable(test_silu_cuda
        tests/test_silu.cu
    )
    target_link_libraries(test_silu_cuda PRIVATE kernels tinyinr_core)
    target_include_directories(test_silu_cuda PRIVATE src/kernels)

    add_executable(test_mlp_forward_cuda
        tests/test_mlp_forward.cu
    )
    target_link_libraries(test_mlp_forward_cuda PRIVATE kernels tinyinr_core)
    target_include_directories(test_mlp_forward_cuda PRIVATE src/kernels)

    add_executable(test_mse_cuda
        tests/test_mse.cu
    )
    target_link_libraries(test_mse_cuda PRIVATE kernels tinyinr_core)
    target_include_directories(test_mse_cuda PRIVATE src/kernels)

    add_executable(test_mlp_backward_cuda
        tests/test_mlp_backward.cu
    )
    target_link_libraries(test_mlp_backward_cuda PRIVATE kernels tinyinr_core)
    target_include_directories(test_mlp_backward_cuda PRIVATE src/kernels)

    add_executable(test_train_step_cuda
        tests/test_train_step_cuda.cu
    )
    target_link_libraries(test_train_step_cuda PRIVATE kernels tinyinr_core)
    target_include_directories(test_train_step_cuda PRIVATE src/kernels)

    add_executable(test_train_step_device tests/test_train_step_device.cu)
    target_link_libraries(test_train_step_device PRIVATE kernels)

    add_executable(test_coordinate_gather_cuda tests/test_coordinate_gather_cuda.cu)
    target_link_libraries(test_coordinate_gather_cuda PRIVATE kernels)

    add_library(sampling_kernels STATIC
        src/kernels/coordinate_sampler.cu
        src/kernels/coordinate_priority.cu
        src/kernels/sampled_train_step.cu
    )
    set_target_properties(sampling_kernels PROPERTIES CUDA_STANDARD 17)
    target_link_libraries(sampling_kernels PUBLIC kernels)
    add_executable(test_philox_cuda tests/test_philox_cuda.cu)
    target_link_libraries(test_philox_cuda PRIVATE kernels)

    add_executable(test_coordinate_sampler_cuda tests/test_coordinate_sampler_cuda.cu)
    target_link_libraries(test_coordinate_sampler_cuda PRIVATE sampling_kernels)

    add_executable(test_coordinate_priority_cuda tests/test_coordinate_priority_cuda.cu)
    target_link_libraries(test_coordinate_priority_cuda PRIVATE sampling_kernels)

    add_executable(test_sampled_train_step_cuda tests/test_sampled_train_step_cuda.cu)
    target_link_libraries(test_sampled_train_step_cuda PRIVATE sampling_kernels)

    add_executable(test_adamw_cuda
        tests/test_adamw_cuda.cu
    )
    target_link_libraries(test_adamw_cuda PRIVATE kernels tinyinr_core)

    add_executable(test_train_step_resident_cuda
        tests/test_train_step_resident_cuda.cu
    )
    target_link_libraries(test_train_step_resident_cuda PRIVATE kernels tinyinr_core)

    # CUDA benchmark target:
    add_executable(bench_coordinate_embedding
        benchmarks/bench_coordinate_embedding.cu
    )
    target_link_libraries(bench_coordinate_embedding PRIVATE kernels)
    target_include_directories(bench_coordinate_embedding PRIVATE src/kernels)

    add_executable(benchmark_cpu_embedding
        benchmarks/benchmark_cpu_embedding.cpp
    )
    target_link_libraries(benchmark_cpu_embedding PRIVATE kernels)
    target_include_directories(benchmark_cpu_embedding PRIVATE src/kernels)

    add_executable(bench_train_step
        benchmarks/bench_train_step.cu
    )
    target_link_libraries(bench_train_step PRIVATE kernels)
    target_include_directories(bench_train_step PRIVATE src/kernels)

    add_executable(test_sampling_evaluation_cuda tests/test_sampling_evaluation_cuda.cu)
    target_link_libraries(test_sampling_evaluation_cuda PRIVATE sampling_kernels tinyinr_io)

    add_executable(train_adaptive_sampling_cuda examples/train_adaptive_sampling_cuda.cu)
    target_link_libraries(train_adaptive_sampling_cuda PRIVATE sampling_kernels tinyinr_io)
    target_compile_definitions(train_adaptive_sampling_cuda PRIVATE TINYINR_BUILD_TYPE="$<CONFIG>")

    add_executable(bench_adaptive_sampling benchmarks/bench_adaptive_sampling.cu)
    target_link_libraries(bench_adaptive_sampling PRIVATE sampling_kernels tinyinr_io)
    target_compile_definitions(bench_adaptive_sampling PRIVATE TINYINR_BUILD_TYPE="$<CONFIG>")

    add_executable(overfit_image examples/overfit_image.cu)
    target_link_libraries(overfit_image PRIVATE kernels tinyinr_core tinyinr_io)
endif()

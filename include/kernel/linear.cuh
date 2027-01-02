#pragma once

#define TILE_SIZE 16 // todo: MIGHT NEED TO BE CHANGED for diff architectures

__global__ void linear_forward_kernel(const float *d_input,
                                      const float *d_weight_T,
                                      const float *d_bias, float *d_output,
                                      int rows, int in_dim, int out_dim);

__global__ void transpose_weight_kernel(const float *d_weight,
                                        float *d_weight_T, int in_dim,
                                        int out_dim);

__global__ void linear_backward_input_kernel(const float *d_upstream,
                                             const float *d_weight,
                                             float *d_grad_input, int rows,
                                             int in_dim, int out_dim);

__global__ void linear_backward_weight_kernel(const float *d_upstream,
                                              const float *d_input,
                                              float *d_grad_weight, int rows,
                                              int in_dim, int out_dim);

__global__ void linear_backward_bias_kernel(const float *d_upstream,
                                            float *d_grad_bias, int rows,
                                            int out_dim);

// linear_forward_kernel is tiled
//  one block per TILE_SIZE x TILE_SIZE patch of
//  the output, so it needs a 2D launch. silu_kernel stays elementwise and 1D
inline dim3 tiled_grid(int rows, int out_dim) {
  return dim3((out_dim + TILE_SIZE - 1) / TILE_SIZE,
              (rows + TILE_SIZE - 1) / TILE_SIZE);
}
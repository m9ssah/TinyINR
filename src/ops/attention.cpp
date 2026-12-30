/*
classic multi-head attention (attention is all you need)
*/

#include "ops/attention.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require_shape(const Tensor &tensor, const std::vector<int64_t> &shape,
                   const char *name) {
  if (tensor.shape() != shape) {
    throw std::invalid_argument(std::string(name) + " has an invalid shape");
  }
}

void validate_attention_arguments(const AttentionWeights &weights,
                                  const AttentionInputs &inputs,
                                  const AttentionConfig &config) {
  if (config.input_dim <= 0 || config.latent_dim <= 0 ||
      config.num_heads <= 0 || config.num_latents <= 0 ||
      config.latent_dim % config.num_heads != 0) {
    throw std::invalid_argument("invalid attention configuration");
  }
  if (inputs.features.ndim() != 3 || inputs.latents.ndim() != 3) {
    throw std::invalid_argument("attention inputs must have shape [B, N, D]");
  }

  const int64_t batch_size = inputs.features.shape()[0];
  if (inputs.features.shape()[2] != config.input_dim ||
      inputs.latents.shape() !=
          std::vector<int64_t>(
              {batch_size, config.num_latents, config.latent_dim})) {
    throw std::invalid_argument("attention input shapes do not match config");
  }

  require_shape(weights.w_Q, {config.input_dim, config.latent_dim}, "w_Q");
  require_shape(weights.b_Q, {config.latent_dim}, "b_Q");
  require_shape(weights.w_KV, {config.latent_dim, 2 * config.latent_dim},
                "w_KV");
  require_shape(weights.b_KV, {2 * config.latent_dim}, "b_KV");
  require_shape(weights.w_O, {config.latent_dim, config.latent_dim}, "w_O");
  require_shape(weights.b_O, {config.latent_dim}, "b_O");
}

// y = x @ W + b for `rows` rows. W is [in_dim, out_dim], row-major.
void project(const float *x, const float *W, const float *b, float *y,
             int64_t rows, int64_t in_dim, int64_t out_dim) {
  for (int64_t r = 0; r < rows; r++) {
    float *out = y + r * out_dim;
    std::copy(b, b + out_dim, out);
    for (int64_t i = 0; i < in_dim; i++) {
      const float x_i = x[r * in_dim + i];
      for (int64_t d = 0; d < out_dim; d++) {
        out[d] += x_i * W[i * out_dim + d];
      }
    }
  }
}

} // namespace

Tensor attention(const AttentionWeights &weights, const AttentionInputs &inputs,
                 const AttentionConfig &config, AttentionDebug *debug) {
  validate_attention_arguments(weights, inputs, config);
  if (debug)
    *debug = AttentionDebug();

  const int64_t batch_size = inputs.features.shape()[0];         // B
  const int64_t num_points = inputs.features.shape()[1];         // N
  const int64_t num_latents = config.num_latents;                // L
  const int64_t d_model = config.latent_dim;                     // D_model
  const int64_t head_dim = config.latent_dim / config.num_heads; // d_k = d_v

  Tensor queries({batch_size, num_points, d_model}); // Q, [B, N, D_model]
  Tensor keys_values({batch_size, config.num_latents,
                      2 * d_model}); // [K | V], [B, L, 2 * D_model]
  Tensor heads({batch_size, num_points, d_model});
  Tensor output({batch_size, num_points, d_model}); // output

  const float scale =
      1.0f / std::sqrt(static_cast<float>(head_dim)); // 1/sqrt(d_k)
  std::vector<float> probs(static_cast<size_t>(num_latents));

  for (int64_t b = 0; b < batch_size; b++) {
    float *q_b = queries.data() + b * num_points * d_model;
    float *kv_b = keys_values.data() + b * num_latents * 2 * d_model;
    float *heads_b = heads.data() + b * num_points * d_model;

    // step 1: q projection (queries = features @ W_q + b_q)
    project(inputs.features.data() + b * num_points * config.input_dim,
            weights.w_Q.data(), weights.b_Q.data(), q_b, num_points,
            config.input_dim, d_model);

    // step 2: fused KV projection (kv = latents @ W_kv + b_kv)
    project(inputs.latents.data() + b * num_latents * d_model,
            weights.w_KV.data(), weights.b_KV.data(), kv_b, num_latents,
            d_model, 2 * d_model);

    // steps 3-5: per-head scaled dot-product attention
    for (int64_t h = 0; h < config.num_heads; h++) {
      const int64_t head_offset = h * head_dim;
      const int64_t value_offset = d_model + head_offset;
      for (int64_t n = 0; n < num_points; n++) {
        const float *q = q_b + n * d_model + head_offset;
        float *out = heads_b + n * d_model + head_offset;

        // step 3: scores[l] = (q . k_l) / sqrt(d_k), tracking the row max.
        float max_score = -std::numeric_limits<float>::infinity();
        for (int64_t l = 0; l < num_latents; l++) {
          const float *k = kv_b + l * 2 * d_model + head_offset;
          float score = 0.0f;
          for (int64_t d = 0; d < head_dim; d++) {
            score += q[d] * k[d];
          }
          score *= scale;
          if (debug)
            debug->scores.push_back(score);
          probs[static_cast<size_t>(l)] = score;
          max_score = std::max(max_score, score);
        }

        // step 4: softmax
        float normalizer = 0.0f;
        for (float &p : probs) {
          p = std::exp(p - max_score);
          normalizer += p;
        }
        const float inv_normalizer = 1.0f / normalizer;
        for (float &p : probs) {
          p *= inv_normalizer;
        }

        // step 5: head output = sum_l probs[l] * v_l (heads starts at zero)
        for (int64_t l = 0; l < num_latents; l++) {
          const float *v = kv_b + l * 2 * d_model + value_offset;
          const float p = probs[static_cast<size_t>(l)];
          for (int64_t d = 0; d < head_dim; d++) {
            out[d] += p * v[d];
          }
        }
      }
    }

    // step 6: output projection
    project(heads_b, weights.w_O.data(), weights.b_O.data(),
            output.data() + b * num_points * d_model, num_points, d_model,
            d_model);
  }

  if (debug) {
    debug->Q.assign(queries.data(), queries.data() + queries.numel());
    debug->KV.assign(keys_values.data(),
                     keys_values.data() + keys_values.numel());
    debug->heads.assign(heads.data(), heads.data() + heads.numel());
  }

  return output;
}

Tensor latent_to_coordinate_attention(const AttentionWeights &weights,
                                      const CoordinateBatch &batch,
                                      const Tensor &latents,
                                      const AttentionConfig &config) {
  return attention(weights, {batch.coordinates(), latents}, config);
}

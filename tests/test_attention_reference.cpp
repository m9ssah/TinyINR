/*
construction (dims B=2, N=3, L=4, input_dim=5, D_model=8, H=2, d_k=4)
*/

#undef NDEBUG

#include <cassert>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "ops/attention.h"

namespace {

constexpr int64_t kBatch = 2;
constexpr int64_t kPoints = 3;
constexpr int64_t kLatents = 4;
constexpr int64_t kInputDim = 5;
constexpr int64_t kModelDim = 8;
constexpr int64_t kHeads = 2;
constexpr int64_t kHeadDim = kModelDim / kHeads;

void assertNear(float actual, float expected) {
  assert(std::fabs(actual - expected) < 1e-6f);
}

float latentScale(int64_t b) { return b == 0 ? 1.0f : 1.5f; }
float biasQ(int64_t d) { return 0.05f * static_cast<float>(d + 1); }
float biasV(int64_t d) { return 0.25f * static_cast<float>(d + 1); }
float biasO(int64_t d) { return 0.1f - 0.2f * static_cast<float>(d + 1); }

float featureAt(int64_t b, int64_t n, int64_t i) {
  return 0.3f * static_cast<float>(i + 1) - 0.5f * static_cast<float>(n + 1) +
         0.7f * static_cast<float>(b);
}

AttentionConfig makeConfig() {
  AttentionConfig config;
  config.input_dim = kInputDim;
  config.latent_dim = kModelDim;
  config.num_heads = kHeads;
  config.num_latents = kLatents;
  return config;
}

AttentionWeights makeWeights() {
  Tensor w_Q({kInputDim, kModelDim});
  for (int64_t i = 0; i < kInputDim; i++) {
    w_Q.at({i, i}) = 1.0f;
  }
  w_Q.at({0, 5}) = 1.0f;
  w_Q.at({1, 6}) = 1.0f;
  w_Q.at({2, 7}) = 1.0f;

  Tensor b_Q({kModelDim});
  for (int64_t d = 0; d < kModelDim; d++) {
    b_Q.at({d}) = biasQ(d);
  }

  Tensor w_KV({kModelDim, 2 * kModelDim});
  for (int64_t i = 0; i < kModelDim; i++) {
    w_KV.at({i, i}) = 1.0f; // K = latents
    w_KV.at({i, kModelDim + i}) =
        2.0f; // V = 2 * latents (mult by 2 to catch a swap)
  }

  Tensor b_KV({2 * kModelDim});
  for (int64_t d = 0; d < kModelDim; d++) {
    b_KV.at({kModelDim + d}) = biasV(d);
  }

  Tensor w_O({kModelDim, kModelDim});
  for (int64_t i = 0; i < kModelDim; ++i) {
    w_O.at({i, (i + 1) % kModelDim}) = 1.0f; // cyclic shift
    w_O.at({i, i}) = 0.5f;                   // diagonal half-weight
  }

  Tensor b_O({kModelDim});
  for (int64_t d = 0; d < kModelDim; ++d) {
    b_O.at({d}) = biasO(d);
  }

  return AttentionWeights{w_Q, b_Q, w_KV, b_KV, w_O, b_O};
}

Tensor makeLatents() {
  Tensor latents({kBatch, kLatents, kModelDim});
  for (int64_t b = 0; b < kBatch; ++b) {
    for (int64_t l = 0; l < kLatents; ++l) {
      latents.at({b, l, l}) = latentScale(b);
      latents.at({b, l, l + kHeadDim}) = latentScale(b);
    }
  }
  return latents;
}

Tensor makeFeatures(float gain) {
  Tensor features({kBatch, kPoints, kInputDim});
  for (int64_t b = 0; b < kBatch; ++b) {
    for (int64_t n = 0; n < kPoints; ++n) {
      for (int64_t i = 0; i < kInputDim; ++i) {
        features.at({b, n, i}) = gain * featureAt(b, n, i);
      }
    }
  }
  return features;
}

std::vector<float> expectedQueries(const Tensor &features, int64_t b,
                                   int64_t n) {
  std::vector<float> q(static_cast<size_t>(kModelDim));
  for (int64_t d = 0; d < kInputDim; ++d) {
    q[static_cast<size_t>(d)] = features.at({b, n, d});
  }
  q[5] = features.at({b, n, 0});
  q[6] = features.at({b, n, 1});
  q[7] = features.at({b, n, 2});
  for (int64_t d = 0; d < kModelDim; ++d) {
    q[static_cast<size_t>(d)] += biasQ(d);
  }
  return q;
}

// saturated == true asks for the infinite-score limit of softmax (one-hot on
// the row max), which is what a numerically stable implementation must
// converge to and what an unstable one turns into NaN.
std::vector<float> expectedOutput(const Tensor &features, int64_t b, int64_t n,
                                  bool saturated) {
  const std::vector<float> q = expectedQueries(features, b, n);
  const float c = latentScale(b);
  const float scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));

  std::vector<float> heads(static_cast<size_t>(kModelDim));
  for (int64_t h = 0; h < kHeads; ++h) {
    std::vector<float> scores(static_cast<size_t>(kHeadDim));
    for (int64_t j = 0; j < kHeadDim; ++j) {
      scores[static_cast<size_t>(j)] =
          scale * c * q[static_cast<size_t>(h * kHeadDim + j)];
    }

    std::vector<float> probs(static_cast<size_t>(kHeadDim), 0.0f);
    if (saturated) {
      size_t best = 0;
      for (size_t j = 1; j < probs.size(); ++j) {
        if (scores[j] > scores[best]) {
          best = j;
        }
      }
      probs[best] = 1.0f;
    } else {
      float total = 0.0f;
      for (size_t j = 0; j < probs.size(); ++j) {
        probs[j] = std::exp(scores[j]);
        total += probs[j];
      }
      for (size_t j = 0; j < probs.size(); ++j) {
        probs[j] /= total;
      }
    }

    for (int64_t j = 0; j < kHeadDim; ++j) {
      heads[static_cast<size_t>(h * kHeadDim + j)] =
          2.0f * c * probs[static_cast<size_t>(j)] + biasV(h * kHeadDim + j);
    }
  }

  std::vector<float> output(static_cast<size_t>(kModelDim));
  for (int64_t d = 0; d < kModelDim; ++d) {
    const size_t shifted = static_cast<size_t>((d + kModelDim - 1) % kModelDim);
    output[static_cast<size_t>(d)] =
        heads[shifted] + 0.5f * heads[static_cast<size_t>(d)] + biasO(d);
  }
  return output;
}

void expectThrows(const AttentionWeights &weights,
                  const AttentionInputs &inputs, const AttentionConfig &config,
                  const char *what) {
  bool threw = false;
  try {
    (void)attention(weights, inputs, config);
  } catch (const std::invalid_argument &) {
    threw = true;
  }
  if (!threw) {
    std::cerr << "expected a throw for: " << what << "\n";
  }
  assert(threw);
}

} // namespace

int main() {
  const AttentionConfig config = makeConfig();
  const AttentionWeights weights = makeWeights();
  const Tensor latents = makeLatents();
  const Tensor features = makeFeatures(1.0f);

  // 1. full forward against the closed form above
  const Tensor output = attention(weights, {features, latents}, config);
  assert(output.shape() == std::vector<int64_t>({kBatch, kPoints, kModelDim}));
  for (int64_t b = 0; b < kBatch; ++b) {
    for (int64_t n = 0; n < kPoints; ++n) {
      const std::vector<float> expected = expectedOutput(features, b, n, false);
      for (int64_t d = 0; d < kModelDim; ++d) {
        assertNear(output.at({b, n, d}), expected[static_cast<size_t>(d)]);
      }
    }
  }

  // 2. Attention is permutation-invariant over the latent bank: reordering the
  // (K, V) pairs cannot change the result. Catches an l/d index swap.
  {
    const int64_t permutation[kLatents] = {2, 0, 3, 1};
    Tensor permuted({kBatch, kLatents, kModelDim});
    for (int64_t b = 0; b < kBatch; ++b) {
      for (int64_t l = 0; l < kLatents; ++l) {
        for (int64_t d = 0; d < kModelDim; ++d) {
          permuted.at({b, permutation[l], d}) = latents.at({b, l, d});
        }
      }
    }
    const Tensor reordered = attention(weights, {features, permuted}, config);
    for (int64_t i = 0; i < output.numel(); ++i) {
      assertNear(reordered.data()[static_cast<size_t>(i)],
                 output.data()[static_cast<size_t>(i)]);
    }
  }

  // 3. Samples must not leak into each other: sample 1 run alone has to
  // reproduce the b=1 slice of the batched run. Catches a batch-stride bug.
  {
    Tensor lone_features({1, kPoints, kInputDim});
    Tensor lone_latents({1, kLatents, kModelDim});
    for (int64_t n = 0; n < kPoints; ++n) {
      for (int64_t i = 0; i < kInputDim; ++i) {
        lone_features.at({0, n, i}) = features.at({1, n, i});
      }
    }
    for (int64_t l = 0; l < kLatents; ++l) {
      for (int64_t d = 0; d < kModelDim; ++d) {
        lone_latents.at({0, l, d}) = latents.at({1, l, d});
      }
    }
    const Tensor lone =
        attention(weights, {lone_features, lone_latents}, config);
    for (int64_t n = 0; n < kPoints; ++n) {
      for (int64_t d = 0; d < kModelDim; ++d) {
        assertNear(lone.at({0, n, d}), output.at({1, n, d}));
      }
    }
  }

  // 4. Numerical stability: scores around 5e3 overflow exp() unless the row max
  // is subtracted first. Output must stay finite and land on the one-hot limit.
  {
    const Tensor large = makeFeatures(1.0e4f);
    const Tensor saturated = attention(weights, {large, latents}, config);
    for (int64_t b = 0; b < kBatch; ++b) {
      for (int64_t n = 0; n < kPoints; ++n) {
        const std::vector<float> expected = expectedOutput(large, b, n, true);
        for (int64_t d = 0; d < kModelDim; ++d) {
          assert(std::isfinite(saturated.at({b, n, d})));
          assertNear(saturated.at({b, n, d}), expected[static_cast<size_t>(d)]);
        }
      }
    }
  }

  // 5. debug tracing, everything must match the closed form above
  {
    AttentionDebug debug;
    (void)attention(weights, {features, latents}, config, &debug);
    const Tensor traced =
        attention(weights, {features, latents}, config, &debug);
    for (int64_t i = 0; i < output.numel(); ++i) {
      assert(traced.data()[i] == output.data()[i]);
    }

    assert(debug.Q.size() == 48);      // [B, N, D_model]
    assert(debug.KV.size() == 128);    // [B, L, 2 * D_model]
    assert(debug.scores.size() == 48); // [B, H, N, L]
    assert(debug.heads.size() == 48);  // [B, N, D_model]

    for (int64_t b = 0; b < kBatch; ++b) {
      for (int64_t l = 0; l < kLatents; ++l) {
        const float *kv = debug.KV.data() + (b * kLatents + l) * 2 * kModelDim;
        for (int64_t d = 0; d < kModelDim; ++d) {
          assertNear(kv[d], latents.at({b, l, d}));
          assertNear(kv[kModelDim + d],
                     2.0f * latents.at({b, l, d}) + biasV(d));
        }
      }
      for (int64_t n = 0; n < kPoints; ++n) {
        const std::vector<float> q = expectedQueries(features, b, n);
        const float *row = debug.Q.data() + (b * kPoints + n) * kModelDim;
        const float *heads = debug.heads.data() + (b * kPoints + n) * kModelDim;
        for (int64_t d = 0; d < kModelDim; ++d) {
          assertNear(row[d], q[static_cast<size_t>(d)]);
          assertNear(heads[(d + kModelDim - 1) % kModelDim] + 0.5f * heads[d] +
                         biasO(d),
                     output.at({b, n, d}));
        }
        // scores[l] = c_b * q_h[l] / sqrt(d_k), and sqrt(d_k) = 2
        for (int64_t h = 0; h < kHeads; ++h) {
          for (int64_t l = 0; l < kLatents; ++l) {
            const int64_t idx = ((b * kHeads + h) * kPoints + n) * kLatents + l;
            assertNear(debug.scores[static_cast<size_t>(idx)],
                       latentScale(b) *
                           q[static_cast<size_t>(h * kHeadDim + l)] / 2.0f);
          }
        }
      }
    }
  }

  // 6. validation of rejection branches
  {
    const AttentionInputs inputs{features, latents};

    AttentionConfig indivisible = config;
    indivisible.num_heads = 3; // 8 % 3 != 0
    expectThrows(weights, inputs, indivisible, "latent_dim % num_heads != 0");

    AttentionConfig no_heads = config;
    no_heads.num_heads = 0;
    expectThrows(weights, inputs, no_heads, "num_heads == 0");

    AttentionConfig wrong_input_dim = config;
    wrong_input_dim.input_dim = kInputDim - 1;
    expectThrows(weights, inputs, wrong_input_dim, "input_dim mismatch");

    AttentionConfig wrong_latent_count = config;
    wrong_latent_count.num_latents = kLatents - 1;
    expectThrows(weights, inputs, wrong_latent_count, "num_latents mismatch");

    const AttentionInputs flat{features.reshape({kBatch * kPoints, kInputDim}),
                               latents};
    expectThrows(weights, flat, config, "features is not 3-D");

    Tensor short_batch({kBatch - 1, kLatents, kModelDim});
    expectThrows(weights, {features, short_batch}, config,
                 "latents batch size mismatch");

    AttentionWeights bad_w_Q = weights;
    bad_w_Q.w_Q = Tensor({kInputDim - 1, kModelDim});
    expectThrows(bad_w_Q, inputs, config, "mis-shaped w_Q");

    AttentionWeights bad_b_Q = weights;
    bad_b_Q.b_Q = Tensor({kModelDim - 1});
    expectThrows(bad_b_Q, inputs, config, "mis-shaped b_Q");

    AttentionWeights bad_w_KV = weights;
    bad_w_KV.w_KV = Tensor({kModelDim, kModelDim}); // unfused width
    expectThrows(bad_w_KV, inputs, config, "mis-shaped w_KV");

    AttentionWeights bad_b_KV = weights;
    bad_b_KV.b_KV = Tensor({kModelDim});
    expectThrows(bad_b_KV, inputs, config, "mis-shaped b_KV");

    AttentionWeights bad_w_O = weights;
    bad_w_O.w_O = Tensor({kModelDim, kHeadDim});
    expectThrows(bad_w_O, inputs, config, "mis-shaped w_O");

    AttentionWeights bad_b_O = weights;
    bad_b_O.b_O = Tensor({kHeadDim});
    expectThrows(bad_b_O, inputs, config, "mis-shaped b_O");
  }

  std::cout << "test_attention PASS\n";
  return 0;
}

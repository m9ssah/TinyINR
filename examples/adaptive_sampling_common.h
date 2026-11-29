#pragma once
#include <cmath>
#include <iostream>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include "io/ppm.h"
#include "ops/coordinate_batch.h"
#include "ops/fourier_embedding.h"
#include "training/cicfm.h"

namespace adaptive_demo {
struct Options {
  std::string mode = "cicfm", sampling = "adaptive", csv = "adaptive_sampling.csv", image;
  int points = 256, samples = 64, steps = 20, hidden = 16, frequencies = 8;
  int eval_every = 5, eval_probes = 3;
  float learning_rate = 0.001f, eta = 0.10f, beta = 0.90f;
  uint32_t model_seed = 17, sampling_seed = 42, noise_seed = 123, eval_seed = 100000;
};

inline void usage() {
  std::cout << "Adaptive sampling demo (uncorrected training loss)\n"
      "Options: --mode mse|cicfm --sampling uniform|adaptive\n"
      "  --points 256 --samples 64 --steps 20 --hidden 16 --frequencies 8\n"
      "  --learning-rate 0.001 --eta 0.10 --beta 0.90\n"
      "  --model-seed 17 --sampling-seed 42 --noise-seed 123 --eval-seed 100000\n"
      "  --eval-every 5 --eval-probes 3 --csv adaptive_sampling.csv --image input.ppm\n"
      "The CSV path is overwritten. Evaluation includes step 0 and the final step.\n";
}

inline uint64_t integer(const std::string &value, uint64_t maximum) {
  if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos) {
    throw std::invalid_argument("expected an unsigned integer: " + value);
  }
  const auto result = std::stoull(value);
  if (result > maximum) {
    throw std::invalid_argument("integer out of range: " + value);
  }
  return result;
}

inline float real(const std::string &value) {
  size_t consumed = 0;
  const float result = std::stof(value, &consumed);
  if (consumed != value.size() || !std::isfinite(result)) {
    throw std::invalid_argument("expected a finite number: " + value);
  }
  return result;
}

inline Options parse(int argc, char **argv) {
  Options o;
  std::set<std::string> seen;
  for (int i = 1; i < argc; ++i) {
    const std::string key = argv[i];
    if (!seen.insert(key).second || i + 1 == argc) {
      throw std::invalid_argument("duplicate option or missing value: " + key);
    }
    const std::string value = argv[++i];
    const auto number = [&]() {
      return static_cast<int>(integer(value, std::numeric_limits<int>::max()));
    };
    const auto seed = [&]() {
      return static_cast<uint32_t>(integer(value, std::numeric_limits<uint32_t>::max()));
    };
    if (key == "--mode") o.mode = value;
    else if (key == "--sampling") o.sampling = value;
    else if (key == "--csv") o.csv = value;
    else if (key == "--image") o.image = value;
    else if (key == "--points") o.points = number();
    else if (key == "--samples") o.samples = number();
    else if (key == "--steps") o.steps = number();
    else if (key == "--hidden") o.hidden = number();
    else if (key == "--frequencies") o.frequencies = number();
    else if (key == "--eval-every") o.eval_every = number();
    else if (key == "--eval-probes") o.eval_probes = number();
    else if (key == "--learning-rate") o.learning_rate = real(value);
    else if (key == "--eta") o.eta = real(value);
    else if (key == "--beta") o.beta = real(value);
    else if (key == "--model-seed") o.model_seed = seed();
    else if (key == "--sampling-seed") o.sampling_seed = seed();
    else if (key == "--noise-seed") o.noise_seed = seed();
    else if (key == "--eval-seed") o.eval_seed = seed();
    else throw std::invalid_argument("unknown option: " + key);
  }
  if ((o.mode != "mse" && o.mode != "cicfm") ||
      (o.sampling != "uniform" && o.sampling != "adaptive") || o.csv.empty() ||
      o.points <= 0 || o.samples <= 0 || (o.image.empty() && o.samples > o.points) || o.steps <= 0 ||
      o.hidden <= 0 || o.frequencies <= 0 || o.eval_every <= 0 || o.eval_probes <= 0 ||
      o.learning_rate <= 0 || o.eta <= 0 || o.eta > 1 || o.beta < 0 || o.beta >= 1) {
    throw std::invalid_argument("invalid demo configuration (see --help)");
  }
  const int64_t features = 2 + 4 * static_cast<int64_t>(o.frequencies);
  if (o.frequencies >= std::numeric_limits<float>::max_exponent ||
      features > std::numeric_limits<int>::max() / o.points) {
    throw std::invalid_argument("full-grid features exceed CPU embedding limits");
  }
  const uint64_t max_seed = std::numeric_limits<uint32_t>::max();
  if (static_cast<uint64_t>(o.noise_seed) + 2ULL * o.steps - 1 > max_seed ||
      static_cast<uint64_t>(o.eval_seed) + 2ULL * o.eval_probes - 1 > max_seed) {
    throw std::invalid_argument("noise/time seed schedule would wrap");
  }
  return o;
}

inline CoordinateBatch syntheticImage(int points) {
  const int width = static_cast<int>(std::ceil(std::sqrt(static_cast<double>(points))));
  const int height = static_cast<int>((static_cast<int64_t>(points) + width - 1) / width);
  Tensor coordinates({1, points, 2}), values({1, points, 3});
  for (int n = 0; n < points; ++n) {
    const int row = n / width, col = n % width;
    const float x = width == 1 ? 0.5f : static_cast<float>(col) / (width - 1);
    const float y = height == 1 ? 0.5f : static_cast<float>(row) / (height - 1);
    coordinates.at({0, n, 0}) = 2 * x - 1;
    coordinates.at({0, n, 1}) = 2 * y - 1;
    const float detail = x < 0.5f ? 0.5f : ((row + col) % 2 ? 0.1f : 0.9f);
    values.at({0, n, 0}) = x;
    values.at({0, n, 1}) = y;
    values.at({0, n, 2}) = detail;
  }
  return CoordinateBatch(coordinates, values);
}

using Probes = std::vector<std::pair<Tensor, Tensor>>;

inline Probes makeProbes(const CoordinateBatch &batch, const Options &o) {
  Tensor features = fourierEmbedding(batch.coordinates().reshape({o.points, 2}),
                                     o.frequencies).reshape({1, o.points, 2 + 4LL * o.frequencies});
  Probes probes;
  if (o.mode == "mse") {
    probes.emplace_back(std::move(features), batch.values());
  } else {
    for (int p = 0; p < o.eval_probes; ++p) {
      const uint32_t seed = static_cast<uint32_t>(o.eval_seed + 2ULL * p);
      Tensor z0 = sampleUniform(batch.values().shape(), 0, 1, seed);
      Tensor t = sampleUniform({1, o.points, 1}, 0, 1, seed + 1);
      auto probe = makeCicfmBatch(features, batch.values(), z0, t);
      probes.emplace_back(std::move(probe.input), std::move(probe.target_velocity));
    }
  }
  return probes;
}

inline CoordinateBatch loadBatch(Options &o) {
  if (o.image.empty()) return syntheticImage(o.points);
  const Image image = readPPM(o.image);
  const int64_t points = int64_t(image.width) * image.height;
  const int64_t features = 2 + 4LL * o.frequencies;
  if (points <= 0 || points > std::numeric_limits<int>::max() / features ||
      o.samples > points)
    throw std::invalid_argument("image dimensions or sample count exceed limits");
  o.points = static_cast<int>(points);
  return generateCoordinateBatch(image.data, image.height, image.width, image.channels);
}

} // namespace adaptive_demo

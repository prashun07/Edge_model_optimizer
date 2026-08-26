#pragma once

#include <string>
#include <vector>

#include "edge/model_config.hpp"

namespace edge {

struct BenchmarkResult {
    std::string label;
    std::string model_path;
    double size_mb = 0.0;
    double latency_ms = 0.0;
    std::vector<int64_t> sample_top5;
};

double ModelSizeMb(const std::string& model_path);

BenchmarkResult BenchmarkModel(
    const std::string& model_path,
    const std::string& label,
    int runs = ModelConfig::kDefaultBenchmarkRuns,
    int warmup = ModelConfig::kDefaultWarmupRuns,
    int intra_op_threads = ModelConfig::kDefaultIntraOpThreads);

bool WriteBenchmarkJson(
    const BenchmarkResult& fp32,
    const BenchmarkResult& int8,
    const std::string& output_path);

}  // namespace edge

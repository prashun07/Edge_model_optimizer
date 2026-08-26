#include "edge/benchmark.hpp"

#include <chrono>
#include <cmath>
#include <fstream>
#include <random>
#include <stdexcept>

#include "edge/inference_engine.hpp"
#include "edge/preprocess.hpp"

namespace edge {
namespace {

std::vector<float> MakeRandomInput(unsigned seed) {
    std::vector<float> data(ModelConfig::InputElementCount());
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    for (float& value : data) {
        value = dist(rng);
    }
    return data;
}

}  // namespace

double ModelSizeMb(const std::string& model_path) {
    std::ifstream file(model_path, std::ios::binary | std::ios::ate);
    if (!file) {
        throw std::runtime_error("model not found: " + model_path);
    }
    return static_cast<double>(file.tellg()) / (1024.0 * 1024.0);
}

BenchmarkResult BenchmarkModel(
    const std::string& model_path,
    const std::string& label,
    int runs,
    int warmup,
    int intra_op_threads) {
    InferenceEngine engine(model_path, intra_op_threads);
    const std::vector<float> input = MakeRandomInput(42);

    for (int i = 0; i < warmup; ++i) {
        engine.PredictNchw(input, 1);
    }

    auto start = std::chrono::steady_clock::now();
    InferenceResult last;
    for (int i = 0; i < runs; ++i) {
        last = engine.PredictNchw(input, 5);
    }
    auto end = std::chrono::steady_clock::now();

    const double elapsed_ms =
        std::chrono::duration<double, std::milli>(end - start).count() / static_cast<double>(runs);

    BenchmarkResult result;
    result.label = label;
    result.model_path = model_path;
    result.size_mb = ModelSizeMb(model_path);
    result.latency_ms = elapsed_ms;
    result.sample_top5 = last.top_k_indices;
    return result;
}

bool WriteBenchmarkJson(
    const BenchmarkResult& fp32,
    const BenchmarkResult& int8,
    const std::string& output_path) {
    std::ofstream out(output_path);
    if (!out) {
        return false;
    }

    const double reduction = fp32.size_mb > 0.0 ? fp32.size_mb / int8.size_mb : 0.0;

    out << "{\n";
    out << "  \"fp32\": {\n";
    out << "    \"label\": \"" << fp32.label << "\",\n";
    out << "    \"path\": \"" << fp32.model_path << "\",\n";
    out << "    \"size_mb\": " << fp32.size_mb << ",\n";
    out << "    \"latency_ms\": " << fp32.latency_ms << ",\n";
    out << "    \"sample_top5\": [";
    for (std::size_t i = 0; i < fp32.sample_top5.size(); ++i) {
        if (i > 0) {
            out << ", ";
        }
        out << fp32.sample_top5[i];
    }
    out << "]\n";
    out << "  },\n";
    out << "  \"int8\": {\n";
    out << "    \"label\": \"" << int8.label << "\",\n";
    out << "    \"path\": \"" << int8.model_path << "\",\n";
    out << "    \"size_mb\": " << int8.size_mb << ",\n";
    out << "    \"latency_ms\": " << int8.latency_ms << ",\n";
    out << "    \"sample_top5\": [";
    for (std::size_t i = 0; i < int8.sample_top5.size(); ++i) {
        if (i > 0) {
            out << ", ";
        }
        out << int8.sample_top5[i];
    }
    out << "]\n";
    out << "  },\n";
    out << "  \"size_reduction_x\": " << reduction << "\n";
    out << "}\n";
    return true;
}

}  // namespace edge

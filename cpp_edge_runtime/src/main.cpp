#include <iostream>
#include <string>

#include "edge/benchmark.hpp"
#include "edge/inference_engine.hpp"
#include "edge/model_config.hpp"
#include "edge/preprocess.hpp"

namespace {

void PrintUsage(const char* program) {
    std::cout
        << "Usage: " << program << " [options] [model.onnx]\n"
        << "Options:\n"
        << "  --model PATH       ONNX model path (default: ../models/mobilenet_v2_int8.onnx)\n"
        << "  --image PATH       Preprocess image file (JPEG/PNG/BMP)\n"
        << "  --benchmark        Benchmark FP32 and INT8 models\n"
        << "  --fp32 PATH        FP32 model for --benchmark\n"
        << "  --int8 PATH        INT8 model for --benchmark\n"
        << "  --runs N           Benchmark iterations (default: 20)\n"
        << "  --threads N        ORT intra-op threads (default: 1)\n"
        << "  --top-k N          Top-k classes to print (default: 5)\n"
        << "  --json PATH        Write benchmark JSON to PATH\n"
        << "  --help             Show this help\n";
}

}  // namespace

int main(int argc, char* argv[]) {
    std::string model_path = std::string(edge::ModelConfig::kDefaultInt8Model);
    std::string image_path;
    std::string fp32_path = std::string(edge::ModelConfig::kDefaultFp32Model);
    std::string int8_path = std::string(edge::ModelConfig::kDefaultInt8Model);
    std::string json_path;
    bool run_benchmark = false;
    int runs = edge::ModelConfig::kDefaultBenchmarkRuns;
    int threads = edge::ModelConfig::kDefaultIntraOpThreads;
    int top_k = edge::ModelConfig::kDefaultTopK;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            PrintUsage(argv[0]);
            return 0;
        }
        if (arg == "--benchmark") {
            run_benchmark = true;
            continue;
        }
        if (arg == "--model" && i + 1 < argc) {
            model_path = argv[++i];
            continue;
        }
        if (arg == "--image" && i + 1 < argc) {
            image_path = argv[++i];
            continue;
        }
        if (arg == "--fp32" && i + 1 < argc) {
            fp32_path = argv[++i];
            continue;
        }
        if (arg == "--int8" && i + 1 < argc) {
            int8_path = argv[++i];
            continue;
        }
        if (arg == "--runs" && i + 1 < argc) {
            runs = std::stoi(argv[++i]);
            continue;
        }
        if (arg == "--threads" && i + 1 < argc) {
            threads = std::stoi(argv[++i]);
            continue;
        }
        if (arg == "--top-k" && i + 1 < argc) {
            top_k = std::stoi(argv[++i]);
            continue;
        }
        if (arg == "--json" && i + 1 < argc) {
            json_path = argv[++i];
            continue;
        }
        if (!arg.empty() && arg[0] != '-') {
            model_path = arg;
            continue;
        }

        std::cerr << "Unknown argument: " << arg << "\n";
        PrintUsage(argv[0]);
        return 1;
    }

    try {
        if (run_benchmark) {
            const edge::BenchmarkResult fp32 =
                edge::BenchmarkModel(fp32_path, "FP32", runs, edge::ModelConfig::kDefaultWarmupRuns, threads);
            const edge::BenchmarkResult int8 =
                edge::BenchmarkModel(int8_path, "INT8", runs, edge::ModelConfig::kDefaultWarmupRuns, threads);

            std::cout << "--- Benchmark results ---\n";
            std::cout << fp32.label << ": size=" << fp32.size_mb << " MB, latency=" << fp32.latency_ms
                      << " ms, top5=[";
            for (std::size_t i = 0; i < fp32.sample_top5.size(); ++i) {
                if (i > 0) {
                    std::cout << ", ";
                }
                std::cout << fp32.sample_top5[i];
            }
            std::cout << "]\n";

            std::cout << int8.label << ": size=" << int8.size_mb << " MB, latency=" << int8.latency_ms
                      << " ms, top5=[";
            for (std::size_t i = 0; i < int8.sample_top5.size(); ++i) {
                if (i > 0) {
                    std::cout << ", ";
                }
                std::cout << int8.sample_top5[i];
            }
            std::cout << "]\n";

            if (int8.size_mb > 0.0) {
                std::cout << "Size reduction: " << (fp32.size_mb / int8.size_mb) << "x\n";
            }

            if (!json_path.empty()) {
                if (edge::WriteBenchmarkJson(fp32, int8, json_path)) {
                    std::cout << "Saved: " << json_path << "\n";
                } else {
                    std::cerr << "Failed to write JSON: " << json_path << "\n";
                    return 1;
                }
            }
            return 0;
        }

        edge::ChwTensor input;
        std::string input_source;
        if (!image_path.empty()) {
            input = edge::PreprocessImageFile(image_path);
            input_source = image_path;
        } else {
            input = edge::MakeSyntheticSample(42);
            input_source = "synthetic sample (seed=42)";
        }

        const edge::InferenceEngine engine(model_path, threads);
        const edge::InferenceResult result = engine.Predict(input, top_k);

        std::cout << "Model: " << model_path << "\n";
        std::cout << "Input: " << input_source << "\n";
        std::cout << "Top-" << top_k << " class indices: ";
        for (std::size_t i = 0; i < result.top_k_indices.size(); ++i) {
            if (i > 0) {
                std::cout << ", ";
            }
            std::cout << result.top_k_indices[i];
        }
        std::cout << "\n";

        if (!result.top_k_indices.empty()) {
            const int top1 = static_cast<int>(result.top_k_indices.front());
            std::cout << "Top-1 logit: " << result.logits[static_cast<std::size_t>(top1)] << "\n";
        }

        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << "\n";
        return 1;
    }
}

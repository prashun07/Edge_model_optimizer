#include <cassert>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "edge/model_config.hpp"
#include "edge/preprocess.hpp"

namespace {

std::vector<std::uint8_t> LoadBinaryFile(const std::string& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) {
        throw std::runtime_error("missing fixture: " + path);
    }
    const std::streamsize size = file.tellg();
    file.seekg(0, std::ios::beg);
    std::vector<std::uint8_t> data(static_cast<std::size_t>(size));
    file.read(reinterpret_cast<char*>(data.data()), size);
    return data;
}

std::vector<float> LoadFloatTensor(const std::string& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) {
        throw std::runtime_error("missing fixture: " + path);
    }
    const std::streamsize bytes = file.tellg();
    if (bytes % static_cast<std::streamsize>(sizeof(float)) != 0) {
        throw std::runtime_error("invalid float tensor fixture: " + path);
    }
    file.seekg(0, std::ios::beg);
    std::vector<float> data(static_cast<std::size_t>(bytes / sizeof(float)));
    file.read(reinterpret_cast<char*>(data.data()), bytes);
    return data;
}

}  // namespace

int main() {
    using edge::ModelConfig;

    bool threw = false;
    try {
        edge::PreprocessRgb(nullptr, 0, 0);
    } catch (const std::exception&) {
        threw = true;
    }
    if (!threw) {
        std::cerr << "expected invalid RGB buffer to throw\n";
        return 1;
    }

    const std::vector<std::uint8_t> rgb =
        LoadBinaryFile("tests/fixtures/synthetic_seed42_rgb.raw");
    if (rgb.size() != static_cast<std::size_t>(224 * 224 * 3)) {
        std::cerr << "unexpected RGB fixture size\n";
        return 1;
    }

    const edge::ChwTensor chw = edge::PreprocessRgb(rgb.data(), 224, 224);
    if (chw.size() != ModelConfig::InputElementCount()) {
        std::cerr << "unexpected CHW tensor size\n";
        return 1;
    }

    const std::vector<float> golden =
        LoadFloatTensor("tests/fixtures/synthetic_seed42_chw.bin");
    if (golden.size() != chw.size()) {
        std::cerr << "golden tensor size mismatch\n";
        return 1;
    }

    float max_abs_diff = 0.0f;
    std::size_t max_index = 0;
    for (std::size_t i = 0; i < chw.size(); ++i) {
        const float diff = std::fabs(chw[i] - golden[i]);
        if (diff > max_abs_diff) {
            max_abs_diff = diff;
            max_index = i;
        }
    }

    constexpr float kMaxAbsDiffTolerance = 0.02f;
    if (max_abs_diff > kMaxAbsDiffTolerance) {
        std::cerr << "max abs diff " << max_abs_diff << " at index " << max_index
                  << " (tolerance " << kMaxAbsDiffTolerance << ")\n";
        std::cerr << "  cpp=" << chw[max_index] << " python=" << golden[max_index] << "\n";
        return 1;
    }

    std::cout << "test_preprocess: PASS (max_abs_diff=" << max_abs_diff << ")\n";
    return 0;
}

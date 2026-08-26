#pragma once

#include <array>
#include <cstddef>
#include <string_view>

namespace edge {

struct ModelConfig {
    static constexpr std::string_view kInputName = "input";
    static constexpr std::string_view kOutputName = "output";

    static constexpr int kBatch = 1;
    static constexpr int kChannels = 3;
    static constexpr int kHeight = 224;
    static constexpr int kWidth = 224;
    static constexpr int kNumClasses = 1000;

    static constexpr int kResizeShortEdge = 256;
    static constexpr int kCropSize = 224;

    static constexpr std::array<float, 3> kImageNetMean = {0.485f, 0.456f, 0.406f};
    static constexpr std::array<float, 3> kImageNetStd = {0.229f, 0.224f, 0.225f};

    static constexpr int kDefaultWarmupRuns = 3;
    static constexpr int kDefaultBenchmarkRuns = 20;
    static constexpr int kDefaultTopK = 5;
    static constexpr int kDefaultIntraOpThreads = 1;

    static constexpr std::string_view kDefaultInt8Model = "../models/mobilenet_v2_int8.onnx";
    static constexpr std::string_view kDefaultFp32Model = "../models/mobilenet_v2_fp32.onnx";

    static constexpr std::size_t InputElementCount() {
        return static_cast<std::size_t>(kBatch * kChannels * kHeight * kWidth);
    }
};

}  // namespace edge

#include "edge/preprocess.hpp"

#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>
#include <vector>

#include "edge/model_config.hpp"

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

namespace edge {
namespace {

struct RgbImage {
    std::vector<std::uint8_t> pixels;
    int width = 0;
    int height = 0;
};

float BilinearSample(
    const std::vector<std::uint8_t>& src,
    int src_w,
    int src_h,
    float x,
    float y,
    int channel) {
    const int x0 = static_cast<int>(std::floor(x));
    const int y0 = static_cast<int>(std::floor(y));
    const int x1 = std::min(x0 + 1, src_w - 1);
    const int y1 = std::min(y0 + 1, src_h - 1);
    const float dx = x - static_cast<float>(x0);
    const float dy = y - static_cast<float>(y0);

    auto sample = [&](int sx, int sy) -> float {
        return static_cast<float>(src[(sy * src_w + sx) * 3 + channel]);
    };

    const float top = sample(x0, y0) * (1.0f - dx) + sample(x1, y0) * dx;
    const float bottom = sample(x0, y1) * (1.0f - dx) + sample(x1, y1) * dx;
    return top * (1.0f - dy) + bottom * dy;
}

RgbImage ResizeSmallerEdge(const RgbImage& src, int target_smaller_edge) {
    int new_w = 0;
    int new_h = 0;
    if (src.width < src.height) {
        new_w = target_smaller_edge;
        new_h = static_cast<int>(static_cast<float>(target_smaller_edge) * src.height / src.width);
    } else {
        new_h = target_smaller_edge;
        new_w = static_cast<int>(static_cast<float>(target_smaller_edge) * src.width / src.height);
    }

    new_w = std::max(new_w, 1);
    new_h = std::max(new_h, 1);

    RgbImage dst;
    dst.width = new_w;
    dst.height = new_h;
    dst.pixels.resize(static_cast<std::size_t>(new_w * new_h * 3));

    for (int y = 0; y < new_h; ++y) {
        const float src_y = (static_cast<float>(y) + 0.5f) * src.height / new_h - 0.5f;
        for (int x = 0; x < new_w; ++x) {
            const float src_x = (static_cast<float>(x) + 0.5f) * src.width / new_w - 0.5f;
            for (int c = 0; c < 3; ++c) {
                dst.pixels[(y * new_w + x) * 3 + c] = static_cast<std::uint8_t>(std::lround(BilinearSample(
                    src.pixels,
                    src.width,
                    src.height,
                    std::clamp(src_x, 0.0f, static_cast<float>(src.width - 1)),
                    std::clamp(src_y, 0.0f, static_cast<float>(src.height - 1)),
                    c)));
            }
        }
    }

    return dst;
}

RgbImage CenterCrop(const RgbImage& src, int crop_size) {
    if (src.width < crop_size || src.height < crop_size) {
        throw std::runtime_error("center crop size exceeds image dimensions");
    }

    const int left = (src.width - crop_size) / 2;
    const int top = (src.height - crop_size) / 2;

    RgbImage dst;
    dst.width = crop_size;
    dst.height = crop_size;
    dst.pixels.resize(static_cast<std::size_t>(crop_size * crop_size * 3));

    for (int y = 0; y < crop_size; ++y) {
        for (int x = 0; x < crop_size; ++x) {
            const int src_x = left + x;
            const int src_y = top + y;
            const std::size_t dst_idx = static_cast<std::size_t>((y * crop_size + x) * 3);
            const std::size_t src_idx = static_cast<std::size_t>((src_y * src.width + src_x) * 3);
            dst.pixels[dst_idx] = src.pixels[src_idx];
            dst.pixels[dst_idx + 1] = src.pixels[src_idx + 1];
            dst.pixels[dst_idx + 2] = src.pixels[src_idx + 2];
        }
    }

    return dst;
}

ChwTensor RgbToNormalizedChw(const RgbImage& image) {
    if (image.width != ModelConfig::kWidth || image.height != ModelConfig::kHeight) {
        throw std::runtime_error("expected 224x224 image after preprocessing");
    }

    ChwTensor tensor(ModelConfig::InputElementCount());
    const int plane = ModelConfig::kWidth * ModelConfig::kHeight;

    for (int y = 0; y < ModelConfig::kHeight; ++y) {
        for (int x = 0; x < ModelConfig::kWidth; ++x) {
            const std::size_t rgb_idx = static_cast<std::size_t>((y * ModelConfig::kWidth + x) * 3);
            for (int c = 0; c < ModelConfig::kChannels; ++c) {
                const float pixel = static_cast<float>(image.pixels[rgb_idx + c]) / 255.0f;
                tensor[static_cast<std::size_t>(c * plane + y * ModelConfig::kWidth + x)] =
                    (pixel - ModelConfig::kImageNetMean[static_cast<std::size_t>(c)]) /
                    ModelConfig::kImageNetStd[static_cast<std::size_t>(c)];
            }
        }
    }

    return tensor;
}

RgbImage MakeSyntheticRgb(unsigned seed) {
    RgbImage image;
    image.width = ModelConfig::kWidth;
    image.height = ModelConfig::kHeight;
    image.pixels.resize(static_cast<std::size_t>(image.width * image.height * 3));

    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> dist(0, 255);
    for (auto& value : image.pixels) {
        value = static_cast<std::uint8_t>(dist(rng));
    }
    return image;
}

ChwTensor PreprocessRgbImage(const RgbImage& rgb) {
    const RgbImage resized = ResizeSmallerEdge(rgb, ModelConfig::kResizeShortEdge);
    const RgbImage cropped = CenterCrop(resized, ModelConfig::kCropSize);
    return RgbToNormalizedChw(cropped);
}

}  // namespace

ChwTensor PreprocessRgb(const std::uint8_t* rgb, int width, int height) {
    if (rgb == nullptr || width <= 0 || height <= 0) {
        throw std::invalid_argument("invalid RGB buffer");
    }

    RgbImage image;
    image.width = width;
    image.height = height;
    image.pixels.assign(rgb, rgb + static_cast<std::size_t>(width * height * 3));
    return PreprocessRgbImage(image);
}

ChwTensor PreprocessImageFile(const std::string& path) {
    int width = 0;
    int height = 0;
    int channels = 0;
    std::uint8_t* data = stbi_load(path.c_str(), &width, &height, &channels, 3);
    if (data == nullptr) {
        throw std::runtime_error("failed to load image: " + path);
    }

    RgbImage image;
    image.width = width;
    image.height = height;
    image.pixels.assign(data, data + static_cast<std::size_t>(width * height * 3));
    stbi_image_free(data);

    return PreprocessRgbImage(image);
}

ChwTensor MakeSyntheticSample(unsigned seed) {
    return PreprocessRgbImage(MakeSyntheticRgb(seed));
}

}  // namespace edge

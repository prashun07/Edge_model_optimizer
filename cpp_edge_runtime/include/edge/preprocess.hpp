#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace edge {

// CHW float32 tensor matching src/preprocess.py (ImageNet normalization).
using ChwTensor = std::vector<float>;

// Resize (smaller edge -> 256), center-crop 224, normalize. Input is row-major RGB.
ChwTensor PreprocessRgb(const std::uint8_t* rgb, int width, int height);

// Load an image file (JPEG/PNG/BMP) and run the same preprocessing pipeline.
ChwTensor PreprocessImageFile(const std::string& path);

// Deterministic synthetic RGB image (seeded) through the full preprocess pipeline.
ChwTensor MakeSyntheticSample(unsigned seed = 42);

}  // namespace edge

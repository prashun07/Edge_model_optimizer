#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace edge {

struct InferenceResult {
    std::vector<float> logits;
    std::vector<int64_t> top_k_indices;
};

// Thin ONNX Runtime wrapper for edge deployment.
class InferenceEngine {
public:
    explicit InferenceEngine(const std::string& model_path, int intra_op_threads = 1);
    ~InferenceEngine();

    InferenceEngine(const InferenceEngine&) = delete;
    InferenceEngine& operator=(const InferenceEngine&) = delete;

    InferenceResult Predict(const std::vector<float>& chw_input, int top_k = 5) const;
    InferenceResult PredictNchw(const std::vector<float>& nchw_input, int top_k = 5) const;

    const std::string& model_path() const { return model_path_; }

private:
    std::string model_path_;
    struct OrtState;
    OrtState* state_;
};

std::vector<int64_t> TopKIndices(const std::vector<float>& logits, int top_k);

}  // namespace edge

#include "edge/inference_engine.hpp"

#include <algorithm>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <vector>

#include <onnxruntime_cxx_api.h>

#include "edge/model_config.hpp"

namespace edge {

struct InferenceEngine::OrtState {
    Ort::Env env;
    Ort::SessionOptions session_options;
    std::unique_ptr<Ort::Session> session;
    Ort::AllocatorWithDefaultOptions allocator;
    std::string input_name;
    std::string output_name;

    OrtState(const std::string& model_path, int intra_op_threads)
        : env(ORT_LOGGING_LEVEL_WARNING, "edge_infer"), session_options() {
        session_options.SetIntraOpNumThreads(intra_op_threads);
        session = std::make_unique<Ort::Session>(env, model_path.c_str(), session_options);

        const Ort::AllocatedStringPtr input_name_alloc = session->GetInputNameAllocated(0, allocator);
        const Ort::AllocatedStringPtr output_name_alloc = session->GetOutputNameAllocated(0, allocator);
        input_name = input_name_alloc.get();
        output_name = output_name_alloc.get();
    }
};

InferenceEngine::InferenceEngine(const std::string& model_path, int intra_op_threads)
    : model_path_(model_path), state_(new OrtState(model_path, intra_op_threads)) {}

InferenceEngine::~InferenceEngine() {
    delete state_;
}

std::vector<int64_t> TopKIndices(const std::vector<float>& logits, int top_k) {
    if (top_k <= 0 || top_k > static_cast<int>(logits.size())) {
        throw std::invalid_argument("invalid top_k");
    }

    std::vector<int> indices(logits.size());
    std::iota(indices.begin(), indices.end(), 0);
    std::partial_sort(
        indices.begin(),
        indices.begin() + top_k,
        indices.end(),
        [&](int a, int b) { return logits[static_cast<std::size_t>(a)] > logits[static_cast<std::size_t>(b)]; });

    std::vector<int64_t> top(static_cast<std::size_t>(top_k));
    for (int i = 0; i < top_k; ++i) {
        top[static_cast<std::size_t>(i)] = indices[static_cast<std::size_t>(i)];
    }
    return top;
}

InferenceResult InferenceEngine::PredictNchw(const std::vector<float>& nchw_input, int top_k) const {
    if (nchw_input.size() != ModelConfig::InputElementCount()) {
        throw std::invalid_argument("expected NCHW input with shape [1,3,224,224]");
    }

    const std::vector<int64_t> input_shape = {
        ModelConfig::kBatch,
        ModelConfig::kChannels,
        ModelConfig::kHeight,
        ModelConfig::kWidth,
    };

    auto memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::vector<float> input_copy = nchw_input;
    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        memory_info,
        input_copy.data(),
        input_copy.size(),
        input_shape.data(),
        input_shape.size());

    const char* input_names[] = {state_->input_name.c_str()};
    const char* output_names[] = {state_->output_name.c_str()};

    auto outputs = state_->session->Run(
        Ort::RunOptions{nullptr},
        input_names,
        &input_tensor,
        1,
        output_names,
        1);

    float* logits_ptr = outputs[0].GetTensorMutableData<float>();
    InferenceResult result;
    result.logits.assign(logits_ptr, logits_ptr + ModelConfig::kNumClasses);
    result.top_k_indices = TopKIndices(result.logits, top_k);
    return result;
}

InferenceResult InferenceEngine::Predict(const std::vector<float>& chw_input, int top_k) const {
    if (chw_input.size() != ModelConfig::InputElementCount()) {
        throw std::invalid_argument("expected CHW input with shape [3,224,224]");
    }

    return PredictNchw(chw_input, top_k);
}

}  // namespace edge

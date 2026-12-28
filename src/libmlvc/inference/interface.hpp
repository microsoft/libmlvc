// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#pragma once
#include "libmlvc/common/logging.hpp"
#include "libmlvc/common/macros.hpp"
#include "libmlvc/common/tensor.hpp"

#include <libmlvc/error_codes.hpp>
#include <libmlvc/expected.hpp>
#include <libmlvc/types.hpp>

#include <map>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace libmlvc {

enum struct TensorIoType { INPUT, OUTPUT };
enum struct TensorDataType { FP16, INT32, UINT8 };

// Tensor wrapper for external tensors allocated by the inference engine.
// Explicit downloading and uploading to/from device memory is not currently implemented;
// it occurs automatically when tensor is created with hostAccessible = true.
// If required, explicit upload/download methods can be implemented
class IInferenceTensor {
public:
    virtual ~IInferenceTensor() = default;
    virtual expected<std::string_view> Name() const = 0;
    virtual expected<TensorDataType> DataType() const = 0;
    virtual expected<std::span<const int>> Shape() const = 0;
    virtual expected<std::span<const int>> Strides() const = 0;
    virtual expected<std::span<std::byte>> Data() = 0;

    // Create a typed view of the tensor data
    template <typename T, int N>
    expected<Tensor<T, N>> View();
};
using InferenceTensorPtr = std::shared_ptr<IInferenceTensor>;

class IInferenceSession {
public:
    virtual ~IInferenceSession() = default;
    // Allocates a tensor for input / output with the specified name.
    // By default, the tensor will have CPU-accessible backing / copy (hostAccessible = true).
    // If hostAccessible = false is specified, the tensor may use device-only backing (e.g., GPU memory).
    virtual expected<std::span<const std::string>> GetInputNames() = 0;
    virtual expected<std::span<const std::string>> GetOutputNames() = 0;
    virtual expected<InferenceTensorPtr> CreateTensor(const TensorIoType ioType, std::string_view name,
                                                      const bool hostAccessible = true) = 0;
    // Runs inference with the specified input and output tensors.
    // Tensors must be ordered to match GetInputNames() / GetOutputNames() (positional contract).
    // Should be thread-safe.
    virtual expected<void> Run(const std::vector<InferenceTensorPtr>& inputs,
                               const std::vector<InferenceTensorPtr>& outputs) = 0;
};
using InferenceSessionPtr = std::shared_ptr<IInferenceSession>;

struct InferenceEngineInfo {
    InferenceBackend inferenceBackend{};
    ComputeUnit computeUnit{};

    // Only used when inferenceBackend == WINDOWSML (ONNX)
    OnnxExecutionProvider onnxExecutionProvider{};
    std::string windowsAppRuntimeVersion{};
    std::string windowsAppRuntimeEpVersion{};  // EP package version parsed from library_path
    std::string onnxRuntimeVersion{};
    std::string onnxRuntimeEpVersion{};
    int64_t deviceLuid{};
    std::string driverVersion{};
    std::string driverDate{};
};

class IInferenceEngine {
public:
    virtual ~IInferenceEngine() = default;
    // Creates an inference session for the model.
    // With a cacheKey, an engine that caches models (it has a model cache and a device that supports caching) loads the
    // model only from the cache, compiling it there first if it is missing and modelData is set. A cached model that
    // fails to load is never deleted or recompiled. Other engines ignore cacheKey.
    // Empty modelData requires a cached model: without a cacheKey or model caching, it is invalid_argument.
    virtual expected<InferenceSessionPtr>
    CreateSession(std::string_view name, std::span<const std::byte> modelData,
                  const std::map<std::string, std::span<const std::byte>>& weightsData, std::string_view cacheKey,
                  const std::optional<std::string>& functionName = std::nullopt) = 0;
    virtual expected<void> ValidateModelCache(std::string_view cacheKey) const = 0;
    // Compiles the model into the model cache for later CreateSession() calls with the same cacheKey.
    // Skips compilation if the model is already cached; a cached model is never replaced.
    // Returns true if the model is cached, false if the engine doesn't cache models.
    virtual expected<bool> PrepareModelCache(std::string_view name, std::span<const std::byte> modelData,
                                             const std::map<std::string, std::span<const std::byte>>& weightsData,
                                             std::string_view cacheKey) = 0;
    virtual const InferenceEngineInfo& GetInfo() const = 0;
};

// -------------------------------------------------------------------------------------------------------------------
// Helpers
// -------------------------------------------------------------------------------------------------------------------

inline size_t TensorDataTypeSize(const TensorDataType dtype)
{
    switch (dtype) {
    case TensorDataType::FP16:
        return 2;
    case TensorDataType::INT32:
        return 4;
    case TensorDataType::UINT8:
        return 1;
    }
    MLVC_ASSERT(false);
    return 0;
}

template <typename T, int N>
expected<Tensor<T, N>> IInferenceTensor::View()
{
    auto name = Name();
    if (!name) return name.error();
    auto dtype = DataType();
    if (!dtype) return dtype.error();
    auto shape = Shape();
    if (!shape) return shape.error();
    auto strides = Strides();
    if (!strides) return strides.error();
    auto data = Data();
    if (!data) return data.error();

    if (TensorDataTypeSize(dtype.value()) != sizeof(T)) {
        MLVC_LOG_ERROR("Type mismatch: %zu != %zu", TensorDataTypeSize(dtype.value()), sizeof(T));
        return make_error_code(Error::invalid_argument);
    }

    if (shape.value().size() < static_cast<size_t>(N) || strides.value().size() != shape.value().size()) {
        MLVC_LOG_ERROR("Rank mismatch: shape rank %zu, strides rank %zu, expected at least %d", shape.value().size(),
                       strides.value().size(), N);
        return make_error_code(Error::invalid_argument);
    }

    for (size_t i = 0; i < shape.value().size() - static_cast<size_t>(N); i++) {
        if (shape.value()[i] != 1) {
            MLVC_LOG_ERROR("Shape mismatch: unexpected dimension %zu (size %d)", i, shape.value()[i]);
            return make_error_code(Error::invalid_argument);
        }
    }

    std::array<int, N> tensorShape;
    std::array<int, N> tensorStrides;
    for (int i = 0; i < N; i++) {
        tensorShape[N - i - 1] = shape.value()[shape.value().size() - 1 - i];
        tensorStrides[N - i - 1] = strides.value()[strides.value().size() - 1 - i];
        if (tensorShape[N - i - 1] <= 0 || tensorStrides[N - i - 1] <= 0) {
            MLVC_LOG_ERROR("Invalid tensor dimension/stride at axis %d: shape=%d, stride=%d", N - i - 1,
                           tensorShape[N - i - 1], tensorStrides[N - i - 1]);
            return make_error_code(Error::invalid_argument);
        }
    }
    const size_t maxElements = data.value().size() / sizeof(T);
    const size_t leadingDim = static_cast<size_t>(tensorShape[0]);
    const size_t leadingStride = static_cast<size_t>(tensorStrides[0]);
    if (leadingDim > maxElements / leadingStride) {
        MLVC_LOG_ERROR("Tensor view exceeds backing buffer: %zu * %zu > %zu elements", leadingDim, leadingStride,
                       maxElements);
        return make_error_code(Error::invalid_argument);
    }
    const size_t tensorSize = leadingDim * leadingStride;
    const std::span<T> tensorData{ reinterpret_cast<T*>(data.value().data()), tensorSize };
    return Tensor<T, N>{ tensorShape, tensorStrides, tensorData, name.value() };
}

}  // namespace libmlvc

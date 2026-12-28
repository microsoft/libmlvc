// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#import "libmlvc/common/logging.hpp"
#import "libmlvc/common/tar.hpp"
#import "libmlvc/common/utils.hpp"
#import "libmlvc/inference/coreml/factory.hpp"
#import "libmlvc/inference/interface.hpp"
#import "libmlvc/inference/model_cache.hpp"

#import <libmlvc/error_codes.hpp>
#import <libmlvc/platform_info.hpp>

#import <CoreML/CoreML.h>
#import <CoreVideo/CVPixelBuffer.h>
#import <Foundation/Foundation.h>
#import <sys/sysctl.h>

#import <cstdio>
#import <map>
#import <mutex>
#import <string>
#import <vector>

namespace libmlvc {

namespace {

inline NSString* ToNSString(std::string_view sv)
{
    return [[[NSString alloc] initWithBytes:sv.data() length:sv.length() encoding:NSUTF8StringEncoding] autorelease];
}

bool IsSafeTarRelativePath(std::string_view path)
{
    if (path.empty()) return false;
    if (path.front() == '/' || path.front() == '\\') return false;

    size_t segmentStart = 0;
    while (segmentStart <= path.size()) {
        size_t segmentEnd = path.find_first_of("/\\", segmentStart);
        if (segmentEnd == std::string_view::npos) segmentEnd = path.size();
        auto segment = path.substr(segmentStart, segmentEnd - segmentStart);

        if (segment.empty() || segment == "." || segment == "..") return false;

        segmentStart = segmentEnd + 1;
        if (segmentEnd == path.size()) break;
    }

    return true;
}

expected<NSString*> BuildSafePackageFilePath(NSString* pkgPath, std::string_view tarEntryPath)
{
    if (!IsSafeTarRelativePath(tarEntryPath)) {
        MLVC_LOG_ERROR("Unsafe TAR path: %s", std::string(tarEntryPath).c_str());
        return make_error_code(Error::io_error);
    }

    NSString* relPath = ToNSString(tarEntryPath);
    if (!relPath) {
        MLVC_LOG_ERROR("Failed to decode TAR path as UTF-8");
        return make_error_code(Error::io_error);
    }

    NSString* base = [pkgPath stringByStandardizingPath];
    NSString* candidate = [[pkgPath stringByAppendingPathComponent:relPath] stringByStandardizingPath];
    if (![candidate hasPrefix:base]
        || ([candidate length] > [base length] && [candidate characterAtIndex:[base length]] != '/')) {
        MLVC_LOG_ERROR("TAR path escapes package root: %s", std::string(tarEntryPath).c_str());
        return make_error_code(Error::io_error);
    }

    return candidate;
}

MLComputeUnits ToMLComputeUnits(ComputeUnit unit)
{
    switch (unit) {
    case ComputeUnit::CPU:
        return MLComputeUnitsCPUOnly;
    case ComputeUnit::GPU:
        return MLComputeUnitsCPUAndGPU;
    case ComputeUnit::NPU:
        return MLComputeUnitsCPUAndNeuralEngine;
    case ComputeUnit::AUTO:
        return MLComputeUnitsAll;
    }
}

MLMultiArrayDataType ToMLDataType(TensorDataType dtype)
{
    switch (dtype) {
    case TensorDataType::FP16:
        return MLMultiArrayDataTypeFloat16;
    case TensorDataType::INT32:
        return MLMultiArrayDataTypeInt32;
    case TensorDataType::UINT8:
        MLVC_LOG_ERROR("CoreML backend does not support UINT8 MLMultiArray");
        break;
    }
    MLVC_ASSERT(false);
    return MLMultiArrayDataTypeFloat16;
}

expected<TensorDataType> FromMLDataType(MLMultiArrayDataType dtype)
{
    switch (dtype) {
    case MLMultiArrayDataTypeFloat16:
        return TensorDataType::FP16;
    case MLMultiArrayDataTypeInt32:
        return TensorDataType::INT32;
    default:
        MLVC_LOG_ERROR("Unsupported MLMultiArray data type: %ld", static_cast<long>(dtype));
        return make_error_code(Error::model_init_error);
    }
}

expected<std::pair<TensorDataType, std::vector<int>>> ExtractTensorInfo(MLFeatureDescription* desc)
{
    if (desc.type == MLFeatureTypeImage) {
        MLImageConstraint* constraint = desc.imageConstraint;
        if (!constraint) {
            MLVC_LOG_ERROR("No imageConstraint for feature");
            return make_error_code(Error::model_init_error);
        }
        if (constraint.pixelFormatType != kCVPixelFormatType_OneComponent8) {
            MLVC_LOG_ERROR("Unsupported image pixel format: %u", static_cast<unsigned>(constraint.pixelFormatType));
            return make_error_code(Error::model_init_error);
        }
        std::vector<int> shape = {
            1,
            1,
            static_cast<int>(constraint.pixelsHigh),
            static_cast<int>(constraint.pixelsWide),
        };
        return std::make_pair(TensorDataType::UINT8, std::move(shape));
    }
    if (desc.type != MLFeatureTypeMultiArray) {
        MLVC_LOG_ERROR("Unsupported feature type: %ld", static_cast<long>(desc.type));
        return make_error_code(Error::model_init_error);
    }
    MLMultiArrayConstraint* constraint = desc.multiArrayConstraint;
    if (!constraint) {
        MLVC_LOG_ERROR("No multiArrayConstraint for feature");
        return make_error_code(Error::model_init_error);
    }
    auto dtype = FromMLDataType(constraint.dataType);
    if (!dtype) return dtype.error();

    std::vector<int> shape;
    shape.reserve(constraint.shape.count);
    for (NSNumber* dim in constraint.shape)
        shape.push_back(static_cast<int>(dim.integerValue));
    return std::make_pair(dtype.value(), shape);
}

expected<CVPixelBufferRef> CreateUINT8PixelBuffer(std::span<const int> shape)
{
    if (shape.size() != 4 || shape[0] != 1 || shape[1] != 1 || shape[2] <= 0 || shape[3] <= 0) {
        MLVC_LOG_ERROR("Invalid shape for UINT8 image tensor (expected [1, 1, H, W])");
        return make_error_code(Error::model_init_error);
    }
    NSDictionary* attrs = @{(__bridge id)kCVPixelBufferIOSurfacePropertiesKey : @{}};
    CVPixelBufferRef pixelBuffer = nullptr;
    CVReturn result =
        CVPixelBufferCreate(kCFAllocatorDefault, static_cast<size_t>(shape[3]), static_cast<size_t>(shape[2]),
                            kCVPixelFormatType_OneComponent8, (__bridge CFDictionaryRef)attrs, &pixelBuffer);
    if (result != kCVReturnSuccess || !pixelBuffer) {
        MLVC_LOG_ERROR("Failed to create UINT8 CVPixelBuffer: %d", result);
        return make_error_code(Error::model_init_error);
    }
    return pixelBuffer;
}

expected<MLMultiArray*> CreateFP16MLMultiArray(NSArray<NSNumber*>* nsShape, std::span<const int> shape)
{
    size_t totalElements = 1;
    for (int dim : shape)
        totalElements *= dim;
    size_t width = shape.empty() ? 1 : shape.back();
    if (width == 0 || totalElements == 0 || totalElements % width != 0) {
        MLVC_LOG_ERROR("Invalid shape for FP16 MLMultiArray: totalElements=%zu, width=%zu", totalElements, width);
        return make_error_code(Error::model_init_error);
    }

    NSDictionary* attrs = @{(__bridge id)kCVPixelBufferIOSurfacePropertiesKey : @{}};
    CVPixelBufferRef pixelBuffer = nullptr;
    CVReturn result =
        CVPixelBufferCreate(kCFAllocatorDefault, width, totalElements / width, kCVPixelFormatType_OneComponent16Half,
                            (__bridge CFDictionaryRef)attrs, &pixelBuffer);
    if (result != kCVReturnSuccess || !pixelBuffer) {
        MLVC_LOG_ERROR("Failed to create CVPixelBuffer: %d", result);
        return make_error_code(Error::model_init_error);
    }
    MLMultiArray* mlArray = [[MLMultiArray alloc] initWithPixelBuffer:pixelBuffer shape:nsShape];
    CVPixelBufferRelease(pixelBuffer);
    if (!mlArray) {
        MLVC_LOG_ERROR("Failed to create MLMultiArray from CVPixelBuffer");
        return make_error_code(Error::model_init_error);
    }
    return mlArray;
}

std::string Fnv1a32(std::string_view s)
{
    uint32_t h = 0x811c9dc5;
    for (auto c : s) {
        h = (h ^ static_cast<uint8_t>(c)) * 0x01000193;
    }
    char buf[9];
    std::snprintf(buf, sizeof(buf), "%08x", h);
    return buf;
}

std::string GetOsBuild()
{
    char buf[256] = "";
    size_t size = sizeof(buf);
    if (::sysctlbyname("kern.osversion", buf, &size, nullptr, 0) == 0) {
        return buf;
    }
    MLVC_LOG_WARN("Failed to read the OS build");
    return {};
}

// Model compilation & caching

enum class CompiledModelOrigin { Cache, CompiledToCache, CompiledToTemp };
struct CompiledModel {
    NSURL* url;
    CompiledModelOrigin origin;
};

expected<CompiledModel> CompileModelFromData(const std::string& name, std::span<const std::byte> modelData)
{
    if (modelData.empty()) {
        MLVC_LOG_ERROR("[%s] Model data is required without a model cache", name.c_str());
        return make_error_code(Error::invalid_argument);
    }

    NSFileManager* fm = [NSFileManager defaultManager];
    NSString* tempDir = [NSTemporaryDirectory() stringByAppendingPathComponent:[[NSUUID UUID] UUIDString]];

    // Ensure temp dir is removed on all exit paths.
    struct TempDirCleanup {
        NSFileManager* fm;
        NSString* dir;
        ~TempDirCleanup() { [fm removeItemAtPath:dir error:nil]; }
    } tempDirCleanup{ fm, tempDir };

    NSError* error = nil;
    if (![fm createDirectoryAtPath:tempDir withIntermediateDirectories:YES attributes:nil error:&error]) {
        MLVC_LOG_ERROR("[%s] Failed to create temp dir: %s", name.c_str(),
                       error.localizedDescription.UTF8String ?: "unknown");
        return make_error_code(Error::io_error);
    }
    auto tarEntries = ExtractTar(modelData);
    if (!tarEntries) {
        MLVC_LOG_ERROR("[%s] Failed to extract TAR: %s", name.c_str(), tarEntries.error().message().c_str());
        return tarEntries.error();
    }
    NSString* pkgPath = [tempDir stringByAppendingPathComponent:@"model.mlpackage"];
    for (const auto& [path, data] : tarEntries.value()) {
        @autoreleasepool {
            auto safeFilePath = BuildSafePackageFilePath(pkgPath, path);
            if (!safeFilePath) {
                MLVC_LOG_ERROR("[%s] Rejected TAR entry path: %s", name.c_str(), path.c_str());
                return safeFilePath.error();
            }
            NSString* filePath = safeFilePath.value();
            if (![fm createDirectoryAtPath:[filePath stringByDeletingLastPathComponent]
                    withIntermediateDirectories:YES
                                     attributes:nil
                                          error:&error]) {
                MLVC_LOG_ERROR("[%s] Failed to create dir: %s", name.c_str(),
                               error.localizedDescription.UTF8String ?: "unknown");
                return make_error_code(Error::io_error);
            }
            if (![[NSData dataWithBytes:data.data() length:data.size()] writeToFile:filePath options:0 error:&error]) {
                MLVC_LOG_ERROR("[%s] Failed to write file: %s", name.c_str(),
                               error.localizedDescription.UTF8String ?: "unknown");
                return make_error_code(Error::io_error);
            }
        }
    }
    error = nil;
    // Core ML returns a separate temporary directory; the caller must move or delete it.
    NSURL* compiled = [MLModel compileModelAtURL:[NSURL fileURLWithPath:pkgPath] error:&error];
    if (error || !compiled) {
        MLVC_LOG_ERROR("[%s] Failed to compile: %s", name.c_str(), error.localizedDescription.UTF8String ?: "unknown");
        return make_error_code(Error::model_init_error);
    }
    return CompiledModel{ compiled, CompiledModelOrigin::CompiledToTemp };
}

expected<CompiledModel> GetOrCompileModel(const std::string& name, std::span<const std::byte> modelData,
                                          const ModelCache* cache, std::string_view cacheKey)
{
    if (!cache || cacheKey.empty()) {
        MLVC_LOG_INFO("[%s] Model caching disabled, compiling to temp directory", name.c_str());
        return CompileModelFromData(name, modelData);
    }

    // Core ML compiles into a temp directory, from which the model moves into the staging directory
    bool compiled = false;
    const auto compile = [&](const std::filesystem::path& dir) -> expected<void> {
        auto compiledModel = CompileModelFromData(name, modelData);
        if (!compiledModel) {
            MLVC_LOG_ERROR("[%s] Cache compilation failed: %s:%d (%s)", name.c_str(),
                           compiledModel.error().category().name(), compiledModel.error().value(),
                           compiledModel.error().message().c_str());
            return make_error_code(Error::model_compile_error);
        }
        NSFileManager* fm = [NSFileManager defaultManager];
        NSURL* destURL = [NSURL fileURLWithPath:ToNSString((dir / "model.mlmodelc").string())];
        NSError* error = nil;
        if (![fm moveItemAtURL:compiledModel->url toURL:destURL error:&error]) {
            MLVC_LOG_ERROR("[%s] Failed to move compiled model to cache: %s:%ld (%s)", name.c_str(),
                           error.domain.UTF8String ?: "unknown", static_cast<long>(error.code),
                           error.localizedDescription.UTF8String ?: "unknown");
            [fm removeItemAtURL:compiledModel->url error:nil];
            return make_error_code(Error::model_cache_error);
        }
        compiled = true;
        return {};
    };
    auto entryDir = modelData.empty() ? cache->Get(cacheKey) : cache->GetOrCreate(cacheKey, compile);
    if (!entryDir) {
        MLVC_LOG_ERROR("[%s] No usable compiled model '%s' in the model cache", name.c_str(),
                       std::string(cacheKey).c_str());
        return entryDir.error();
    }
    NSURL* url = [NSURL fileURLWithPath:ToNSString((entryDir.value() / "model.mlmodelc").string())];
    return CompiledModel{ url, compiled ? CompiledModelOrigin::CompiledToCache : CompiledModelOrigin::Cache };
}

expected<MLModel*> LoadModel(const std::string& name, NSURL* compiledModelUrl, const CoreMlEngineParams& params,
                             const std::optional<std::string>& functionName)
{
    @autoreleasepool {
        MLModelConfiguration* config = [[[MLModelConfiguration alloc] init] autorelease];
        config.computeUnits = ToMLComputeUnits(params.computeUnit);
        if (@available(macOS 15.0, iOS 18.0, *)) {
            config.optimizationHints.specializationStrategy = MLSpecializationStrategyFastPrediction;
            config.optimizationHints.reshapeFrequency = MLReshapeFrequencyHintInfrequent;
            if (functionName) [config setFunctionName:ToNSString(*functionName)];
        }
        NSError* error = nil;
        MLModel* model = [MLModel modelWithContentsOfURL:compiledModelUrl configuration:config error:&error];
        if (error || !model) {
            MLVC_LOG_ERROR("[%s] Failed to load model: %s", name.c_str(),
                           error.localizedDescription.UTF8String ?: "unknown");
            return make_error_code(Error::model_init_error);
        }
        // The returned model must outlive this autorelease pool.
        return [model retain];
    }
}

expected<std::vector<std::string>> GetFunctionNames(const std::string& name, NSURL* compiledModelUrl)
{
    if (@available(macOS 15.0, iOS 18.0, *)) {
        @autoreleasepool {
            NSError* error = nil;
            MLModelAsset* asset = [MLModelAsset modelAssetWithURL:compiledModelUrl error:&error];
            if (error || !asset) {
                MLVC_LOG_ERROR("[%s] Failed to open the compiled model: %s", name.c_str(),
                               error.localizedDescription.UTF8String ?: "unknown");
                return make_error_code(Error::model_init_error);
            }
            // Outlives a timeout, as the handler may still run
            struct Result {
                std::vector<std::string> names;
                std::optional<std::string> error;
            };
            auto result = std::make_shared<Result>();
            dispatch_semaphore_t done = dispatch_semaphore_create(0);
            [asset functionNamesWithCompletionHandler:^(NSArray<NSString*>* functionNames, NSError* listError) {
              if (listError || !functionNames) {
                  result->error = listError.localizedDescription.UTF8String ?: "unknown";
              } else {
                  for (NSString* functionName in functionNames)
                      result->names.emplace_back(functionName.UTF8String);
              }
              dispatch_semaphore_signal(done);
            }];
            constexpr int64_t kTimeoutSeconds = 60;
            const bool timedOut =
                dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, kTimeoutSeconds * NSEC_PER_SEC)) != 0;
            dispatch_release(done);
            if (timedOut || result->error) {
                MLVC_LOG_ERROR("[%s] Failed to list the model functions: %s", name.c_str(),
                               timedOut ? "timed out" : result->error->c_str());
                return make_error_code(Error::model_init_error);
            }
            return std::move(result->names);
        }
    }
    return std::vector<std::string>{};
}

expected<void> SpecializeModel(const std::string& name, NSURL* compiledModelUrl, const CoreMlEngineParams& params)
{
    auto functionNames = GetFunctionNames(name, compiledModelUrl);
    if (!functionNames) return functionNames.error();
    std::vector<std::optional<std::string>> functions(functionNames->begin(), functionNames->end());
    if (functions.empty()) functions.emplace_back();

    ManualOpTimer timer;
    for (const auto& functionName : functions) {
        auto model = LoadModel(name, compiledModelUrl, params, functionName);
        if (!model) return model.error();
        [model.value() release];
    }
    MLVC_LOG_INFO("[%s] Specialized %zu functions for the device in %.0f ms", name.c_str(), functions.size(), timer.Stop());
    return {};
}

}  // namespace

class CoreMlInferenceTensor : public IInferenceTensor {
public:
    static expected<std::shared_ptr<CoreMlInferenceTensor>> Create(std::string_view name, TensorDataType dataType,
                                                                   std::span<const int> shape)
    {
        auto tensor = std::shared_ptr<CoreMlInferenceTensor>(new CoreMlInferenceTensor(name));
        if (auto ret = tensor->Initialize(dataType, shape); !ret) return ret.error();
        return tensor;
    }

    CoreMlInferenceTensor(const CoreMlInferenceTensor&) = delete;
    CoreMlInferenceTensor& operator=(const CoreMlInferenceTensor&) = delete;

    ~CoreMlInferenceTensor() override
    {
        @autoreleasepool {
            if (m_pixelBuffer) {
                UnlockPixelBuffer();
                CVPixelBufferRelease(m_pixelBuffer);
                m_pixelBuffer = nullptr;
            }
            [m_mlMultiArray release];
            m_mlMultiArray = nil;
        }
    }
    expected<std::string_view> Name() const override { return m_name; }
    expected<TensorDataType> DataType() const override { return m_dataType; }
    expected<std::span<const int>> Shape() const override { return std::span<const int>(m_shape); }
    expected<std::span<const int>> Strides() const override { return std::span<const int>(m_strides); }
    expected<std::span<std::byte>> Data() override
    {
        if (m_pixelBuffer) {
            if (!m_isPixelBufferLocked || !m_baseAddress) {
                MLVC_LOG_ERROR("UINT8 CVPixelBuffer is not locked for CPU access");
                return make_error_code(Error::model_inference_error);
            }
            return std::span<std::byte>(reinterpret_cast<std::byte*>(m_baseAddress), m_dataSize);
        }
        return std::span<std::byte>(reinterpret_cast<std::byte*>(m_mlMultiArray.dataPointer), m_dataSize);
    }
    std::string_view GetName() const { return m_name; }
    MLMultiArray* GetMLMultiArray() const { return m_mlMultiArray; }
    CVPixelBufferRef GetPixelBuffer() const { return m_pixelBuffer; }

    expected<void> LockPixelBuffer()
    {
        if (!m_pixelBuffer || m_isPixelBufferLocked) {
            return {};
        }
        const CVReturn status = CVPixelBufferLockBaseAddress(m_pixelBuffer, 0);
        if (status != kCVReturnSuccess) {
            MLVC_LOG_ERROR("Failed to lock UINT8 CVPixelBuffer base address: %d", static_cast<int>(status));
            return make_error_code(Error::model_inference_error);
        }
        m_isPixelBufferLocked = true;
        if (CVPixelBufferGetBaseAddress(m_pixelBuffer) != m_baseAddress) {
            MLVC_LOG_ERROR("UINT8 CVPixelBuffer base address changed after relock");
            return make_error_code(Error::model_inference_error);
        }
        return {};
    }

    void UnlockPixelBuffer()
    {
        if (m_pixelBuffer && m_isPixelBufferLocked) {
            const CVReturn status = CVPixelBufferUnlockBaseAddress(m_pixelBuffer, 0);
            if (status != kCVReturnSuccess) {
                MLVC_LOG_ERROR("Failed to unlock UINT8 CVPixelBuffer base address: %d", static_cast<int>(status));
                return;
            }
            m_isPixelBufferLocked = false;
        }
    }

private:
    explicit CoreMlInferenceTensor(std::string_view name) : m_name(name) {}

    expected<void> Initialize(TensorDataType dataType, std::span<const int> shape)
    {
        @autoreleasepool {
            if (dataType == TensorDataType::UINT8) {
                auto result = CreateUINT8PixelBuffer(shape);
                if (!result) {
                    return result.error();
                }
                m_pixelBuffer = result.value();
                if (CVPixelBufferLockBaseAddress(m_pixelBuffer, 0) != kCVReturnSuccess) {
                    MLVC_LOG_ERROR("Failed to lock UINT8 CVPixelBuffer base address");
                    CVPixelBufferRelease(m_pixelBuffer);
                    m_pixelBuffer = nullptr;
                    return make_error_code(Error::model_init_error);
                }
                m_baseAddress = CVPixelBufferGetBaseAddress(m_pixelBuffer);
                if (!m_baseAddress) {
                    MLVC_LOG_ERROR("UINT8 CVPixelBuffer returned null base address");
                    CVPixelBufferUnlockBaseAddress(m_pixelBuffer, 0);
                    CVPixelBufferRelease(m_pixelBuffer);
                    m_pixelBuffer = nullptr;
                    return make_error_code(Error::model_init_error);
                }
                m_isPixelBufferLocked = true;
                const size_t height = static_cast<size_t>(shape[2]);
                const size_t bytesPerRow = CVPixelBufferGetBytesPerRow(m_pixelBuffer);
                m_dataType = dataType;
                m_shape.assign(shape.begin(), shape.end());
                m_strides = {
                    static_cast<int>(height * bytesPerRow),
                    static_cast<int>(height * bytesPerRow),
                    static_cast<int>(bytesPerRow),
                    1,
                };
                m_dataSize = height * bytesPerRow;
                return {};
            }

            NSMutableArray<NSNumber*>* nsShape = [NSMutableArray arrayWithCapacity:shape.size()];
            for (int dim : shape)
                [nsShape addObject:@(dim)];

            if (dataType == TensorDataType::FP16) {
                auto result = CreateFP16MLMultiArray(nsShape, shape);
                if (!result) return result.error();
                m_mlMultiArray = result.value();
            } else {
                NSError* error = nil;
                m_mlMultiArray = [[MLMultiArray alloc] initWithShape:nsShape
                                                            dataType:ToMLDataType(dataType)
                                                               error:&error];
                if (error || !m_mlMultiArray) {
                    MLVC_LOG_ERROR("Failed to create MLMultiArray: %s", error.localizedDescription.UTF8String ?: "unknown");
                    return make_error_code(Error::model_init_error);
                }
            }
            m_dataType = dataType;
            m_shape.assign(shape.begin(), shape.end());
            m_strides.reserve(m_mlMultiArray.strides.count);
            for (NSNumber* s in m_mlMultiArray.strides)
                m_strides.push_back(s.intValue);
            if (!m_shape.empty() && !m_strides.empty()) {
                m_dataSize = static_cast<size_t>(m_shape[0]) * m_strides[0] * TensorDataTypeSize(dataType);
            } else {
                m_dataSize = TensorDataTypeSize(dataType);
                for (NSNumber* dim in m_mlMultiArray.shape)
                    m_dataSize *= dim.unsignedIntegerValue;
            }
        }
        return {};
    }

    std::string m_name;
    MLMultiArray* m_mlMultiArray = nil;
    CVPixelBufferRef m_pixelBuffer = nullptr;
    void* m_baseAddress = nullptr;
    bool m_isPixelBufferLocked = false;
    TensorDataType m_dataType = TensorDataType::FP16;
    std::vector<int> m_shape, m_strides;
    size_t m_dataSize = 0;
};

class CoreMlInferenceSession : public IInferenceSession {
public:
    static expected<std::shared_ptr<CoreMlInferenceSession>> Create(std::string_view name,
                                                                    const CompiledModel& compiledModel,
                                                                    const CoreMlEngineParams& params,
                                                                    const std::optional<std::string>& functionName)
    {
        auto session = std::shared_ptr<CoreMlInferenceSession>(new CoreMlInferenceSession(name));
        if (auto ret = session->Initialize(compiledModel, params, functionName); !ret) return ret.error();
        return session;
    }

    ~CoreMlInferenceSession() override
    {
        @autoreleasepool {
            [m_predictionOptions release];
            m_predictionOptions = nil;
            [m_model release];
            m_model = nil;
            if (m_compiledModelIsTemp && m_compiledModelUrl) {
                [[NSFileManager defaultManager] removeItemAtURL:m_compiledModelUrl error:nil];
            }
            [m_compiledModelUrl release];
            m_compiledModelUrl = nil;
        }
    }

    expected<std::span<const std::string>> GetInputNames() override
    {
        return std::span<const std::string>(m_inputNames);
    }
    expected<std::span<const std::string>> GetOutputNames() override
    {
        return std::span<const std::string>(m_outputNames);
    }

    expected<InferenceTensorPtr> CreateTensor(TensorIoType ioType, std::string_view name,
                                              [[maybe_unused]] bool hostAccessible) override
    {
        const auto& infoMap = (ioType == TensorIoType::INPUT) ? m_inputInfo : m_outputInfo;
        auto it = infoMap.find(std::string(name));
        if (it == infoMap.end()) {
            MLVC_LOG_ERROR("[%s] Tensor %s not found", m_name.c_str(), std::string(name).c_str());
            return make_error_code(Error::invalid_argument);
        }
        return CoreMlInferenceTensor::Create(name, it->second.dataType, it->second.shape);
    }

    expected<void> Run(const std::vector<InferenceTensorPtr>& inputs, const std::vector<InferenceTensorPtr>& outputs) override
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        if (!m_model || !m_predictionOptions) {
            MLVC_LOG_ERROR("[%s] Session not initialized", m_name.c_str());
            return make_error_code(Error::model_init_error);
        }
        if (inputs.size() != m_inputNames.size() || outputs.size() != m_outputNames.size()) {
            MLVC_LOG_ERROR("[%s] Tensor count mismatch: inputs %zu/%zu, outputs %zu/%zu", m_name.c_str(), inputs.size(),
                           m_inputNames.size(), outputs.size(), m_outputNames.size());
            return make_error_code(Error::invalid_argument);
        }
        @autoreleasepool {
            std::vector<CoreMlInferenceTensor*> unlockedBuffers;
            auto relockBuffers = ScopeExit{ [&unlockedBuffers]() noexcept {
                for (CoreMlInferenceTensor* tensor : unlockedBuffers) {
                    static_cast<void>(tensor->LockPixelBuffer());
                }
            } };

            NSMutableDictionary<NSString*, MLFeatureValue*>* inputDict = [NSMutableDictionary dictionary];
            for (size_t i = 0; i < inputs.size(); ++i) {
                if (!inputs[i]) {
                    MLVC_LOG_ERROR("[%s] Input tensor '%s' is null", m_name.c_str(), m_inputNames[i].c_str());
                    return make_error_code(Error::invalid_argument);
                }
                auto* tensor = static_cast<CoreMlInferenceTensor*>(inputs[i].get());
                if (CVPixelBufferRef pb = tensor->GetPixelBuffer()) {
                    tensor->UnlockPixelBuffer();
                    unlockedBuffers.push_back(tensor);
                    inputDict[ToNSString(m_inputNames[i])] = [MLFeatureValue featureValueWithPixelBuffer:pb];
                } else if (MLMultiArray* arr = tensor->GetMLMultiArray()) {
                    inputDict[ToNSString(m_inputNames[i])] = [MLFeatureValue featureValueWithMultiArray:arr];
                } else {
                    MLVC_LOG_ERROR("[%s] Input tensor has no MLMultiArray or CVPixelBuffer", m_name.c_str());
                    return make_error_code(Error::invalid_argument);
                }
            }
            NSError* error = nil;
            auto* inputProvider = [[[MLDictionaryFeatureProvider alloc] initWithDictionary:inputDict
                                                                                     error:&error] autorelease];
            if (error || !inputProvider) {
                MLVC_LOG_ERROR("[%s] Failed to create input provider: %s", m_name.c_str(),
                               error.localizedDescription.UTF8String ?: "unknown");
                return make_error_code(Error::model_inference_error);
            }
            NSMutableDictionary<NSString*, id>* outputBackings = [NSMutableDictionary dictionary];
            for (size_t i = 0; i < outputs.size(); ++i) {
                if (!outputs[i]) {
                    MLVC_LOG_ERROR("[%s] Output tensor '%s' is null", m_name.c_str(), m_outputNames[i].c_str());
                    return make_error_code(Error::invalid_argument);
                }
                auto* tensor = static_cast<CoreMlInferenceTensor*>(outputs[i].get());
                if (CVPixelBufferRef pb = tensor->GetPixelBuffer()) {
                    tensor->UnlockPixelBuffer();
                    unlockedBuffers.push_back(tensor);
                    outputBackings[ToNSString(m_outputNames[i])] = (__bridge id)pb;
                } else if (MLMultiArray* arr = tensor->GetMLMultiArray(); arr && arr.pixelBuffer) {
                    outputBackings[ToNSString(m_outputNames[i])] =
                        [[[MLMultiArray alloc] initWithPixelBuffer:arr.pixelBuffer shape:arr.shape] autorelease];
                } else {
                    MLVC_LOG_ERROR("[%s] Output tensor requires pixelBuffer backing", m_name.c_str());
                    return make_error_code(Error::invalid_argument);
                }
            }
            m_predictionOptions.outputBackings = outputBackings;
            auto* result = [m_model predictionFromFeatures:inputProvider options:m_predictionOptions error:&error];
            m_predictionOptions.outputBackings = [NSDictionary dictionary];
            if (error || !result) {
                MLVC_LOG_ERROR("[%s] Inference failed: %s", m_name.c_str(),
                               error.localizedDescription.UTF8String ?: "unknown");
                return make_error_code(Error::model_inference_error);
            }
            for (size_t i = 0; i < outputs.size(); ++i) {
                auto* tensor = static_cast<CoreMlInferenceTensor*>(outputs[i].get());
                CVPixelBufferRef pb = tensor->GetPixelBuffer();
                if (!pb) {
                    continue;
                }
                CVPixelBufferRef outPb = [result featureValueForName:ToNSString(m_outputNames[i])].imageBufferValue;
                if (outPb != pb) {
                    MLVC_LOG_ERROR("[%s] CoreML ignored CVPixelBuffer output backing for '%s'", m_name.c_str(),
                                   m_outputNames[i].c_str());
                    return make_error_code(Error::model_inference_error);
                }
            }
            relockBuffers.Release();
            std::error_code relockError{};
            for (CoreMlInferenceTensor* tensor : unlockedBuffers) {
                if (auto ret = tensor->LockPixelBuffer(); !ret && !relockError) {
                    relockError = ret.error();
                }
            }
            if (relockError) {
                return relockError;
            }
            return {};
        }
    }

private:
    explicit CoreMlInferenceSession(std::string_view name) : m_name(name) {}

    struct TensorInfo {
        TensorDataType dataType;
        std::vector<int> shape;
    };

    expected<void> ExtractModelMetadata()
    {
        auto extract = [](NSDictionary<NSString*, MLFeatureDescription*>* descs, std::vector<std::string>& names,
                          std::map<std::string, TensorInfo>& info) -> expected<void> {
            for (NSString* name in descs) {
                auto ti = ExtractTensorInfo(descs[name]);
                if (!ti) return ti.error();
                std::string n = name.UTF8String;
                names.push_back(n);
                info[n] = TensorInfo{ ti->first, std::move(ti->second) };
            }
            return {};
        };
        MLModelDescription* desc = m_model.modelDescription;
        if (auto r = extract(desc.inputDescriptionsByName, m_inputNames, m_inputInfo); !r) return r.error();
        if (auto r = extract(desc.outputDescriptionsByName, m_outputNames, m_outputInfo); !r) return r.error();
        return {};
    }

    expected<void> Initialize(const CompiledModel& compiledModel, const CoreMlEngineParams& params,
                              const std::optional<std::string>& functionName)
    {
        // Take ownership first, so that a temporary compiled model is deleted even if initialization fails
        m_compiledModelUrl = [compiledModel.url retain];
        m_compiledModelIsTemp = compiledModel.origin == CompiledModelOrigin::CompiledToTemp;

        @autoreleasepool {
            auto model = LoadModel(m_name, m_compiledModelUrl, params, functionName);
            if (!model) return model.error();
            m_model = model.value();
            if (auto ret = ExtractModelMetadata(); !ret) return ret.error();
            m_predictionOptions = [[MLPredictionOptions alloc] init];
            return {};
        }
    }

    // Member variables

    std::string m_name;
    std::mutex m_mutex;

    MLModel* m_model = nil;
    MLPredictionOptions* m_predictionOptions = nil;
    NSURL* m_compiledModelUrl = nil;
    bool m_compiledModelIsTemp = false;

    std::vector<std::string> m_inputNames, m_outputNames;
    std::map<std::string, TensorInfo> m_inputInfo, m_outputInfo;
};

class CoreMlInferenceEngine : public IInferenceEngine {
public:
    explicit CoreMlInferenceEngine(const CoreMlEngineParams& params)
        : m_params(params), m_info{ .inferenceBackend = InferenceBackend::COREML, .computeUnit = params.computeUnit }
    {
        const auto& platformInfo = GetPlatformInfo();
        // Core ML drops its device specialization of models on every OS update
        const auto osBuild = GetOsBuild();
        m_envHash = Fnv1a32("coreml|" + std::to_string(platformInfo.osVersion.major) + "|" + osBuild);
        MLVC_LOG_INFO("CoreML initialized: compute_unit=%s, os_ver=%d, os_build=%s, env_hash=%s",
                      ComputeUnitToString(m_info.computeUnit), platformInfo.osVersion.major, osBuild.c_str(),
                      m_envHash.c_str());
    }

    expected<InferenceSessionPtr> CreateSession(std::string_view name, std::span<const std::byte> modelData,
                                                const std::map<std::string, std::span<const std::byte>>& weightsData,
                                                std::string_view cacheKey,
                                                const std::optional<std::string>& functionName = std::nullopt) override
    {
        if (!weightsData.empty()) {
            MLVC_LOG_ERROR("CoreML engine does not support external weights");
            return make_error_code(Error::invalid_argument);
        }
        // Prefix cache key with env hash so OS upgrades invalidate compiled models
        const auto fullCacheKey = FullCacheKey(cacheKey);
        // Ensure the same model is not being compiled concurrently.
        std::lock_guard<std::mutex> lock(m_mutex);
        @autoreleasepool {
            auto compiled = GetOrCompileModel(std::string(name), modelData, m_params.modelCache.get(), fullCacheKey);
            if (!compiled) {
                return compiled.error();
            }
            auto session = CoreMlInferenceSession::Create(name, compiled.value(), m_params, functionName);
            if (!session) {
                if (compiled->origin != CompiledModelOrigin::CompiledToTemp) {
                    MLVC_LOG_ERROR("[%.*s] Cached-model session initialization failed: %s:%d (%s)",
                                   static_cast<int>(name.size()), name.data(), session.error().category().name(),
                                   session.error().value(), session.error().message().c_str());
                    return make_error_code(Error::model_cache_load_error);
                }
                return session.error();
            }
            return InferenceSessionPtr(session.value());
        }
    }

    expected<void> ValidateModelCache(std::string_view cacheKey) const override
    {
        if (!m_params.modelCache) {
            return {};
        }
        if (cacheKey.empty()) {
            MLVC_LOG_ERROR("Model cache key is required");
            return make_error_code(Error::invalid_argument);
        }
        if (auto entry = m_params.modelCache->Get(FullCacheKey(cacheKey)); !entry) {
            return entry.error();
        }
        return {};
    }

    expected<bool> PrepareModelCache(std::string_view name, std::span<const std::byte> modelData,
                                     const std::map<std::string, std::span<const std::byte>>& weightsData,
                                     std::string_view cacheKey) override
    {
        if (!weightsData.empty()) {
            MLVC_LOG_ERROR("CoreML engine does not support external weights");
            return make_error_code(Error::invalid_argument);
        }
        if (modelData.empty() || cacheKey.empty()) {
            MLVC_LOG_ERROR("[%s] Model data and cache key are required", std::string(name).c_str());
            return make_error_code(Error::invalid_argument);
        }
        if (!m_params.modelCache) {
            return false;
        }

        const auto fullCacheKey = FullCacheKey(cacheKey);
        // Ensure the same model is not being compiled concurrently.
        std::lock_guard<std::mutex> lock(m_mutex);
        @autoreleasepool {
            auto compiled = GetOrCompileModel(std::string(name), modelData, m_params.modelCache.get(), fullCacheKey);
            if (!compiled) {
                return compiled.error();
            }
            // Best effort: sessions specialize the model themselves when created
            if (compiled->origin == CompiledModelOrigin::CompiledToCache
                && !SpecializeModel(std::string(name), compiled->url, m_params)) {
                MLVC_LOG_WARN("[%s] Failed to specialize the model for the device", std::string(name).c_str());
            }
            return true;
        }
    }

    const InferenceEngineInfo& GetInfo() const override { return m_info; }

private:
    std::string FullCacheKey(std::string_view cacheKey) const
    {
        return cacheKey.empty() ? std::string{} : m_envHash + "_" + std::string(cacheKey);
    }

    const CoreMlEngineParams m_params;
    const InferenceEngineInfo m_info;
    std::string m_envHash;
    mutable std::mutex m_mutex;
};

expected<std::unique_ptr<IInferenceEngine>> MakeCoreMlEngine(const CoreMlEngineParams& params)
{
    if (@available(macOS 15.0, iOS 18.0, *)) {
        return std::make_unique<CoreMlInferenceEngine>(params);
    }
    MLVC_LOG_ERROR("CoreML engine requires macOS 15.0 or iOS 18.0");
    return make_error_code(Error::unsupported_platform_error);
}

}  // namespace libmlvc

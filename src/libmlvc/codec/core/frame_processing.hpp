// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#pragma once
#include "libmlvc/codec/core/transforms.hpp"
#include "libmlvc/common/logging.hpp"
#include "libmlvc/common/macros.hpp"
#include "libmlvc/common/tensor.hpp"
#include "libmlvc/schema/bundle.hpp"

#include <libmlvc/error_codes.hpp>
#include <libmlvc/expected.hpp>

#include <array>
#include <cstdint>
#include <cstring>
#include <span>
#include <utility>
#include <vector>

namespace libmlvc {

inline void CopyPlaneRows(std::byte* dst, const std::size_t dstStride, const std::byte* src,
                          const std::size_t srcStride, const std::size_t rowBytes, const int numRows)
{
    if (srcStride == rowBytes && dstStride == rowBytes) {
        std::memcpy(dst, src, static_cast<std::size_t>(numRows) * rowBytes);
        return;
    }
    for (int row = 0; row < numRows; ++row) {
        std::memcpy(dst + static_cast<std::size_t>(row) * dstStride, src + static_cast<std::size_t>(row) * srcStride,
                    rowBytes);
    }
}

inline expected<void> ValidateImageTensor(const ImageFormat format, const TensorLayout layout, const int width,
                                          const int height, const std::array<int, 3>& shape,
                                          const std::array<int, 3>& strides)
{
    if (format == ImageFormat::NV12) {
        if (layout != TensorLayout::NCHW || width <= 0 || height <= 0 || width % 2 != 0 || height % 2 != 0) {
            MLVC_LOG_ERROR("Unsupported nv12 image tensor: layout=%s, model size %dx%d",
                           layout == TensorLayout::NHWC ? "nhwc" : "nchw", width, height);
            return make_error_code(Error::invalid_argument);
        }
        const int nv12Height = static_cast<int>(int64_t{ height } * 3 / 2);
        const auto expectedShape = std::array{ 1, nv12Height, width };
        const bool validStrides =
            strides[2] == 1 && strides[1] >= width && strides[0] >= int64_t{ nv12Height - 1 } * strides[1] + width;
        if (shape != expectedShape || !validStrides) {
            MLVC_LOG_ERROR(
                "Unsupported nv12 nchw image tensor: shape=[%d, %d, %d], strides=[%d, %d, %d], model size %dx%d",
                shape[0], shape[1], shape[2], strides[0], strides[1], strides[2], width, height);
            return make_error_code(Error::invalid_argument);
        }
        return {};
    }
    const bool nhwc = layout == TensorLayout::NHWC;
    const auto expectedShape = nhwc ? std::array{ height, width, 3 } : std::array{ 3, height, width };
    const bool validStrides =
        nhwc ? strides[2] == 1 && strides[1] == 3 && strides[0] >= int64_t{ 3 } * width
             : strides[2] == 1 && strides[1] >= width && strides[0] >= int64_t{ height - 1 } * strides[1] + width;
    if (shape != expectedShape || !validStrides) {
        MLVC_LOG_ERROR("Unsupported %s image tensor: shape [%d, %d, %d], strides [%d, %d, %d], model size %dx%d",
                       nhwc ? "nhwc" : "nchw", shape[0], shape[1], shape[2], strides[0], strides[1], strides[2], width,
                       height);
        return make_error_code(Error::invalid_argument);
    }
    return {};
}

class InputTransformer {
public:
    struct Result {
        bool transposeFlag{ false };
        CropOffsets cropOffsets{};
    };

    explicit InputTransformer(const TensorLayout modelInputLayout) : m_modelInputLayout{ modelInputLayout } {}

    Result Transform(const Nv12FrameView& frame, const int modelWidth, const int modelHeight, Tensor<mlvc_f16_t, 3>& output)
    {
        const auto [result, alignedFrame] = PrepareInput(frame, modelWidth, modelHeight);
        const bool nhwc = m_modelInputLayout == TensorLayout::NHWC;
        // Allocate output and fill with gray padding (once per destination buffer)
        output.Create(nhwc ? std::array{ modelHeight, modelWidth, 3 } : std::array{ 3, modelHeight, modelWidth });
        if (output.Data().data() != m_initializedData) {
            output.SetValue(Fp32To16(0.5f));
            m_initializedData = output.Data().data();
        }

        if (nhwc) {
            Nv12ToYuv444Fp16Nhwc(alignedFrame, output);
        } else {
            Nv12ToYuv444Fp16Nchw(alignedFrame, output);
        }
        return result;
    }

    Result Transform(const Nv12FrameView& frame, const int modelWidth, const int modelHeight, Tensor<uint8_t, 3>& output)
    {
        MLVC_ASSERT(m_modelInputLayout == TensorLayout::NCHW);
        const auto [result, alignedFrame] = PrepareInput(frame, modelWidth, modelHeight);
        output.Create(std::array{ 1, modelHeight * 3 / 2, modelWidth });
        if (output.Data().data() != m_initializedData) {
            output.SetValue(uint8_t{ 128 });
            m_initializedData = output.Data().data();
        }

        const auto dstStride = static_cast<std::size_t>(output.Strides()[1]);
        const auto srcStride = static_cast<std::size_t>(alignedFrame.Stride());
        const auto rowBytes = static_cast<std::size_t>(alignedFrame.Width());
        auto* dstY = reinterpret_cast<std::byte*>(output.Data().data());
        std::byte* dstUv = dstY + static_cast<std::size_t>(modelHeight) * dstStride;
        CopyPlaneRows(dstY, dstStride, alignedFrame.YPlane().data(), srcStride, rowBytes, alignedFrame.Height());
        CopyPlaneRows(dstUv, dstStride, alignedFrame.UvPlane().data(), srcStride, rowBytes, alignedFrame.Height() / 2);
        return result;
    }

protected:
    const TensorLayout m_modelInputLayout;
    std::vector<std::byte> m_transposedNv12;
    const void* m_initializedData = nullptr;

    std::pair<Result, Nv12FrameView> PrepareInput(const Nv12FrameView& frame, const int modelWidth, const int modelHeight)
    {
        Result result{};
        const int width = frame.Width();
        const int height = frame.Height();
        const bool fitsNormally = width <= modelWidth && height <= modelHeight;
        const bool fitsRotated = height <= modelWidth && width <= modelHeight;
        MLVC_ASSERT(fitsNormally || fitsRotated);
        result.transposeFlag = !fitsNormally && fitsRotated;

        const int alignedWidth = result.transposeFlag ? height : width;
        const int alignedHeight = result.transposeFlag ? width : height;
        result.cropOffsets = { 0, modelWidth - alignedWidth, 0, modelHeight - alignedHeight };
        const auto alignedFrame = result.transposeFlag ? TransposeNv12(frame, m_transposedNv12) : frame;
        return { result, alignedFrame };
    }
};

class OutputTransformer {
public:
    explicit OutputTransformer(const TensorLayout modelOutputLayout) : m_modelOutputLayout{ modelOutputLayout } {}

    expected<Nv12FrameView> Transform(const Tensor<mlvc_f16_t, 3>& modelOutput, const int width, const int height,
                                      const CropOffsets& cropOffsets, const bool transposeFlag)
    {
        // Remove padding
        const auto cropped =
            CropImageView(modelOutput, cropOffsets.left, cropOffsets.right, cropOffsets.top, cropOffsets.bottom);
        const int heightAxis = m_modelOutputLayout == TensorLayout::NHWC ? 0 : 1;
        const int cropHeight = cropped.Shape()[heightAxis];
        const int cropWidth = cropped.Shape()[heightAxis + 1];
        if ((transposeFlag ? cropHeight : cropWidth) != width || (transposeFlag ? cropWidth : cropHeight) != height) {
            MLVC_LOG_ERROR("Invalid YUV444 crop size %dx%d for output %dx%d (transpose=%d)", cropWidth, cropHeight,
                           width, height, transposeFlag);
            return make_error_code(Error::invalid_argument);
        }

        // Convert YUV444 to NV12
        const auto frame = m_modelOutputLayout == TensorLayout::NHWC ? Yuv444Fp16NhwcToNv12(cropped, m_outputBuffer)
                                                                     : Yuv444Fp16NchwToNv12(cropped, m_outputBuffer);

        // Transpose if needed
        if (transposeFlag) {
            return TransposeNv12(frame, m_outputBufferTransposed);
        }
        return frame;
    }

    expected<Nv12FrameView> Transform(const Tensor<uint8_t, 3>& modelOutput, const int width, const int height,
                                      const CropOffsets& cropOffsets, const bool transposeFlag)
    {
        const int nv12Height = modelOutput.Shape()[1];
        const int modelWidth = modelOutput.Shape()[2];
        if (nv12Height <= 0 || nv12Height % 3 != 0) {
            MLVC_LOG_ERROR("Invalid NV12 output shape: [%d, %d, %d]", modelOutput.Shape()[0], modelOutput.Shape()[1],
                           modelOutput.Shape()[2]);
            return make_error_code(Error::invalid_argument);
        }
        const int modelHeight = nv12Height * 2 / 3;
        if (auto ret = ValidateImageTensor(ImageFormat::NV12, m_modelOutputLayout, modelWidth, modelHeight,
                                           modelOutput.Shape(), modelOutput.Strides());
            !ret) {
            return ret.error();
        }
        const int rowStride = modelOutput.Strides()[1];
        if (cropOffsets.left < 0 || cropOffsets.right < 0 || cropOffsets.top < 0 || cropOffsets.bottom < 0
            || cropOffsets.left % 2 != 0 || cropOffsets.top % 2 != 0) {
            MLVC_LOG_ERROR("Invalid NV12 crop offsets");
            return make_error_code(Error::invalid_argument);
        }
        const int64_t cropWidth64 = int64_t{ modelWidth } - cropOffsets.left - cropOffsets.right;
        const int64_t cropHeight64 = int64_t{ modelHeight } - cropOffsets.top - cropOffsets.bottom;
        if (cropWidth64 <= 0 || cropHeight64 <= 0 || cropWidth64 % 2 != 0 || cropHeight64 % 2 != 0
            || (transposeFlag ? cropHeight64 : cropWidth64) != width
            || (transposeFlag ? cropWidth64 : cropHeight64) != height) {
            MLVC_LOG_ERROR("Invalid NV12 crop size %lldx%lld for output %dx%d (transpose=%d)",
                           static_cast<long long>(cropWidth64), static_cast<long long>(cropHeight64), width, height,
                           transposeFlag);
            return make_error_code(Error::invalid_argument);
        }
        const int cropWidth = static_cast<int>(cropWidth64);
        const int cropHeight = static_cast<int>(cropHeight64);

        const auto* base = reinterpret_cast<const std::byte*>(modelOutput.Data().data());
        const std::byte* srcY = base + static_cast<std::size_t>(cropOffsets.top) * rowStride + cropOffsets.left;
        const std::byte* srcUv =
            base + static_cast<std::size_t>(modelHeight + cropOffsets.top / 2) * rowStride + cropOffsets.left;

        // Use a view only if already packed or if transposition will pack it.
        Nv12FrameView frame{};
        if (cropWidth == rowStride && (cropOffsets.IsEmpty() || transposeFlag)) {
            frame = Nv12FrameView{ cropWidth, cropHeight, rowStride, srcY, srcUv };
        } else {
            const auto rowBytes = static_cast<std::size_t>(cropWidth);
            m_outputBuffer.resize(rowBytes * static_cast<std::size_t>(cropHeight) * 3 / 2);
            std::byte* dstY = m_outputBuffer.data();
            std::byte* dstUv = dstY + rowBytes * static_cast<std::size_t>(cropHeight);
            CopyPlaneRows(dstY, rowBytes, srcY, static_cast<std::size_t>(rowStride), rowBytes, cropHeight);
            CopyPlaneRows(dstUv, rowBytes, srcUv, static_cast<std::size_t>(rowStride), rowBytes, cropHeight / 2);
            frame = Nv12FrameView{ cropWidth, cropHeight, m_outputBuffer };
        }

        if (transposeFlag) {
            return TransposeNv12(frame, m_outputBufferTransposed);
        }
        return frame;
    }

protected:
    const TensorLayout m_modelOutputLayout;
    std::vector<std::byte> m_outputBuffer;
    std::vector<std::byte> m_outputBufferTransposed;

    Tensor<mlvc_f16_t, 3> CropImageView(const Tensor<mlvc_f16_t, 3>& input, const int left, const int right,
                                        const int top, const int bottom) const
    {
        const int heightAxis = m_modelOutputLayout == TensorLayout::NHWC ? 0 : 1;
        const int widthAxis = heightAxis + 1;
        MLVC_ASSERT(left >= 0 && right >= 0 && top >= 0 && bottom >= 0);
        MLVC_ASSERT(input.Shape()[heightAxis] > top + bottom);
        MLVC_ASSERT(input.Shape()[widthAxis] > left + right);

        auto shape = input.Shape();
        shape[heightAxis] -= (top + bottom);
        shape[widthAxis] -= (left + right);
        const int offset = top * input.Strides()[heightAxis] + left * input.Strides()[widthAxis];
        const std::span<mlvc_f16_t> croppedData = input.Data().subspan(offset);
        return Tensor<mlvc_f16_t, 3>{ shape, input.Strides(), croppedData };
    }
};

}  // namespace libmlvc

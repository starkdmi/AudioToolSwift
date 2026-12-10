//
//  KokoroUpsamplingPoolTests.swift
//  AudioToolMLXIntegrationTests
//
//  The learned 2x upsampling in Kokoro's residual blocks against its definition
//

import XCTest
import AudioToolTestSupport
import MLX
import MLXRandom
@testable import KokoroSwift

/// Hermetic: synthetic weights, no checkpoint, no network.
///
/// `AdainResBlk1d` upsamples its residual path with the layer the reference declares as
/// `ConvTranspose1d(dim, dim, kernel_size=3, stride=2, groups=dim, padding=1,
/// output_padding=1)`. A transposed convolution has a closed form, so the block is
/// checked against that rather than against stored numbers: output frame `n` is the sum
/// of `x[i] * weight[k]` over every input frame `i` and tap `k` with
/// `i * stride - padding + k == n`, plus the bias, for `n` in `0 ..< 2L`.
///
/// What this guards is the layout, not the arithmetic. The same taps placed one frame
/// later still produce plausible audio; in the F0 predictor they produce a different
/// pitch contour.
final class KokoroUpsamplingPoolTests: MLXTestCase {

    private let prefix = "block"

    /// Every tensor an `AdainResBlk1d` with equal input and output width reads, drawn
    /// from a seeded generator, in the layout `WeightLoader` hands them over in.
    private func weights(channels: Int, styleDim: Int, upsample: Bool) -> [String: MLXArray] {
        func uniform(_ shape: [Int]) -> MLXArray {
            MLXRandom.uniform(low: -1.0, high: 1.0, shape, dtype: .float32)
        }
        var weights: [String: MLXArray] = [:]
        for conv in ["conv1", "conv2"] {
            weights["\(prefix).\(conv).weight_g"] = uniform([channels, 1, 1])
            weights["\(prefix).\(conv).weight_v"] = uniform([channels, 3, channels])
            weights["\(prefix).\(conv).bias"] = uniform([channels])
        }
        for norm in ["norm1", "norm2"] {
            weights["\(prefix).\(norm).fc.weight"] = uniform([2 * channels, styleDim])
            weights["\(prefix).\(norm).fc.bias"] = uniform([2 * channels])
        }
        if upsample {
            // Depthwise: one three-tap kernel per channel.
            weights["\(prefix).pool.weight_g"] = uniform([channels, 1, 1])
            weights["\(prefix).pool.weight_v"] = uniform([channels, 3, 1])
            weights["\(prefix).pool.bias"] = uniform([channels])
        }
        return weights
    }

    /// The transposed convolution written out, in `Double`.
    ///
    /// - Parameters:
    ///   - input: `[channel][frame]`.
    ///   - kernel: `[channel][tap]`, after weight normalisation.
    private func transposedConvolution(
        _ input: [[Double]], kernel: [[Double]], bias: [Double],
        stride: Int, padding: Int, outputPadding: Int
    ) -> [[Double]] {
        let frames = input[0].count
        let taps = kernel[0].count
        let outputFrames = (frames - 1) * stride - 2 * padding + taps + outputPadding
        return input.indices.map { channel in
            var output = [Double](repeating: bias[channel], count: outputFrames)
            for i in 0..<frames {
                for k in 0..<taps {
                    let n = i * stride - padding + k
                    if n >= 0 && n < outputFrames {
                        output[n] += input[channel][i] * kernel[channel][k]
                    }
                }
            }
            return output
        }
    }

    /// `[rows][columns]` of a two-dimensional array.
    private func rows(_ array: MLXArray) -> [[Double]] {
        let flat = array.asArray(Float.self).map(Double.init)
        let columns = array.dim(1)
        return (0..<array.dim(0)).map { Array(flat[($0 * columns)..<(($0 + 1) * columns)]) }
    }

    func testUpsamplingPoolIsTheReferenceTransposedConvolution() throws {
        for (channels, frames) in [(4, 7), (3, 1), (6, 32)] {
            MLXRandom.seed(UInt64(100 * channels + frames))
            let weights = weights(channels: channels, styleDim: 8, upsample: true)
            let block = try AdainResBlk1d(
                weights: weights, weightKeyPrefix: prefix,
                dimIn: channels, dimOut: channels, styleDim: 8, upsample: "true")
            let input = MLXRandom.uniform(low: -1.0, high: 1.0, [1, channels, frames], dtype: .float32)

            let output = block.pooled(input)
            eval(output)
            XCTAssertEqual(output.shape, [1, channels, 2 * frames])

            // weight = g * v / |v|, the norm taken over each channel's kernel.
            let direction = rows(weights["\(prefix).pool.weight_v"]!.reshaped([channels, 3]))
            let gain = weights["\(prefix).pool.weight_g"]!.asArray(Float.self).map(Double.init)
            let kernel = direction.indices.map { channel -> [Double] in
                let norm = direction[channel].reduce(0) { $0 + $1 * $1 }.squareRoot()
                return direction[channel].map { gain[channel] * $0 / norm }
            }
            let bias = weights["\(prefix).pool.bias"]!.asArray(Float.self).map(Double.init)
            let source = rows(input.reshaped([channels, frames]))
            let expected = transposedConvolution(
                source, kernel: kernel, bias: bias, stride: 2, padding: 1, outputPadding: 1)

            let actual = rows(output.reshaped([channels, 2 * frames]))
            for channel in 0..<channels {
                XCTAssertEqual(expected[channel].count, 2 * frames)
                for frame in 0..<(2 * frames) {
                    XCTAssertEqual(
                        actual[channel][frame], expected[channel][frame], accuracy: 1e-5,
                        "\(channels) channels, \(frames) frames: channel \(channel), frame \(frame)")
                }
                // The two frames a misplaced pad gets wrong: the first is the first
                // input frame under the centre tap, not a zero, and the last is the
                // last input frame under the last tap.
                XCTAssertEqual(
                    actual[channel][0], source[channel][0] * kernel[channel][1] + bias[channel],
                    accuracy: 1e-5)
                XCTAssertEqual(
                    actual[channel][2 * frames - 1],
                    source[channel][frames - 1] * kernel[channel][2] + bias[channel],
                    accuracy: 1e-5)
            }
        }
    }

    /// The residual path and the shortcut it is added to have the same length, in a
    /// block that upsamples and in one that does not.
    func testBlockOutputLength() throws {
        let (channels, frames, styleDim) = (4, 9, 8)
        MLXRandom.seed(7)
        let input = MLXRandom.uniform(low: -1.0, high: 1.0, [1, channels, frames], dtype: .float32)
        let style = MLXRandom.uniform(low: -1.0, high: 1.0, [1, styleDim], dtype: .float32)

        let upsampling = try AdainResBlk1d(
            weights: weights(channels: channels, styleDim: styleDim, upsample: true),
            weightKeyPrefix: prefix, dimIn: channels, dimOut: channels, styleDim: styleDim,
            upsample: "true")
        let doubled = upsampling(x: input, s: style)
        eval(doubled)
        XCTAssertEqual(doubled.shape, [1, channels, 2 * frames])
        XCTAssertTrue(doubled.asArray(Float.self).allSatisfy(\.isFinite))

        let plain = try AdainResBlk1d(
            weights: weights(channels: channels, styleDim: styleDim, upsample: false),
            weightKeyPrefix: prefix, dimIn: channels, dimOut: channels, styleDim: styleDim)
        let pooled = plain.pooled(input)
        eval(pooled)
        XCTAssertEqual(pooled.asArray(Float.self), input.asArray(Float.self))
        let same = plain(x: input, s: style)
        eval(same)
        XCTAssertEqual(same.shape, [1, channels, frames])
    }
}

//
//  ChatterboxVocoderOutputLayerTests.swift
//  AudioToolMLXIntegrationTests
//
//  The activation in front of the Chatterbox vocoder's output layer, in closed form
//

import XCTest
import AudioToolTestSupport
import MLX
import MLXNN
@testable import ChatterboxMLXSwift

/// Hermetic: no weights, and nothing to compare with but arithmetic.
///
/// Between its last upsampling stage and its output layer the vocoder applies a leaky
/// ReLU. The reference, `HiFTGenerator.decode` in PyTorch Chatterbox, calls it there
/// with PyTorch's default slope of 0.01, where the upsampling stages before it use 0.1.
///
/// With every convolution silenced, the path through the vocoder can be followed by
/// hand. A bias on the last upsampling stage is then the value that reaches the
/// activation, on every frame. The output layer is given a single weight, from its
/// input to the log-magnitude of the lowest frequency bin, so every frame's spectrum
/// is `m = exp(gain * activation)` in that bin and one in each of the others, with zero
/// phase. The inverse transform of such a frame is `(m + 15) / 16` at its first sample
/// and `(m - 1) / 16` at the other fifteen. Overlap-adding Hann-windowed frames a
/// quarter of their length apart, where the window is zero on the first sample, leaves
/// the constant `(m - 1) / 12`.
final class ChatterboxVocoderOutputLayerTests: MLXTestCase {

    /// A small vocoder whose convolutions all return zero, except that the last
    /// upsampling stage returns `stageOutput` and the output layer multiplies its input
    /// by `gain` into the lowest bin's log-magnitude.
    private func vocoder(stageOutput: Float, gain: Float) throws -> HiFTGenerator {
        let vocoder = HiFTGenerator(baseChannels: 8)
        var values: [String: MLXArray] = [:]
        for (key, value) in vocoder.parameters().flattened()
        where key.hasSuffix(".weight") || key.hasSuffix(".bias") {
            // decode does not run the pitch predictor or the excitation generator
            if key.hasPrefix("f0_predictor.") || key.hasPrefix("m_source.") { continue }
            values[key] = MLX.zeros(like: value)
        }

        let lastStage = "ups.\(vocoder.ups.count - 1).bias"
        let stageBias = try XCTUnwrap(values[lastStage], lastStage)
        values[lastStage] = MLX.full(stageBias.shape, values: stageOutput)

        // [outputs, taps, inputs]: output 0, the centre tap, input 0
        let outputWeight = try XCTUnwrap(values["conv_post.weight"], "conv_post.weight")
        var taps = [Float](repeating: 0, count: outputWeight.size)
        taps[(outputWeight.dim(1) / 2) * outputWeight.dim(2)] = gain
        values["conv_post.weight"] = MLXArray(taps, outputWeight.shape)

        try vocoder.update(
            parameters: NestedDictionary<String, MLXArray>.unflattened(values),
            verify: [.shapeMismatch]
        )
        return vocoder
    }

    /// Decodes six silent frames and checks that the waveform, away from its ends, is
    /// the constant the lowest bin's magnitude `m` leaves.
    private func assertWaveform(
        of vocoder: HiFTGenerator, isTheConstantFor magnitude: Double,
        file: StaticString = #filePath, line: UInt = #line
    ) {
        let frames = 6
        let samplesPerFrame = 480
        let wav = vocoder.decode(
            x: MLX.zeros([1, 80, frames]),
            s: MLX.zeros([1, 1, frames * samplesPerFrame])
        )
        let samples = wav.asArray(Float.self)
        XCTAssertEqual(samples.count, frames * samplesPerFrame, file: file, line: line)
        guard samples.count == frames * samplesPerFrame else { return }

        let expected = Float((magnitude - 1) / 12)
        let interior = samples[64..<(samples.count - 64)]
        let worst = interior.map { abs($0 - expected) }.max() ?? .infinity
        XCTAssertLessThan(
            worst, 1e-5,
            "the waveform is \(interior[interior.startIndex]) where \(expected) is expected",
            file: file, line: line
        )
    }

    /// A positive value passes the activation as it is: this is the arithmetic above
    /// with nothing of the slope in it.
    func testPositiveInputReachesTheOutputLayerUnchanged() throws {
        let vocoder = try vocoder(stageOutput: 1, gain: 1)
        assertWaveform(of: vocoder, isTheConstantFor: exp(1.0))
    }

    /// -1 comes out of the activation as -0.01, and a gain of 100 makes the magnitude
    /// `exp(-1)`: a waveform of -0.0527. With the slope of the upsampling stages the
    /// magnitude would be `exp(-10)` and the waveform -0.0833.
    func testNegativeInputIsScaledByOneHundredth() throws {
        let vocoder = try vocoder(stageOutput: -1, gain: 100)
        assertWaveform(of: vocoder, isTheConstantFor: exp(-1.0))
    }
}

//
//  MossFormer2OverlapTests.swift
//  AudioToolMLXIntegrationTests
//
//  The end of one pass of MossFormer2 SE: every sample under a full set of frames
//

import XCTest
import AudioToolTestSupport
import AudioUtils
import MLX
@testable import Mossformer2MLXSwift

/// Hermetic: no checkpoint, no network. The model is replaced by a mask written here.
///
/// MossFormer2 SE masks an STFT that is not centred, so only whole frames are taken
/// and the last window of the input lies under fewer frames than its middle. Taken
/// back to a signal as it stands, the output is zeros from the last whole frame to
/// the end of the input, and before that it is divided by the edge of a single
/// Hamming window, 0.08, which raises whatever a masked frame holds there. The
/// pipeline extends the input so that a frame starts at every hop up to its last
/// sample, and gives those frames the mask of the last one the model saw.
final class MossFormer2OverlapTests: MLXTestCase {

    private let winLen = 1920
    private let hop = 384
    private let bins = 961

    private var args: PipelineConfiguration.Args { PipelineConfiguration().args }

    private func noise(_ count: Int, seed: UInt32 = 12345) -> [Float] {
        var state = seed
        return (0..<count).map { _ in
            state = state &* 1_664_525 &+ 1_013_904_223
            return Float(Int32(bitPattern: state) >> 8) / 8_388_608
        }
    }

    private func hamming() -> MLXArray {
        let values: [Float] = (0..<winLen).map {
            Float(0.54 - 0.46 * cos(2 * Double.pi * Double($0) / Double(winLen - 1)))
        }
        return MLXArray(values)
    }

    /// The pipeline's own steps around a mask of `[bins, frames]`, one value per
    /// frame the model would have seen.
    private func masked(_ samples: [Float], by maskOfFrames: (Int) -> MLXArray) -> [Float] {
        let window = hamming()
        let audio = MLXArray(samples)
        let extendedAudio = MossFormer2Pipeline.extendedForCompleteOverlap(audio, args: args)
        var (real, imag) = stft(
            extendedAudio, nFFT: winLen, hopLength: hop, winLength: winLen, window: window, center: false)
        if real.ndim == 3 {
            real = real[0]
            imag = imag[0]
        }
        let modelFrames = 1 + (samples.count - winLen) / hop
        let mask = MossFormer2Pipeline.extended(maskOfFrames(modelFrames), toFrames: real.dim(-1))
        let output = istft(
            real: (real * mask).expandedDimensions(axis: 0),
            imag: (imag * mask).expandedDimensions(axis: 0),
            nFFT: winLen, hopLength: hop, winLength: winLen, window: window, center: false,
            length: extendedAudio.dim(-1)
        ).squeezed(axis: 0)[0..<samples.count]
        return output.asArray(Float.self)
    }

    private func level(_ samples: ArraySlice<Float>) -> Double {
        let power = samples.reduce(0.0) { $0 + Double($1) * Double($1) } / Double(samples.count)
        return 10 * log10(max(power, 1e-20))
    }

    func testExtendedLengthStartsAFrameAtEveryHop() {
        func length(_ count: Int) -> Int {
            MossFormer2Pipeline.lengthForCompleteOverlap(count, winLen: 1920, winInc: 384)
        }
        // A whole number of hops, 4 s: 500 frames where there were 496.
        XCTAssertEqual(length(192_000), 193_536)
        // 6.75 s is 843 hops and 288 samples: 844 frames where there were 839.
        XCTAssertEqual(length(324_000), 325_632)
        // One sample into a new hop starts one more frame.
        XCTAssertEqual(length(192_001), 193_920)
        XCTAssertEqual(length(1920), 3456)
        // Shorter than a window there is no frame to extend from.
        XCTAssertEqual(length(1919), 1919)
        XCTAssertEqual(length(0), 0)
    }

    func testMaskTakesItsLastFrameForTheFramesAfterIt() {
        let mask = MLXArray([Float]([1, 2, 3, 10, 20, 30])).reshaped(2, 3)
        let extended = MossFormer2Pipeline.extended(mask, toFrames: 5)
        XCTAssertEqual(extended.shape, [2, 5])
        let expected: [Float] = [1, 2, 3, 3, 3, 10, 20, 30, 30, 30]
        XCTAssertEqual(extended.asArray(Float.self), expected)
        XCTAssertEqual(MossFormer2Pipeline.extended(mask, toFrames: 3).shape, [2, 3])
        XCTAssertEqual(MossFormer2Pipeline.extended(mask, toFrames: 2).shape, [2, 3])
    }

    /// A mask that lets everything through returns the input, to its last sample.
    /// Without the extension the last 32 samples here, past the last whole frame,
    /// come back as zeros.
    func testUnitMaskReturnsTheInputToItsLastSample() {
        // 52 hops and 32 samples.
        let input = noise(20_000)
        let output = masked(input) { frames in MLXArray.ones([self.bins, frames]) }
        XCTAssertEqual(output.count, input.count)
        var largest: Float = 0
        for (value, expected) in zip(output, input) {
            let difference = abs(value - expected)
            XCTAssertTrue(difference.isFinite)
            largest = max(largest, difference)
        }
        XCTAssertLessThan(largest, 1e-4)
    }

    /// A mask that differs from bin to bin and from frame to frame, as a model's
    /// does: the output is as loud in its last hop as in its middle. Without the
    /// extension the last hop is 8.7 dB up, through the division by one window's
    /// edge.
    func testEndIsNoLouderThanTheMiddle() {
        let input = noise(48_000)
        let output = masked(input) { frames in
            let values: [Float] = self.noise(self.bins * frames, seed: 7).map { 0.5 + 0.5 * $0 }
            return MLXArray(values).reshaped(self.bins, frames)
        }
        let middle = level(output[24_000..<24_384])
        let end = level(output[(48_000 - 384)...])
        let rise = end - middle
        XCTAssertTrue(rise.isFinite)
        XCTAssertLessThan(rise, 3)
        XCTAssertGreaterThan(rise, -3)
    }
}

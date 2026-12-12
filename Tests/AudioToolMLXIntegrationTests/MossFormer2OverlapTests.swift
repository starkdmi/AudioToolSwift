//
//  MossFormer2OverlapTests.swift
//  AudioToolMLXIntegrationTests
//
//  The ends of one pass of MossFormer2 SE: every sample under a full set of frames
//

import XCTest
import AudioToolTestSupport
import AudioUtils
import MLX
@testable import Mossformer2MLXSwift

/// Hermetic: no checkpoint, no network. The model is replaced by a mask written here.
///
/// MossFormer2 SE masks an STFT that is not centred, so only whole frames are taken
/// and the first and the last window of the input lie under fewer frames than its
/// middle. Taken back to a signal as it stands, the output is zeros from the last
/// whole frame to the end of the input, and its first and last hop are divided by the
/// edge of a single Hamming window, 0.08, which raises whatever a masked frame holds
/// there. The pipeline puts zeros around the input so that a frame starts at every
/// hop from the first that reaches the first sample to the last sample, and gives
/// those frames the mask of the nearest one the model saw.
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
        let (extendedAudio, lead) = MossFormer2Pipeline.extendedForCompleteOverlap(audio, args: args)
        var (real, imag) = stft(
            extendedAudio, nFFT: winLen, hopLength: hop, winLength: winLen, window: window, center: false)
        if real.ndim == 3 {
            real = real[0]
            imag = imag[0]
        }
        let modelFrames = 1 + (samples.count - winLen) / hop
        let mask = MossFormer2Pipeline.extended(
            maskOfFrames(modelFrames), leading: lead / hop, toFrames: real.dim(-1))
        let output = istft(
            real: (real * mask).expandedDimensions(axis: 0),
            imag: (imag * mask).expandedDimensions(axis: 0),
            nFFT: winLen, hopLength: hop, winLength: winLen, window: window, center: false,
            length: extendedAudio.dim(-1)
        ).squeezed(axis: 0)[lead..<(lead + samples.count)]
        return output.asArray(Float.self)
    }

    private func level(_ samples: ArraySlice<Float>) -> Double {
        let power = samples.reduce(0.0) { $0 + Double($1) * Double($1) } / Double(samples.count)
        return 10 * log10(max(power, 1e-20))
    }

    /// How many frames an STFT without centring takes of `length` samples.
    private func frames(_ length: Int) -> Int {
        1 + (length - winLen) / hop
    }

    func testExtensionStartsAFrameAtEveryHop() {
        func extension_(_ count: Int) -> [Int] {
            let (lead, trail) = MossFormer2Pipeline.overlapExtension(of: count, winLen: 1920, winInc: 384)
            return [lead, trail]
        }
        // Four frames reach the first sample from in front of it: 1536 zeros there.
        // 4 s is a whole number of hops, and takes as many behind: 504 frames where
        // there were 496.
        XCTAssertEqual(extension_(192_000), [1536, 1536])
        XCTAssertEqual(frames(1536 + 192_000 + 1536), 504)
        XCTAssertEqual(frames(192_000), 496)
        // 6.75 s is 843 hops and 288 samples: 848 frames where there were 839.
        XCTAssertEqual(extension_(324_000), [1536, 1632])
        XCTAssertEqual(frames(1536 + 324_000 + 1632), 848)
        XCTAssertEqual(frames(324_000), 839)
        // One sample into a new hop starts one more frame.
        XCTAssertEqual(extension_(192_001), [1536, 1919])
        XCTAssertEqual(extension_(1920), [1536, 1536])
        // Shorter than a window there is no frame to extend from.
        XCTAssertEqual(extension_(1919), [0, 0])
        XCTAssertEqual(extension_(0), [0, 0])

        // A hop that does not divide the window: 400 samples every 160.
        let (lead, trail) = MossFormer2Pipeline.overlapExtension(of: 1000, winLen: 400, winInc: 160)
        XCTAssertEqual(lead, 320)
        XCTAssertEqual(trail, 360)
    }

    func testMaskTakesTheNearestFrameTheModelSaw() {
        let mask = MLXArray([Float]([1, 2, 3, 10, 20, 30])).reshaped(2, 3)
        let extended = MossFormer2Pipeline.extended(mask, leading: 2, toFrames: 7)
        XCTAssertEqual(extended.shape, [2, 7])
        let expected: [Float] = [1, 1, 1, 2, 3, 3, 3, 10, 10, 10, 20, 30, 30, 30]
        XCTAssertEqual(extended.asArray(Float.self), expected)

        let behindOnly = MossFormer2Pipeline.extended(mask, leading: 0, toFrames: 5)
        let expectedBehind: [Float] = [1, 2, 3, 3, 3, 10, 20, 30, 30, 30]
        XCTAssertEqual(behindOnly.asArray(Float.self), expectedBehind)

        XCTAssertEqual(MossFormer2Pipeline.extended(mask, leading: 0, toFrames: 3).shape, [2, 3])
        // Never more frames than it is asked for.
        XCTAssertEqual(MossFormer2Pipeline.extended(mask, leading: 0, toFrames: 2).shape, [2, 2])
        XCTAssertEqual(MossFormer2Pipeline.extended(mask, leading: 2, toFrames: 4).shape, [2, 4])
    }

    /// A mask that lets everything through returns the input, from its first sample
    /// to its last. Without the extension the last 32 samples here, past the last
    /// whole frame, come back as zeros.
    func testUnitMaskReturnsTheInput() {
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
    /// does: the output is as loud in its first and in its last hop as in its
    /// middle. Without the zeros in front the first hop is 7.9 dB up, and without
    /// those behind the last hop 8.7 dB, through the division by one window's edge.
    func testEndsAreNoLouderThanTheMiddle() {
        let input = noise(48_000)
        let output = masked(input) { frames in
            let values: [Float] = self.noise(self.bins * frames, seed: 7).map { 0.5 + 0.5 * $0 }
            return MLXArray(values).reshaped(self.bins, frames)
        }
        let middle = level(output[24_000..<24_384])
        let start = level(output[0..<384]) - middle
        let end = level(output[(48_000 - 384)...]) - middle
        XCTAssertTrue(start.isFinite && end.isFinite)
        XCTAssertLessThan(start, 3)
        XCTAssertGreaterThan(start, -3)
        XCTAssertLessThan(end, 3)
        XCTAssertGreaterThan(end, -3)
    }
}

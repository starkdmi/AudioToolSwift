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
/// those frames the mask of the nearest one the model saw, closed in its two lowest
/// bins so that the step from the zeros to the input does not come through.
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
        let output = MossFormer2Pipeline.inverseSTFT(
            real: (real * mask).expandedDimensions(axis: 0),
            imag: (imag * mask).expandedDimensions(axis: 0),
            window: window, hop: hop
        ).squeezed(axis: 0)[lead..<(lead + samples.count)]
        return output.asArray(Float.self)
    }

    private func level(_ samples: ArraySlice<Float>) -> Double {
        let power = samples.reduce(0.0) { $0 + Double($1) * Double($1) } / Double(samples.count)
        return 10 * log10(max(power, 1e-20))
    }

    /// The largest magnitude. A sample that is not a number makes the result one,
    /// which no comparison passes.
    private func peak(_ samples: ArraySlice<Float>) -> Float {
        samples.reduce(0) { $1.isNaN ? .nan : max($0, abs($1)) }
    }

    /// How many frames an STFT without centring takes of `length` samples.
    private func frames(_ length: Int) -> Int {
        1 + (length - winLen) / hop
    }

    func testInverseSTFTRoundTripsEachBatchMember() {
        let window = hamming()
        let length = winLen + 12 * hop
        let input = noise(2 * length)
        let batch = MLXArray(input).reshaped(2, length)
        let (real, imag) = stft(batch, nFFT: winLen, hopLength: hop, window: window, center: false)
        let output = MossFormer2Pipeline.inverseSTFT(real: real, imag: imag, window: window, hop: hop)
        XCTAssertEqual(output.shape, [2, length])
        let difference = zip(output.asArray(Float.self), input).map { $0 - $1 }
        XCTAssertLessThan(peak(difference[...]), 1e-4)
    }

    func testInverseSTFTReleasesBuffersAcrossFrameCounts() {
        let window = hamming()
        func reconstruct(frames: Int) {
            let spectrum = MLXArray.zeros([1, bins, frames])
            let output = MossFormer2Pipeline.inverseSTFT(
                real: spectrum, imag: spectrum, window: window, hop: hop)
            eval(output)
        }
        reconstruct(frames: 504)
        MLX.Stream.gpu.synchronize()
        // Count live arrays only, excluding allocator reuse. Keeping a Float32
        // buffer for each of these lengths would retain over 12 MB.
        let baseline = GPU.activeMemory
        for frames in 505...520 { reconstruct(frames: frames) }
        MLX.Stream.gpu.synchronize()
        XCTAssertLessThan(GPU.activeMemory - baseline, 4 * 1024 * 1024)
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

    /// Four bins down and three frames across. The frames added take the nearest
    /// frame's values, and nothing in the two lowest bins.
    func testMaskTakesTheNearestFrameTheModelSaw() {
        let values: [Float] = [1, 2, 3, 10, 20, 30, 100, 200, 300, 1000, 2000, 3000]
        let mask = MLXArray(values).reshaped(4, 3)
        let extended = MossFormer2Pipeline.extended(mask, leading: 2, toFrames: 7)
        XCTAssertEqual(extended.shape, [4, 7])
        let expected: [Float] = [
            0, 0, 1, 2, 3, 0, 0,
            0, 0, 10, 20, 30, 0, 0,
            100, 100, 100, 200, 300, 300, 300,
            1000, 1000, 1000, 2000, 3000, 3000, 3000,
        ]
        XCTAssertEqual(extended.asArray(Float.self), expected)

        let behindOnly = MossFormer2Pipeline.extended(mask, leading: 0, toFrames: 5)
        let expectedBehind: [Float] = [
            1, 2, 3, 0, 0,
            10, 20, 30, 0, 0,
            100, 200, 300, 300, 300,
            1000, 2000, 3000, 3000, 3000,
        ]
        XCTAssertEqual(behindOnly.asArray(Float.self), expectedBehind)

        // With a batch in front the bins are still the axis before time.
        let batch = MLX.stacked([mask, mask * 2], axis: 0)
        let extendedBatch = MossFormer2Pipeline.extended(batch, leading: 1, toFrames: 4)
        XCTAssertEqual(extendedBatch.shape, [2, 4, 4])
        let second: [Float] = extendedBatch[1].asArray(Float.self)
        let expectedSecond: [Float] = [0, 2, 4, 6, 0, 20, 40, 60, 200, 200, 400, 600, 2000, 2000, 4000, 6000]
        XCTAssertEqual(second, expectedSecond)

        // Nothing to add: the mask as it is, and never more frames than asked for.
        XCTAssertEqual(MossFormer2Pipeline.extended(mask, leading: 0, toFrames: 3).asArray(Float.self), values)
        XCTAssertEqual(MossFormer2Pipeline.extended(mask, leading: 0, toFrames: 2).shape, [4, 2])
        XCTAssertEqual(MossFormer2Pipeline.extended(mask, leading: 2, toFrames: 4).shape, [4, 4])
    }

    /// A mask that lets everything through returns the input: every sample that no
    /// added frame covers exactly, and the 32 ms at either end without what they
    /// held in the two lowest bins, which for noise is little. Without the extension
    /// the last 32 samples here, past the last whole frame, come back as zeros.
    func testUnitMaskReturnsTheInput() {
        // 52 hops and 32 samples.
        let input = noise(20_000)
        let output = masked(input) { frames in MLXArray.ones([self.bins, frames]) }
        XCTAssertEqual(output.count, input.count)
        let difference: [Float] = zip(output, input).map { $0 - $1 }

        // The model sees 48 frames. The ones added in front end before sample 1536,
        // and the ones added behind start 48 hops in.
        let firstCovered = 1536
        let lastCovered = 48 * 384
        XCTAssertLessThan(peak(difference[firstCovered..<lastCovered]), 1e-4)

        let inputLevel = level(input[0..<1536])
        XCTAssertLessThan(level(difference[0..<firstCovered]), inputLevel - 20)
        XCTAssertLessThan(level(difference[lastCovered...]), inputLevel - 20)
        // The end is there, where it was zeros.
        XCTAssertGreaterThan(level(output[(20_000 - 32)...]), inputLevel - 6)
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

    /// A hum under the mask the model gives a soundtrack with a hum in it and no
    /// speech: nothing at 50 and 75 Hz, a twentieth above, and 0.92 and 0.66 in the
    /// two bins below. The hum begins and ends a quarter of its height from zero,
    /// which against the zeros around the input is a step. With the lowest bins of
    /// the added frames open the output peaks 2.1 times as high in its first 8 ms as
    /// in its middle, and 2.3 times in its last. With them closed it comes up to its
    /// level from below.
    func testHumDoesNotThumpAtTheEnds() {
        // 50 cycles, so that the end is at the same height as the start.
        let count = 48_000
        let radiansPerSecond = 2.0 * Double.pi * 50.0
        let hum: [Float] = (0..<count).map { sample in
            let phase = radiansPerSecond * Double(sample) / 48_000.0 + 1.0
            return Float(0.3 * sin(phase))
        }
        let input: [Float] = zip(hum, noise(count)).map { $0 + 0.01 * $1 }
        var column = [Float](repeating: 0.05, count: bins)
        column[0] = 0.92
        column[1] = 0.66
        column[2] = 0
        column[3] = 0
        let output = masked(input) { frames in
            MLX.repeated(MLXArray(column).reshaped(self.bins, 1), count: frames, axis: 1)
        }
        let middle = peak(output[24_000..<24_384])
        let start = peak(output[0..<384])
        let end = peak(output[(count - 384)...])
        XCTAssertGreaterThan(middle, 0)
        XCTAssertLessThan(start, middle)
        XCTAssertLessThan(end, middle)
    }
}

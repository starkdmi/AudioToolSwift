//
//  MossFormer2OverlapTests.swift
//  AudioToolMLXIntegrationTests
//
//  The ends of one pass of MossFormer2 SE: complete frames only
//

import XCTest
import AudioToolTestSupport
import AudioUtils
@preconcurrency import MLX
@testable import Mossformer2MLXSwift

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
        let output = AudioUtils.istft(real: real, imag: imag, nFFT: winLen, hopLength: hop, window: window, center: false)
        XCTAssertEqual(output.shape, [2, length])
        let difference = zip(output.asArray(Float.self), input).map { $0 - $1 }
        XCTAssertLessThan(peak(difference[...]), 1e-4)
    }

    func testInverseSTFTReleasesBuffersAcrossFrameCounts() {
        let window = hamming()
        func reconstruct(frames: Int) {
            let spectrum = MLXArray.zeros([1, bins, frames])
            let output = AudioUtils.istft(
                real: spectrum, imag: spectrum, nFFT: winLen, hopLength: hop, window: window, center: false)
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

    func testUnityMaskKeepsBothEdgesAndZeroFillsTheIncompleteHop() {
        let pipeline = MossFormer2Pipeline(configuration: PipelineConfiguration())
        for extra in [0, 1, 192, 383] {
            let count = 48_000 + extra
            let input = noise(count)
            let result = pipeline.synthesize(
                scaledAudio: MLXArray(input) * MossFormer2Pipeline.MAX_WAV_VALUE,
                mask: MLXArray.ones([1, frames(count), bins]), args: args, gamma: 1)
            let output = result.enhanced.asArray(Float.self)
            XCTAssertEqual(output.count, count)
            let error = zip(input.prefix(48_000), output).map { abs($0 - $1) }
            XCTAssertLessThan(peak(error[...]), 1e-4)
            XCTAssertTrue(output.suffix(extra).allSatisfy { $0 == 0 })
            XCTAssertEqual(result.background?.asArray(Float.self), [Float](repeating: 0, count: count))
        }
    }
}

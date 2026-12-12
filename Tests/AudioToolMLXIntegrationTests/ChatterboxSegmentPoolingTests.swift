//
//  ChatterboxSegmentPoolingTests.swift
//  AudioToolMLXIntegrationTests
//
//  The segment pooling of Chatterbox's speaker encoder, against PyTorch's output
//

import XCTest
import AudioToolTestSupport
@preconcurrency import MLX
@testable import ChatterboxMLXSwift

/// Hermetic: generated input, no weights.
///
/// CAMPPlus adds to each frame the pooled value of the 100-frame window it falls in.
/// The reference pools with `avg_pool1d(kernel_size: 100, stride: 100, ceil_mode: true)`,
/// so the last window is averaged over the frames it holds. The expected values are
/// what torch 2.6.0 returns for the same samples, which come from a linear
/// congruential generator so that neither side needs a file.
final class ChatterboxSegmentPoolingTests: MLXTestCase {
    func testStatisticsPoolUsesSampleDeviationWithoutAnEpsilon() {
        // Chatterbox 0.1.7 xvector.py concatenates mean and torch.std over time.
        let frames = MLXArray([Float(1), 2, 3, 4, 4, 4], [1, 2, 3])
        let pooled = StatsPool()(frames)
        XCTAssertEqual(pooled.shape, [1, 4])
        let values = pooled.asArray(Float.self)
        guard values.count == 4 else { return XCTFail("Expected two means and two deviations") }
        XCTAssertEqual(values[0], 2)
        XCTAssertEqual(values[1], 4)
        XCTAssertEqual(values[2], 1, accuracy: 1e-6)
        XCTAssertEqual(values[3], 0)
    }


    /// 24-bit integers from a linear congruential generator, scaled to [-1, 1). Every
    /// value is exact in `Float`.
    private func noise(_ count: Int, seed: UInt32 = 12345) -> [Float] {
        var state = seed
        return (0..<count).map { _ in
            state = state &* 1_664_525 &+ 1_013_904_223
            return Float(Int32(bitPattern: state) >> 8) / 8_388_608
        }
    }

    /// Two channels of `frames` frames, filled in the order torch's `reshape` fills them.
    private func input(frames: Int) -> MLXArray {
        MLXArray(noise(2 * frames), [1, 2, frames])
    }

    /// Checks every frame of `pooled` against the value expected for its window.
    private func assertWindows(
        _ pooled: MLXArray, frames: Int, equal expected: [[Float]],
        file: StaticString = #filePath, line: UInt = #line
    ) {
        XCTAssertEqual(pooled.shape, [1, 2, frames], file: file, line: line)
        guard pooled.shape == [1, 2, frames] else { return }
        let values = pooled.asArray(Float.self)
        for channel in 0..<2 {
            for frame in 0..<frames {
                XCTAssertEqual(
                    values[channel * frames + frame], expected[channel][frame / 100],
                    accuracy: 1e-6, "channel \(channel), frame \(frame)", file: file, line: line
                )
            }
        }
    }

    /// 250 frames: two whole windows and one of 50 frames. Averaged over a padded
    /// window, as it used to be, the last values come out halved: -0.0172 and -0.0062.
    func testLastWindowAveragesOverTheFramesItHolds() {
        let pooled = CAMLayer.segPooling(input(frames: 250))
        assertWindows(pooled, frames: 250, equal: [
            [-0.042825222, 0.037599463, -0.0344400406],
            [0.0345926583, 0.00366303558, -0.0124302004],
        ])
    }

    /// 312 frames is what a 6.25 s reference reaches these layers with: its last
    /// window holds 12 frames, and padding scaled that window's average by 0.12.
    func testAShortLastWindow() {
        let pooled = CAMLayer.segPooling(input(frames: 312))
        assertWindows(pooled, frames: 312, equal: [
            [-0.042825222, 0.037599463, 0.0418732055, 0.00836725067],
            [-0.0322222747, 0.0159351025, -0.132704794, -0.130264238],
        ])
    }

    func testWholeWindowsAreUnchanged() {
        let pooled = CAMLayer.segPooling(input(frames: 200))
        assertWindows(pooled, frames: 200, equal: [
            [-0.042825222, 0.037599463],
            [0.0418732055, -0.0337998718],
        ])
    }

    func testFewerFramesThanOneWindow() {
        let pooled = CAMLayer.segPooling(input(frames: 30))
        assertWindows(pooled, frames: 30, equal: [[0.0281387642], [-0.0620057322]])
    }

    /// Every sample moved below zero, so that a window padded with zeros would report
    /// zero as its maximum.
    func testMaxPoolingSeesOnlyTheFramesOfAWindow() {
        let pooled = CAMLayer.segPooling(input(frames: 250) - 2, type: "max")
        let maxima: [[Float]] = [
            [0.9998492, 0.979659796, 0.934591055],
            [0.989345551, 0.954865575, 0.932409763],
        ]
        assertWindows(pooled, frames: 250, equal: maxima.map { $0.map { $0 - 2 } })
    }
}

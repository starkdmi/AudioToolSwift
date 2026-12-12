//
//  KokoroReflectionPadTests.swift
//  AudioToolMLXIntegrationTests
//
//  Kokoro's reflection padding against its definition
//

import XCTest
import AudioToolTestSupport
import MLX
@testable import KokoroSwift

/// Hermetic: no checkpoint, no network.
///
/// The vocoder lengthens its last upsampled layer by one frame with
/// `torch.nn.ReflectionPad1d((1, 0))`, which puts the second frame in front of the
/// first. The port's layer of that name padded with a zero.
final class KokoroReflectionPadTests: MLXTestCase {

    /// Two channels with different values, so a pad taken from the wrong axis or
    /// the wrong channel shows.
    ///
    /// Computed, not stored: XCTest makes an instance for every test before it
    /// runs any, and a stored array would be allocated there, ahead of the check
    /// in `setUpWithError` that skips these tests where MLX cannot run.
    private var input: MLXArray {
        MLXArray([Float]([1, 2, 3, 4, 5, 10, 20, 30, 40, 50])).reshaped(1, 2, 5)
    }

    private func rows(_ array: MLXArray) -> [[Float]] {
        let width = array.dim(-1)
        let flat = array.asArray(Float.self)
        return stride(from: 0, to: flat.count, by: width).map { Array(flat[$0..<($0 + width)]) }
    }

    func testOneFrameInFrontAsTheVocoderPads() {
        let padded = ReflectionPad1d(padding: (1, 0))(input)
        XCTAssertEqual(padded.shape, [1, 2, 6])
        let expected: [[Float]] = [[2, 1, 2, 3, 4, 5], [20, 10, 20, 30, 40, 50]]
        XCTAssertEqual(rows(padded), expected)
    }

    func testBothSides() {
        let padded = ReflectionPad1d(padding: (2, 3))(input)
        XCTAssertEqual(padded.shape, [1, 2, 10])
        let expected: [[Float]] = [
            [3, 2, 1, 2, 3, 4, 5, 4, 3, 2],
            [30, 20, 10, 20, 30, 40, 50, 40, 30, 20],
        ]
        XCTAssertEqual(rows(padded), expected)
    }

    func testRightOnlyAndNone() {
        let right: [[Float]] = [[1, 2, 3, 4, 5, 4], [10, 20, 30, 40, 50, 40]]
        XCTAssertEqual(rows(ReflectionPad1d(padding: (0, 1))(input)), right)
        let unpadded: [[Float]] = [[1, 2, 3, 4, 5], [10, 20, 30, 40, 50]]
        XCTAssertEqual(rows(ReflectionPad1d(padding: (0, 0))(input)), unpadded)
    }

    /// The most a reflection can add is everything but the edge sample.
    func testLargestPadding() {
        let expected: [Float] = [5, 4, 3, 2, 1, 2, 3, 4, 5, 4, 3, 2, 1]
        XCTAssertEqual(rows(ReflectionPad1d(padding: (4, 4))(input))[0], expected)
    }
}

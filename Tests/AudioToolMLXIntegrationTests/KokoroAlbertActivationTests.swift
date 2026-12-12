//
//  KokoroAlbertActivationTests.swift
//  AudioToolMLXIntegrationTests
//
//  The activation in the feed-forward layers of Kokoro's text encoder
//

import XCTest
import AudioToolTestSupport
import MLX
@testable import KokoroSwift

/// Hermetic: no checkpoint, no network.
///
/// Kokoro's text encoder is an ALBERT built from `transformers.AlbertConfig` with its
/// default activation, `gelu_new`: GELU by its tanh approximation. The port applied
/// the exact GELU, which is close enough to produce speech and far enough to move
/// every stage after it. The two are furthest apart around -2.7 and 2.7.
final class KokoroAlbertActivationTests: MLXTestCase {

    private func tanhApproximation(_ x: Double) -> Double {
        0.5 * x * (1 + tanh((2 / Double.pi).squareRoot() * (x + 0.044715 * x * x * x)))
    }

    func testActivationIsTheTanhApproximation() {
        let points: [Float] = [-4, -3, -2.7, -2, -1, -0.5, 0, 0.5, 1, 2, 2.7, 3, 4]
        let output = albertActivation(MLXArray(points)).asArray(Float.self)
        XCTAssertEqual(output.count, points.count)
        for (point, value) in zip(points, output) {
            let expected = tanhApproximation(Double(point))
            XCTAssertEqual(Double(value), expected, accuracy: 5e-6, "at \(point)")
        }
    }

    /// The exact GELU at -3 is -0.004049694, and the approximation -0.003637392.
    func testExactGELUIsNotWithinThatTolerance() {
        let output = albertActivation(MLXArray([Float(-3)])).asArray(Float.self)
        let value = Double(output[0])
        XCTAssertEqual(value, -0.003637392, accuracy: 5e-6)
        let distance = abs(value - (-0.004049694))
        XCTAssertGreaterThan(distance, 4e-4)
    }
}

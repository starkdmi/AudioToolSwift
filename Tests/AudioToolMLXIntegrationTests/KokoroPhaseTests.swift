//
//  KokoroPhaseTests.swift
//  AudioToolMLXIntegrationTests
//
//  Compare decoder phase features directly, without wrapping modulo 2π.
//

import XCTest
@testable import KokoroSwift
@preconcurrency import MLX

final class KokoroPhaseTests: MLXTestCase {
    private func phase(length: Int) -> MLXArray {
        var state: UInt32 = 42
        let samples: [Float] = (0..<100).map { _ in
            state = 1_664_525 &* state &+ 1_013_904_223
            return Float(Int(state >> 16) - 32_768) / 32_768
        }
        let transform = MLXSTFT(filterLength: length, hopLength: 5, winLength: length)
        return transform.transform(inputData: MLXArray(samples)).1[0]
    }

    // torch.angle(torch.stft(...)) with Kokoro's periodic Hann window,
    // reflect padding and a five-sample hop. Negative real bins give +pi.
    func testDCAndNyquistMatchPyTorch() {
        let output = phase(length: 20)
        XCTAssertEqual(output.shape, [11, 21])
        let dc = [0, 1, 9, 10, 11, 14, 15]
        let nyquist = [1, 6, 7, 9, 11, 12, 14, 16, 18, 20]
        for (bin, negative) in [(0, dc), (10, nyquist)] {
            for (frame, value) in output[bin].asArray(Float.self).enumerated() {
                XCTAssertEqual(value, negative.contains(frame) ? Float.pi : 0, accuracy: 1e-6,
                               "bin \(bin), frame \(frame)")
            }
        }
        XCTAssertEqual(output[1, 3].item(Float.self), -2.673656, accuracy: 1e-5)
    }

    func testOddLengthHasNoNyquistBin() {
        let output = phase(length: 19)
        XCTAssertEqual(output[9, 2].item(Float.self), -2.275321, accuracy: 1e-5)
    }
}

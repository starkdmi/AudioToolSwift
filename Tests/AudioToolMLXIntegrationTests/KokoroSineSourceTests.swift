//
//  KokoroSineSourceTests.swift
//  AudioToolMLXIntegrationTests
//
//  The harmonic source of Kokoro's vocoder against stored reference output
//

import XCTest
import AudioToolTestSupport
import MLX
import MLXRandom
@testable import KokoroSwift

/// Hermetic: no checkpoint, no network.
///
/// `SineGen` turns the predicted pitch into one sine per harmonic. It averages the
/// pitch over each 300-sample frame, sums the frames into a phase and brings the
/// phase back to the sample rate by linear interpolation. The values here are those
/// of `kokoro` 0.9.4's `SineGen` with the vocoder's settings, on a pitch that rises
/// from 100 Hz by 0.1 Hz a sample over four frames.
///
/// `SineGen` also adds noise, drawn anew on every call. With every frame voiced and
/// the noise level at zero there is none, and the output is the sines alone.
final class KokoroSineSourceTests: MLXTestCase {

    private let count = 1200
    private let rows = [0, 1, 149, 150, 151, 299, 300, 577, 899, 1050, 1198, 1199]

    private func sines(seed: UInt64) -> [[Float]] {
        let generator = SineGen(
            sampRate: 24000, upsampleScale: 300, harmonicNum: 8,
            sineAmp: 0.1, noiseStd: 0, voicedThreshold: 10)
        let pitch: [Float] = (0..<count).map { Float(100 + 0.1 * Double($0)) }
        MLXRandom.seed(seed)
        let (output, _, _) = generator(MLXArray(pitch).reshaped(1, count, 1))
        XCTAssertEqual(output.shape, [1, count, 9])
        let flat = output.asArray(Float.self)
        return (0..<count).map { Array(flat[($0 * 9)..<($0 * 9 + 9)]) }
    }

    /// The first half frame holds the first phase and the last half frame the last:
    /// there is nothing before or after to interpolate towards. The port used to
    /// reach for the sample before the first, which is the last one, and its first
    /// 150 samples ran from the phase the utterance ends on back to the first.
    func testSinesMatchTheReference() {
        let expected: [Int: [Float]] = [
            0: [0.038631, 0.038631, 0.038631, 0.036874, 0.033321, 0.084502,
                0.082413, 0.089988, -0.097207, -0.001570, -0.001570, -0.001570],
            3: [-0.099988, -0.099988, -0.099988, -0.099819, -0.097762, 0.077382,
                0.066915, -0.097265, -0.081206, -0.006277, -0.006277, -0.006277],
            8: [-0.041509, -0.041509, -0.041509, -0.025444, 0.008416, 0.035722,
                0.064941, -0.060568, 0.053244, -0.014089, -0.014089, -0.014089],
        ]
        let output = sines(seed: 0)
        for (harmonic, values) in expected {
            for (row, value) in zip(rows, values) {
                XCTAssertEqual(
                    output[row][harmonic], value, accuracy: 2e-4, "harmonic \(harmonic), sample \(row)")
            }
        }

        // Every sample, by the sum of their magnitudes.
        let sums: [Float] = [62.9384, 68.2363, 71.8431, 73.2517, 72.2945, 69.1551, 64.3724, 59.6592, 65.6214]
        for (harmonic, expectedSum) in sums.enumerated() {
            var sum: Float = 0
            for row in 0..<count { sum += abs(output[row][harmonic]) }
            XCTAssertEqual(sum, expectedSum, accuracy: 0.05, "harmonic \(harmonic)")
        }
    }

    /// The overtones start from a random phase, which the reference adds to the
    /// first sample of the pitch. Averaging over 300-sample frames reads samples 149
    /// and 150 of each, so the draw never reaches the output, in the reference or
    /// here: the sines are the same whatever the generator's state.
    func testSinesDoNotDependOnTheRandomPhase() {
        let first = sines(seed: 1)
        let second = sines(seed: 2)
        // Counted as samples that are not equal, so that one that is not a number
        // counts: it is equal to nothing, and `max` would pass over it.
        var different = 0
        for row in 0..<count {
            for harmonic in 0..<9 where !(first[row][harmonic] == second[row][harmonic]) {
                different += 1
            }
        }
        XCTAssertEqual(different, 0)
    }
}

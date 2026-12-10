//
//  ChatterboxSilenceTrimTests.swift
//  AudioToolMLXIntegrationTests
//
//  Where Chatterbox's silence trim starts and ends
//

import XCTest
import AudioToolTestSupport
import MLX
import ChatterboxMLXSwift

/// Hermetic: synthetic audio, no weights.
///
/// `trimSilenceLibrosa` stands in for `librosa.effects.trim`, which the reference
/// voice encoder runs on every clip before taking its mel spectrogram, so the samples
/// it keeps are the samples the speaker embedding is computed from. librosa measures
/// frames of 2048 samples centred every 512 and keeps `first * 512 ..< (last + 1) * 512`
/// for the first and last frames above the threshold.
///
/// The signals here are a tone between two stretches of digital silence, placed so that
/// which frames clear a 20 dB threshold is not in doubt: a frame either overlaps the
/// tone by at least 384 samples, which leaves it 7 dB under the loudest frame, or does
/// not overlap it at all.
final class ChatterboxSilenceTrimTests: MLXTestCase {

    /// `count` samples, silent except for a 440 Hz tone over `tone`.
    private func signal(count: Int, tone: Range<Int>) -> [Float] {
        (0..<count).map { index -> Float in
            guard tone.contains(index) else { return 0 }
            let phase = 2 * Float.pi * 440 * Float(index) / 16000
            return 0.5 * sin(phase)
        }
    }

    private func trimmed(_ samples: [Float]) -> [Float] {
        let output = trimSilenceLibrosa(MLXArray(samples), topDb: 20)
        eval(output)
        return output.asArray(Float.self)
    }

    /// Frames 30 to 95 overlap a tone over samples 16,000 ..< 48,000, so the trim
    /// keeps 30 * 512 ..< 96 * 512.
    ///
    /// The end used to be `last * 512 + 2048`, one frame length past the last frame's
    /// start: 50,688 here, 1536 samples of silence that librosa removes.
    func testTrimKeepsOneHopPastTheLastFrame() {
        let samples = signal(count: 72_000, tone: 16_000..<48_000)
        let output = trimmed(samples)
        XCTAssertEqual(output.count, 49_152 - 15_360)
        XCTAssertEqual(output, Array(samples[15_360..<49_152]))
    }

    /// Nothing is cut from an end the signal runs up to.
    func testTrimIsBoundedByTheClip() {
        let toTheEnd = signal(count: 40_000, tone: 16_000..<40_000)
        XCTAssertEqual(trimmed(toTheEnd), Array(toTheEnd[15_360...]))

        let fromTheStart = signal(count: 40_000, tone: 0..<24_000)
        // Frames 0 to 48 overlap the tone.
        XCTAssertEqual(trimmed(fromTheStart), Array(fromTheStart[..<25_088]))

        let throughout = signal(count: 40_000, tone: 0..<40_000)
        XCTAssertEqual(trimmed(throughout), throughout)
    }
}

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
///
/// The frames at either end of a clip reach half a frame past it, and librosa measures
/// them with that half as zeros. The last three tests put a quieter tone in the first
/// or last 1024 samples, where what the half is filled with decides whether the edge
/// clears the threshold. What they expect is what `librosa.effects.trim(y, top_db=20)`
/// of librosa 0.11.0 keeps of the same signals.
final class ChatterboxSilenceTrimTests: MLXTestCase {

    /// `count` samples, silent except for a 440 Hz tone at each of `tones`' levels over
    /// its range.
    private func signal(count: Int, tones: [(range: Range<Int>, amplitude: Float)]) -> [Float] {
        (0..<count).map { index -> Float in
            guard let tone = tones.first(where: { $0.range.contains(index) }) else { return 0 }
            let phase = 2 * Float.pi * 440 * Float(index) / 16000
            return tone.amplitude * sin(phase)
        }
    }

    /// `count` samples, silent except for a 440 Hz tone over `tone`.
    private func signal(count: Int, tone: Range<Int>) -> [Float] {
        signal(count: count, tones: [(tone, 0.5)])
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

    /// A tone 18.5 dB under the loudest frame fills the first 1024 samples. Half of
    /// frame 0 is the zeros before the clip, which puts the frame at -21.5 dB and under
    /// the threshold, so the trim starts at the main tone: frame 30, sample 15,360.
    ///
    /// With the clip reflected into that half, as it used to be, the frame is full of
    /// the quiet tone, measures -18.5 dB, and the trim started at sample 0.
    func testAQuietStartIsMeasuredAgainstSilence() {
        let samples = signal(count: 40_000, tones: [(0..<1_024, 0.0594), (16_000..<32_000, 0.5)])
        XCTAssertEqual(trimmed(samples), Array(samples[15_360..<33_280]))
    }

    /// The same at the other end: the last three frames hold the quiet tone and zeros
    /// past the clip, so the trim ends one hop past frame 48, at sample 25,088, where
    /// it used to run to the end of the clip.
    func testAQuietEndIsMeasuredAgainstSilence() {
        let samples = signal(count: 40_000, tones: [(8_000..<24_000, 0.5), (38_976..<40_000, 0.0594)])
        XCTAssertEqual(trimmed(samples), Array(samples[7_168..<25_088]))
    }

    /// An edge loud enough to clear the threshold from half a frame is kept: at 14 dB
    /// under the main tone a half-filled frame is at -17 dB.
    func testAnEdgeThatClearsTheThresholdHalfFilledIsKept() {
        let start = signal(count: 40_000, tones: [(0..<1_024, 0.1), (16_000..<32_000, 0.5)])
        XCTAssertEqual(trimmed(start), Array(start[..<33_280]))

        let end = signal(count: 40_000, tones: [(8_000..<24_000, 0.5), (38_976..<40_000, 0.1)])
        XCTAssertEqual(trimmed(end), Array(end[7_168...]))
    }
}

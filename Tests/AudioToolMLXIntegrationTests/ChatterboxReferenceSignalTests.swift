//
//  ChatterboxReferenceSignalTests.swift
//  AudioToolMLXIntegrationTests
//
//  The signals Chatterbox's S3Gen conditions on, against torchaudio's output
//

import XCTest
import AudioToolTestSupport
import MLX
import ChatterboxMLXSwift

/// Hermetic: generated audio, no weights.
///
/// `S3Gen.embed_ref` in PyTorch Chatterbox resamples its reference clip with
/// `torchaudio.transforms.Resample(ref_sr, rate)` at torchaudio's defaults, to 24 kHz
/// for the prompt mel and to 16 kHz for the speaker embedding and the prompt speech
/// tokens. `S3Token2Mel.referenceSignals` is that step here, and what the provider
/// tokenizes, so these hold it to stored output of torchaudio 2.6.0.
///
/// The input is a linear congruential generator, which gives both sides the same
/// samples without a file. Per case the frame count, ten samples from the start, the
/// middle and the end, and the sum of absolute values of the whole output are stored.
final class ChatterboxReferenceSignalTests: MLXTestCase {

    /// 24-bit integers from a linear congruential generator, scaled to [-1, 1). Every
    /// value is exact in `Float`.
    private func noise(_ count: Int, seed: UInt32 = 12345) -> [Float] {
        var state = seed
        return (0..<count).map { _ in
            state = state &* 1_664_525 &+ 1_013_904_223
            return Float(Int32(bitPattern: state) >> 8) / 8_388_608
        }
    }

    private struct Fixture {
        let frames: Int
        let indices: [Int]
        let values: [Float]
        let absoluteSum: Double
    }

    private func check(
        _ output: MLXArray, against fixture: Fixture,
        file: StaticString = #filePath, line: UInt = #line
    ) {
        eval(output)
        XCTAssertEqual(output.shape, [1, fixture.frames], file: file, line: line)
        guard output.shape == [1, fixture.frames] else { return }
        let samples = output[0].asArray(Float.self)
        for (index, expected) in zip(fixture.indices, fixture.values) {
            XCTAssertEqual(
                samples[index], expected, accuracy: 2e-6, "sample \(index)", file: file, line: line)
        }
        let sum = samples.reduce(0.0) { $0 + Double(abs($1)) }
        XCTAssertEqual(sum, fixture.absoluteSum, accuracy: fixture.absoluteSum * 2e-6, file: file, line: line)
    }

    /// `Resample(24000, 16000)` of 24,007 samples.
    private let from24kTo16k = Fixture(
        frames: 16005,
        indices: [0, 1, 2, 3, 8002, 8003, 8004, 16002, 16003, 16004],
        values: [
            0.13006451725959778, -0.44147634506225586, -0.8331950902938843, 0.15010029077529907,
            -0.6683705449104309, -0.09998560696840286, 0.6004652380943298,
            -0.19741153717041016, 0.8538218140602112, 0.7535565495491028,
        ],
        absoluteSum: 5931.863182229277)

    /// `Resample(44100, 24000)` of 11,027 samples.
    private let from44kTo24k = Fixture(
        frames: 6002,
        indices: [0, 1, 2, 3, 3001, 3002, 3003, 5999, 6000, 6001],
        values: [
            0.11400013417005539, -0.6217703223228455, -0.5000181198120117, 0.6378871202468872,
            0.6137298941612244, 0.6707524061203003, 0.10916942358016968,
            -0.4727192521095276, 0.442364364862442, 0.197068989276886,
        ],
        absoluteSum: 1978.0294141324748)

    /// `Resample(44100, 16000)` of 11,027 samples.
    private let from44kTo16k = Fixture(
        frames: 4001,
        indices: [0, 1, 2, 3, 2000, 2001, 2002, 3998, 3999, 4000],
        values: [
            -0.07274977117776871, -0.5477953553199768, 0.19469331204891205, -0.5502901673316956,
            0.7476736903190613, 0.6515999436378479, 0.19201071560382843,
            0.19583706557750702, -0.0004355010169092566, 0.16372279822826385,
        ],
        absoluteSum: 1090.4501027531078)

    func testNoiseGenerator() {
        let expected: [Float] = [0.04080533981323242, 0.033095598220825195, -0.9136884212493896, -0.7301919460296631]
        XCTAssertEqual(noise(4), expected)
    }

    /// The provider's case: a 24 kHz clip. The 16 kHz signal is torchaudio's, and the
    /// 24 kHz one is the clip itself.
    func testAt24kHzTheSixteenIsTorchaudiosAndTheTwentyFourIsTheClip() {
        let clip = noise(24007)
        let signals = S3Token2Mel.referenceSignals(MLXArray(clip), ref_sr: 24000)
        check(signals.wav16, against: from24kTo16k)

        eval(signals.wav24)
        XCTAssertEqual(signals.wav24.shape, [1, 24007])
        XCTAssertEqual(signals.wav24[0].asArray(Float.self), clip)
    }

    /// At any other rate both signals come from the clip, not one from the other.
    func testAtAnotherRateBothAreResampledFromTheClip() {
        let signals = S3Token2Mel.referenceSignals(MLXArray(noise(11027)), ref_sr: 44100)
        check(signals.wav24, against: from44kTo24k)
        check(signals.wav16, against: from44kTo16k)
    }

    /// A batch is resampled row by row: each row is what it would be alone.
    func testRowsOfABatchAreResampledAlone() {
        let first = noise(24007)
        let second = noise(24007, seed: 99)
        let batch = stacked([MLXArray(first), MLXArray(second)], axis: 0)
        let signals = S3Token2Mel.referenceSignals(batch, ref_sr: 24000)
        eval(signals.wav16)
        XCTAssertEqual(signals.wav16.shape, [2, 16005])

        check(signals.wav16[0].expandedDimensions(axis: 0), against: from24kTo16k)
        let alone = S3Token2Mel.referenceSignals(MLXArray(second), ref_sr: 24000).wav16
        eval(alone)
        XCTAssertEqual(signals.wav16[1].asArray(Float.self), alone[0].asArray(Float.self))
    }

    /// The entry point is the same resampler, for a caller with one channel in hand.
    func testResampleAudioTorchaudioIsTheSameResampler() {
        let clip = MLXArray(noise(24007))
        let direct = resampleAudioTorchaudio(clip, origSR: 24000, targetSR: 16000)
        check(direct.expandedDimensions(axis: 0), against: from24kTo16k)

        let unchanged = resampleAudioTorchaudio(clip, origSR: 16000, targetSR: 16000)
        eval(unchanged)
        XCTAssertEqual(unchanged.asArray(Float.self), clip.asArray(Float.self))
    }
}

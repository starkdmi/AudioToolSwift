//
//  ChatterboxConditioningSignalTests.swift
//  AudioToolMLXIntegrationTests
//
//  The two signals Chatterbox prepares from a reference clip, against librosa's output
//

import XCTest
import AudioToolTestSupport
import MLX
import ChatterboxMLXSwift

/// Hermetic: generated audio, no weights.
///
/// `prepare_conditionals` in PyTorch Chatterbox loads a reference clip with
/// `librosa.load(path, sr: 24000)` and resamples the result to 16 kHz with
/// `librosa.resample`. `conditioningSignals` is that step here, and these hold it to
/// stored output of librosa 0.11.0 for the same samples, which come from a linear
/// congruential generator so that neither side needs a file.
///
/// librosa resamples with soxr. What stands in for it is a filter designed to soxr's
/// published specification, so the two agree closely and not to the last bit. Each
/// case stores the frame count, which must be equal, and 36 samples spread over the
/// middle 80% of the signal, which the port's must be within 45 dB of. On this noise
/// they are 50 to 54 dB apart. The single `kaiser_best` conversion from the file's
/// rate that this replaced is 16 to 17 dB from the same samples.
final class ChatterboxConditioningSignalTests: MLXTestCase {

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
        let values: [Float]

        /// 36 indices from 10% to 90% of the signal, as `numpy.linspace` places them.
        var indices: [Int] {
            let first = Double(frames) * 0.1
            let step = (Double(frames) * 0.9 - first) / 35
            return (0..<36).map { Int(Double($0) * step + first) }
        }
    }

    /// Energy of the stored samples over the energy of the difference, in dB.
    private func distance(_ signal: MLXArray, from fixture: Fixture) -> Double {
        let samples = signal.asArray(Float.self)
        var reference = 0.0
        var difference = 0.0
        for (index, expected) in zip(fixture.indices, fixture.values) {
            reference += Double(expected) * Double(expected)
            let delta = Double(samples[index]) - Double(expected)
            difference += delta * delta
        }
        return 10 * log10(reference / max(difference, 1e-30))
    }

    private func check(
        _ signal: MLXArray, against fixture: Fixture, closerThan closeness: Double = 45,
        file: StaticString = #filePath, line: UInt = #line
    ) {
        eval(signal)
        XCTAssertEqual(signal.shape, [fixture.frames], file: file, line: line)
        guard signal.shape == [fixture.frames] else { return }
        XCTAssertGreaterThan(distance(signal, from: fixture), closeness, file: file, line: line)
    }

    // MARK: - 44.1 kHz, 11,027 samples

    private let from44kAt24k = Fixture(
        frames: 6002,
        values: [
            0.424426734, 0.190991372, -0.516157031, -0.329087824, 0.239786327, 0.0507948101,
            0.793484569, -0.690780878, -0.0802333504, -0.390853256, 0.0527609363, -0.799380422,
            -0.550331593, -0.569164395, 0.157295421, 0.363687813, -0.432027429, -0.714404166,
            -0.472765207, 0.199441627, -0.0516009033, 0.38886261, 0.257363141, 0.511120915,
            0.00432610512, -0.707666516, -0.493477553, 0.352218062, -0.137963355, 0.465030164,
            0.387316883, -0.0314606652, 0.0834851265, -0.117464349, -0.548903525, -0.345965385,
        ])

    private let from44kAt16k = Fixture(
        frames: 4002,
        values: [
            0.403865337, -0.337534279, -0.0845410302, 0.169470817, 0.17924723, 0.316459686,
            0.788473368, -0.862041593, -0.2073237, -0.483691722, -0.165710062, -0.571259737,
            -0.227448046, -0.327335268, -0.467270672, 0.307524323, -0.277105004, -0.363425523,
            -0.164436221, -0.159822702, 0.143511787, 0.28709203, 0.477960408, 0.0921991765,
            -0.279372692, 0.441204607, -0.461880177, -0.15051049, 0.22398378, 0.358475119,
            -0.391270846, -0.0135323871, 0.0763952434, 0.166763484, -0.122813754, -0.326434553,
        ])

    // MARK: - 16 kHz, 8,003 samples

    private let from16kAt24k = Fixture(
        frames: 12005,
        values: [
            -0.0987067819, 0.469516575, -0.600898445, 0.441727042, 0.837608337, -0.629208565,
            -0.497676522, 0.87629509, 0.0258024931, -0.251148373, 0.457857072, -0.534197509,
            -0.357511312, 0.699800849, 0.305613101, 0.591745794, 0.500811577, -0.401516765,
            0.574580014, -0.610267937, 0.16858834, 0.702899814, 0.737713218, -0.246542722,
            -0.815728426, 0.144043446, -0.795713365, 0.52465409, 0.651179373, -0.0124129951,
            -0.861924767, 0.213016927, 0.465690732, 0.693886638, -0.165982723, 0.0750709772,
        ])

    private let from16kAt16k = Fixture(
        frames: 8004,
        values: [
            -0.0986903906, 0.610865891, -0.552763224, 0.872711897, 0.85663271, -0.567980647,
            -0.255895257, 0.898401022, 0.0294712633, -0.635145664, 0.304783762, -0.534454584,
            0.0902270526, 0.663407326, 0.0996168107, 0.595070541, 0.60745728, -0.369433433,
            0.737189531, -0.631959438, -0.0404292494, 0.463593781, 0.635548174, -0.943825245,
            -1.04567134, -0.216416702, 0.61556083, -0.613861918, 0.625325084, 0.0977526009,
            -0.882829964, -0.365195274, 0.459903359, 0.67783463, -0.157834604, 0.438275635,
        ])

    // MARK: - 24 kHz, 12,007 samples

    private let from24kAt16k = Fixture(
        frames: 8005,
        values: [
            -0.772550523, 0.66212368, 0.414678812, 0.019602105, 0.21909073, 0.672429085,
            0.535276771, -0.0922374427, 0.169067204, 0.368024647, 0.0044503063, -0.369599104,
            -0.585928738, 0.0337450132, 0.713547945, -0.419049472, -0.0589483231, 0.295835584,
            0.694719136, -0.369534045, 0.546407819, 0.357111931, 0.334475577, -0.283437788,
            0.214551151, 0.182913721, -0.204912901, -0.127751231, 0.362652123, 0.70835799,
            -0.76773423, 0.801613867, -0.615795672, -0.400012821, -0.000804454088, -0.472625911,
        ])

    /// Down twice: 44.1 kHz to 24 kHz, and that to 16 kHz.
    func testAFileAboveTwentyFourKilohertz() {
        let signals = conditioningSignals(MLXArray(noise(11027)), sampleRate: 44100)
        check(signals.wav24, against: from44kAt24k)
        check(signals.wav16, against: from44kAt16k)
    }

    /// Up and back down: a 16 kHz file reaches the 16 kHz models through 24 kHz, and
    /// is not the file's own samples when it gets there.
    func testAFileBelowTwentyFourKilohertz() {
        let signals = conditioningSignals(MLXArray(noise(8003)), sampleRate: 16000)
        check(signals.wav24, against: from16kAt24k)
        check(signals.wav16, against: from16kAt16k)
    }

    /// At S3Gen's own rate the 24 kHz signal is the file.
    func testAFileAtTwentyFourKilohertz() {
        let clip = noise(12007)
        let signals = conditioningSignals(MLXArray(clip), sampleRate: 24000)
        eval(signals.wav24)
        XCTAssertEqual(signals.wav24.asArray(Float.self), clip)
        check(signals.wav16, against: from24kAt16k)
    }

    /// The 16 kHz signal is made from the 24 kHz one, as the reference makes it, and
    /// not from the file. From 44.1 kHz the two do not even have the same length:
    /// librosa's 4,002 frames come from rounding up twice.
    func testSixteenKilohertzComesFromTwentyFour() {
        let clip = MLXArray(noise(11027))
        let signals = conditioningSignals(clip, sampleRate: 44100)
        let fromTwentyFour = resampleAudioSoxrHQ(signals.wav24, origSR: 24000, targetSR: 16000)
        let fromTheFile = resampleAudioSoxrHQ(clip, origSR: 44100, targetSR: 16000)
        eval(signals.wav16, fromTwentyFour, fromTheFile)

        XCTAssertEqual(signals.wav16.asArray(Float.self), fromTwentyFour.asArray(Float.self))
        XCTAssertEqual(fromTheFile.shape, [4001])
    }
}

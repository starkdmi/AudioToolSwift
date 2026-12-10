//
//  ResamplingPreferenceTests.swift
//  AudioToolMLXIntegrationTests
//
//  Each provider must declare the resampler its reference uses. No weights needed.
//

import XCTest
import AudioToolCore
import AudioToolCoreML
import AudioToolTestSupport
import AudioUtils
@testable import AudioTool
@testable import AudioToolMLX

/// Which resampler each model wants at the facade's edge.
///
/// `preferredResamplingQuality` defaults to `.kaiserBest`, a band-limited sinc, which
/// is what a provider gets when nobody has checked it against its reference.
///
/// For the models whose references *have* been read, this pins the answer, so
/// dropping a declaration shows up here instead of as a quiet change in output the
/// next time someone runs the benchmarks.
///
/// Not an `IntegrationTestCase`: constructing a provider does not load weights.
final class ResamplingPreferenceTests: XCTestCase {

    /// Only the models with a *Swift* reference declare a preference. Those three
    /// have an unambiguous answer: their standalone generators ask AVAudioConverter
    /// for the Mastering algorithm at maximum quality, which is exactly what `.high`
    /// does, so the declaration reproduces behaviour rather than choosing it.
    ///
    /// | Provider        | Swift reference                                            |
    /// | --------------- | ---------------------------------------------------------- |
    /// | MossFormer2 SR  | `mossformer2_sr_mlx_swift/Sources/Generate/main.swift:29`   |
    /// | MossFormer2 SS  | `mosforrmer2_ss_mlx_swift/Sources/Generate/main.swift:155`  |
    /// | USS             | AVAudioConverter Mastering, quality `.max`                  |
    func testProvidersWithASwiftReferenceDeclareIt() {
        let declared: [(name: String, quality: AudioToolCore.ResamplingQuality)] = [
            ("MossFormer2SR48K", MossFormer2SR48KProvider(precision: .fp32).preferredResamplingQuality),
            ("MossFormer2SS", MossFormer2SSProvider(model: .twoSpeaker).preferredResamplingQuality),
        ]

        for (name, quality) in declared {
            XCTAssertEqual(quality, .high,
                           "\(name)'s standalone generator asks for AVAudioConverter Mastering at maximum quality; `.high` is how that is spelled here")
        }
    }

    /// The three enhancers of ClearerVoice-Studio declare the resampler that project
    /// reads every input with: `librosa.resample` at its default, which is soxr's HQ
    /// preset in the librosa it pins. `.soxrHQSpecification` is the design built from
    /// that preset's published specification.
    ///
    /// MossFormer2 SE and FRCRN declared `.auto` before, because their Swift
    /// generators construct `AudioLoader` without naming a method, and an earlier
    /// version of this comment gave `scipy.signal.resample` as MossFormer2 SE's
    /// Python reference. The released pipeline does not use it.
    func testClearerVoiceEnhancersDeclareTheirPipelinesResampler() {
        let declared: [(name: String, quality: AudioToolCore.ResamplingQuality)] = [
            ("MossFormer2SE48K", MossFormer2SE48KProvider(precision: .fp32).preferredResamplingQuality),
            ("FRCRNSE16K", FRCRNSE16KProvider(weightsPath: "/nonexistent").preferredResamplingQuality),
        ]

        for (name, quality) in declared {
            XCTAssertEqual(quality, .soxrHQSpecification,
                           "\(name)'s pipeline resamples with librosa's default, soxr HQ")
        }
    }

    /// The CoreML enhancer is the third. Apart from the others because building it
    /// creates an MLX array.
    func testMossFormerGANDeclaresItsPipelinesResampler() throws {
        try XCTSkipUnless(!TestGate.skipMLXTests, TestGate.mlxDisabled)
        XCTAssertEqual(
            MossFormerGANCoreMLProvider(modelPath: "/nonexistent").preferredResamplingQuality,
            .soxrHQSpecification,
            "MossFormerGAN's pipeline resamples with librosa's default, soxr HQ")
    }

    /// Demucs declares `.auto`, because its generator constructs `AudioLoader` with
    /// `targetSampleRate: 44100` and names no resampling method.
    ///
    /// `.auto` is a band-limited sinc in both directions. It is not what the loader
    /// did when that generator was written - Catmull-Rom upward, AVAudioConverter
    /// `Normal` downward - which it used to copy: neither of those is flat in the
    /// band, and no Python reference resamples with either.
    ///
    /// What the declaration still records is that the port did not name Mastering.
    /// An earlier pass set it to `.high` on the reasoning that its Python reference,
    /// `torchaudio.transforms.Resample`, is anti-aliased and Mastering is therefore
    /// the closest match; nothing in the port supports that choice over any other
    /// band-limited filter.
    func testDemucsDeclaresTheLoaderDefault() {
        XCTAssertEqual(
            DemucsProvider(weightsDirectory: "/nonexistent").preferredResamplingQuality, .auto,
            "Demucs's generator leaves AudioLoader at its default, so `.auto` is its declaration - `.high` would be a guess the port does not make")
    }

    /// `.soxrHQSpecification` is SwiftAudio's design of that name in the polyphase
    /// engine, cut to this package's frame count, in both directions.
    func testSoxrHQSpecificationIsSwiftAudiosDesign() throws {
        let samples = (0..<4801).map { index -> Float in
            let t = Float(index) / 48000
            return 0.4 * sin(2 * Float.pi * 440 * t) + 0.2 * sin(2 * Float.pi * 6900 * t)
        }
        let input = AudioBuffer(samples: samples, sampleRate: 48000, channels: 1)

        let down = try input.resampled(to: 16000, quality: .soxrHQSpecification)
        let engineDown = resamplePolyphase(samples, fromRate: 48000, toRate: 16000, design: .soxrHQSpecification)
        XCTAssertEqual(down.frameCount, 1600)
        XCTAssertEqual(engineDown.count, 1601)
        XCTAssertEqual(down.samples, Array(engineDown.prefix(1600)))

        let up = try down.resampled(to: 44100, quality: .soxrHQSpecification)
        let engineUp = resamplePolyphase(down.samples, fromRate: 16000, toRate: 44100, design: .soxrHQSpecification)
        XCTAssertEqual(up.frameCount, 4410)
        XCTAssertEqual(up.samples, Array(engineUp.prefix(4410)))

        XCTAssertNotEqual(down.samples, try input.resampled(to: 16000, quality: .kaiserBest).samples)
    }

    /// `.auto` is band-limited in both directions, which is what separates it from
    /// `.balanced`, and it is not Mastering.
    ///
    /// It used to be `.balanced` going up, sample for sample, and this test required
    /// that.
    func testAutoIsBandLimitedInBothDirections() throws {
        let rate = 48000
        let samples = (0..<rate).map { i -> Float in
            let t = Float(i) / Float(rate)
            var sum: Float = 0
            for frequency in stride(from: Float(200), to: Float(22000), by: 700) {
                sum += sin(2 * Float.pi * frequency * t)
            }
            return sum / 32
        }
        let input = AudioBuffer(samples: samples, sampleRate: rate, channels: 1)

        func rms(_ values: [Float]) -> Float {
            sqrt(values.reduce(0) { $0 + $1 * $1 } / Float(max(values.count, 1)))
        }
        func difference(_ a: AudioBuffer, _ b: AudioBuffer) -> Float {
            let n = min(a.samples.count, b.samples.count)
            return rms((0..<n).map { a.samples[$0] - b.samples[$0] }) / max(rms(b.samples), 1e-9)
        }

        // Downsampling: the input has content to 22 kHz, and interpolation alone
        // folds all of it into the band.
        let autoDown = try input.resampled(to: 16000, quality: .auto)
        let cubicDown = try input.resampled(to: 16000, quality: .balanced)
        let masteringDown = try input.resampled(to: 16000, quality: .high)

        XCTAssertGreaterThan(difference(autoDown, cubicDown), 0.1,
                             "`.auto` should not be cubic on the way down - that is the aliasing it exists to avoid")
        XCTAssertGreaterThan(difference(autoDown, masteringDown), 0.01,
                             "`.auto` should not be Mastering either; the two filters end the band in different places")

        // Upsampling: interpolation alone leaves an image of the whole band above the
        // old Nyquist frequency.
        let narrow = try input.resampled(to: 16000, quality: .auto)
        let autoUp = try narrow.resampled(to: 48000, quality: .auto)
        let cubicUp = try narrow.resampled(to: 48000, quality: .balanced)
        XCTAssertEqual(autoUp.samples.count, cubicUp.samples.count)
        XCTAssertGreaterThan(difference(autoUp, cubicUp), 0.1,
                             "`.auto` should not be cubic on the way up either")

        // And it is the default's filter, in both directions.
        XCTAssertEqual(autoDown.samples, try input.resampled(to: 16000, quality: .kaiserBest).samples)
        XCTAssertEqual(autoUp.samples, try narrow.resampled(to: 48000, quality: .kaiserBest).samples)
    }
}

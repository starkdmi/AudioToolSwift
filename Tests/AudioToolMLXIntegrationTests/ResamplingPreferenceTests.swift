//
//  ResamplingPreferenceTests.swift
//  AudioToolMLXIntegrationTests
//
//  Each provider must declare the resampler its reference uses. No weights needed.
//

import XCTest
import AudioToolCore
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
        let declared: [(name: String, quality: ResamplingQuality)] = [
            ("MossFormer2SR48K", MossFormer2SR48KProvider(precision: .fp32).preferredResamplingQuality),
            ("MossFormer2SS", MossFormer2SSProvider(model: .twoSpeaker).preferredResamplingQuality),
        ]

        for (name, quality) in declared {
            XCTAssertEqual(quality, .high,
                           "\(name)'s standalone generator asks for AVAudioConverter Mastering at maximum quality; `.high` is how that is spelled here")
        }
    }

    /// The rest declare `.auto`, because their generators construct `AudioLoader`
    /// without naming a resampling method.
    ///
    /// | Provider        | Swift reference                                             |
    /// | --------------- | ----------------------------------------------------------- |
    /// | MossFormer2 SE  | `starkdmi/mossformer_se_mlx` swift/Sources/Generate           |
    /// | Demucs          | Demucs MLX generator, `targetSampleRate: 44100`              |
    /// | FRCRN           | FRCRN generator, `normalizationMode: .none`                  |
    ///
    /// `.auto` is a band-limited sinc in both directions. It is not what the loader
    /// did when those generators were written - Catmull-Rom upward, AVAudioConverter
    /// `Normal` downward - which it used to copy: neither of those is flat in the
    /// band, and no Python reference resamples with either.
    ///
    /// What the declaration still records is that none of these three ports named
    /// Mastering. An earlier pass set them to `.high` on the reasoning that their
    /// Python references (`scipy.signal.resample`, `torchaudio.transforms.Resample`)
    /// are anti-aliased and Mastering is therefore the closest match; nothing in the
    /// ports supports that choice over any other band-limited filter.
    func testProvidersMatchingTheLoaderDefaultDeclareAuto() {
        let auto: [(name: String, quality: ResamplingQuality)] = [
            ("MossFormer2SE48K", MossFormer2SE48KProvider(precision: .fp32).preferredResamplingQuality),
            ("FRCRNSE16K", FRCRNSE16KProvider(weightsPath: "/nonexistent").preferredResamplingQuality),
            ("Demucs", DemucsProvider(weightsDirectory: "/nonexistent").preferredResamplingQuality),
        ]

        for (name, quality) in auto {
            XCTAssertEqual(quality, .auto,
                           "\(name)'s generator leaves AudioLoader at its default, so `.auto` is its declaration - `.high` would be a guess the port does not make")
        }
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

//
//  ChatterboxVocoderParityTests.swift
//  AudioToolMLXIntegrationTests
//
//  Chatterbox's vocoder with its weights, against PyTorch Chatterbox's own
//

import XCTest
import AudioToolTestSupport
import MLX
import MLXNN
@testable import ChatterboxMLXSwift

/// Needs the model. Point it at a directory that holds the checkpoint:
///
/// ```bash
/// AUDIOTOOL_CHATTERBOX_WEIGHTS=/path/chatterbox \
///   RUN_INTEGRATION_TESTS=1 swift test --filter ChatterboxVocoderParityTests
/// ```
///
/// The vocoder turns a mel spectrogram and an excitation signal into a waveform, and
/// given both it is deterministic. Here both come from formulas, so that neither side
/// needs a file: a mel that tilts down across its 80 bins and sways in time, and a
/// 150 Hz sine as the excitation, at a level that keeps the output clear of the
/// vocoder's limiter. The expected values are every 500th sample of what PyTorch
/// Chatterbox's `HiFTGenerator.decode` returns for them with the published weights at
/// full precision (Chatterbox 0.1.7, torch 2.6.0, CPU).
///
/// With the fp16 checkpoint the port is 52.7 dB from those samples. PyTorch itself,
/// with its vocoder's weights rounded to 16 bits, is 54 to 61 dB from its own
/// full-precision output on eight spoken utterances, so a floor of 45 dB leaves room
/// for rounding and none for a difference in the computation: with the slope of the
/// upsampling stages in front of the output layer the port was at 24.1 dB here.
final class ChatterboxVocoderParityTests: IntegrationTestCase {

    private static let frames = 50
    private static let samplesPerFrame = 480

    /// PyTorch's waveform at samples 240, 740, 1240, ... of 24,000.
    private static let expected: [Float] = [
        0.000555490435, 0.00887490064, 0.00604387885, 0.0091945678, 0.0158911794, -0.0328643732,
        -0.0586793385, -0.022228241, -0.087543197, 0.0794979632, -0.0248385277, 0.0135768503,
        -0.042604845, -0.000178168222, 0.042281542, 0.0138162775, -0.0541767292, -0.0302238315,
        -0.0972742066, -0.0416883416, 0.0928453207, 0.0869014338, 0.0239822064, -0.0673651844,
        -0.0467675142, 0.165623844, -0.0855521187, -0.0844664574, 0.061459098, -0.0847819671,
        0.0399001986, 0.0512674563, -0.0424852781, 0.0936569273, -0.0396961831, 0.0342574716,
        -0.0368484706, 0.005469481, -0.0192447361, -0.00880583096, 0.0053085289, 0.0127434479,
        -0.0231130272, -0.0422183685, 0.00352145243, -0.0194179118, 0.0114475749, 0.000744339079,
    ]

    private func modelDirectory() throws -> URL {
        let variable = "AUDIOTOOL_CHATTERBOX_WEIGHTS"
        guard let path = ProcessInfo.processInfo.environment[variable],
              FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set \(variable) to a Chatterbox model directory to run this suite")
        }
        return URL(fileURLWithPath: path, isDirectory: true)
    }

    /// The vocoder as the provider builds it, with the checkpoint's weights for it.
    private func loadVocoder() throws -> HiFTGenerator {
        let checkpoint = try modelDirectory().appendingPathComponent("model.safetensors")
        let prefix = "s3gen.mel2wav."
        let vocoder = HiFTGenerator()
        let own = Set(vocoder.parameters().flattened().map { $0.0 })

        var weights: [String: MLXArray] = [:]
        for (key, value) in try MLX.loadArrays(url: checkpoint) where key.hasPrefix(prefix) {
            let name = String(key.dropFirst(prefix.count))
            if own.contains(name) { weights[name] = value }
        }
        // The analysis window is computed, not stored; everything else has to be there.
        let missing = own.subtracting(weights.keys).subtracting(["stft_window"]).sorted()
        XCTAssertEqual(missing, [], "parameters the checkpoint does not hold")

        try vocoder.update(
            parameters: NestedDictionary<String, MLXArray>.unflattened(weights),
            verify: [.shapeMismatch]
        )
        vocoder.train(false)
        return vocoder
    }

    /// 80 bins by 50 frames, bin after bin as PyTorch lays `[1, 80, 50]` out.
    private func mel() -> MLXArray {
        var values: [Float] = []
        values.reserveCapacity(80 * Self.frames)
        for bin in 0..<80 {
            for frame in 0..<Self.frames {
                let sway = 1.5 * sin(0.21 * Double(frame) + 0.13 * Double(bin))
                values.append(Float(-6.0 - 0.03 * Double(bin) + sway))
            }
        }
        return MLXArray(values, [1, 80, Self.frames])
    }

    /// One second of a 150 Hz sine at the vocoder's 24 kHz.
    private func excitation() -> MLXArray {
        let count = Self.frames * Self.samplesPerFrame
        let step = 2 * Double.pi * 150 / 24000
        let values = (0..<count).map { Float(0.04 * sin(step * Double($0))) }
        return MLXArray(values, [1, 1, count])
    }

    func testWaveformIsPyTorchsToWithinRounding() throws {
        let vocoder = try loadVocoder()
        let wav = vocoder.decode(x: mel(), s: excitation()).asType(.float32)
        let samples = wav.asArray(Float.self)
        XCTAssertEqual(samples.count, Self.frames * Self.samplesPerFrame)
        guard samples.count == Self.frames * Self.samplesPerFrame else { return }

        var signal = 0.0
        var difference = 0.0
        for (index, reference) in Self.expected.enumerated() {
            let own = Double(samples[240 + 500 * index])
            signal += Double(reference) * Double(reference)
            difference += (Double(reference) - own) * (Double(reference) - own)
        }
        let closeness = 10 * log10(signal / max(difference, 1e-30))
        XCTAssertGreaterThan(closeness, 45, "dB between the port's samples and PyTorch's")
    }
}

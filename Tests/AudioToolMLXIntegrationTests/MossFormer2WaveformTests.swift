//
//  MossFormer2WaveformTests.swift
//  AudioToolMLXIntegrationTests
//
//  Every output sample against ClearerVoice-Studio. See Docs/audio-parity.md.
//

import Foundation
import XCTest
import AudioToolCore
@testable import AudioToolMLX
@preconcurrency import MLX
@testable import Mossformer2MLXSwift

private func floats(_ url: URL) throws -> [Float] {
    let data = try Data(contentsOf: url)
    guard data.count.isMultiple(of: MemoryLayout<Float>.size) else {
        throw CocoaError(.fileReadCorruptFile)
    }
    return data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
}

extension MossFormer2LongAudioModelTests {
    func testSharedDitherStages() async throws {
        let directory = try referenceDirectory()
        let pipeline = try await loadPipeline()
        let samples = try floats(directory.appendingPathComponent("input.f32"))
        let draws = try floats(directory.appendingPathComponent("noise-496-0.f32"))
        guard samples.count >= 192_000, draws.count == 496 * 1920 else {
            return XCTFail("Invalid four-second fixture")
        }
        let scaled = MLXArray(Array(samples.prefix(192_000))) * MossFormer2Pipeline.MAX_WAV_VALUE
        let banks = try MossFormer2Pipeline.filterbanks(
            scaled, args: pipeline.configuration.args.fbankArgs,
            ditherSamples: MLXArray(draws).reshaped(496, 1920))
        let features = try MossFormer2Pipeline.features(from: banks)
        let mask = try XCTUnwrap(pipeline.model(features).last)
        func check(_ tensor: MLXArray, _ name: String, minimum: Double) throws {
            let actual = tensor.asArray(Float.self)
            let expected = try floats(directory.appendingPathComponent("\(name).f32"))
            guard actual.count == expected.count else { return XCTFail("Incorrect \(name) size") }
            var power = 0.0
            var error = 0.0
            var peak = 0.0
            for i in actual.indices {
                let ref = Double(expected[i])
                let diff = Double(actual[i]) - ref
                guard diff.isFinite else { return XCTFail("Non-finite \(name)") }
                power += ref * ref
                error += diff * diff
                peak = max(peak, abs(diff))
            }
            let snr = 10 * log10(power / max(error, 1e-30))
            print("SE shared dither \(name) max=\(peak) SNR=\(snr) dB")
            XCTAssertGreaterThan(snr, minimum)
        }
        try check(features, "features", minimum: 110)
        try check(mask, "mask", minimum: 80)

        // The first dither-only frame used to pick up energy from its neighbor.
        let loud = try floats(directory.appendingPathComponent("loud.f32"))
        let noise = try floats(directory.appendingPathComponent("noise-496-9.f32"))
        guard loud.count == 1_440_000, noise.count == 496 * 1920 else {
            return XCTFail("Invalid loud-noise fixture")
        }
        let final = Array(loud.suffix(144_000)) + [Float](repeating: 0, count: 48_000)
        let padded = try MossFormer2Pipeline.filterbanks(
            MLXArray(final) * MossFormer2Pipeline.MAX_WAV_VALUE, args: pipeline.configuration.args.fbankArgs,
            ditherSamples: MLXArray(noise).reshaped(496, 1920))
        let expected = try floats(directory.appendingPathComponent("padded-banks.f32"))
        let actual = padded[375].asArray(Float.self)
        guard actual.count == 60, expected.count == 60 else { return XCTFail("Expected 60 mel bins") }
        let errors = zip(actual, expected).map { abs($0 - $1) }
        XCTAssertTrue(errors.allSatisfy(\.isFinite))
        let peak = try XCTUnwrap(errors.max())
        print("SE padded frame 375 max=\(peak)")
        XCTAssertLessThanOrEqual(peak, 1e-4)
    }

    func testWholeWaveformFP32() async throws {
        let directory = try referenceDirectory()
        try await compareWaveforms(directory: directory, path: weightsPath(), precision: .fp32)
    }

    func testWholeWaveformFP16() async throws {
        let directory = try referenceDirectory()
        guard let path = ProcessInfo.processInfo.environment["AUDIOTOOL_MOSSFORMER2_SE_FP16_WEIGHTS"] else {
            throw XCTSkip("Set AUDIOTOOL_MOSSFORMER2_SE_FP16_WEIGHTS to report FP16 errors")
        }
        try await compareWaveforms(directory: directory, path: path, precision: .fp16)
    }

    private func referenceDirectory() throws -> URL {
        guard let path = ProcessInfo.processInfo.environment["AUDIOTOOL_MOSSFORMER2_SE_REFERENCE"] else {
            throw XCTSkip("Generate reference data with Scripts/mossformer2-reference.py")
        }
        return URL(fileURLWithPath: path)
    }

    private func compareWaveforms(directory: URL, path: String, precision: ModelPrecision) async throws {
        let source = try floats(directory.appendingPathComponent("input.f32"))
        let noise: MossFormer2Pipeline.DitherSource = { frames, pass in
            let url = directory.appendingPathComponent("noise-\(frames)-\(pass).f32")
            let draws = try floats(url)
            guard draws.count == frames * 1920 else { throw CocoaError(.fileReadCorruptFile) }
            return MLXArray(draws).reshaped(frames, 1920)
        }
        let lengths = [
            192_000, 192_001, 192_192, 192_383, 475_200, 480_000, 960_000, 960_001,
            984_000, 1_044_000, 1_056_000, 1_200_000, 1_440_000, 5_760_000,
        ]
        let gridEnds = [1_056_000, 1_200_000]
        guard source.count >= 5_760_000 else { return XCTFail("Expected at least 120 seconds of audio") }
        let file = try outputDirectory().appendingPathComponent("reference-input.wav")
        for policy in [MossFormer2TailPolicy.complete, .upstream] {
            let pipeline = policy == .complete ? MossFormer2Pipeline()
                : MossFormer2Pipeline(configuration: PipelineConfiguration(tailPolicy: policy))
            pipeline.ditherSource = noise
            try pipeline.loadWeights(from: path)
            let provider = MossFormer2SE48KProvider(
                weightsPath: path, precision: precision, tailPolicy: policy, ditherSource: noise)
            try await provider.load()
            let regular = policy == .complete ? lengths : gridEnds
            let cases = [(1_440_000, true)] + regular.map { ($0, false) }
            for (count, loud) in cases {
                let plus = policy == .complete && gridEnds.contains(count) ? 1 : 0
                let name = loud ? "loud.pt" : "\(count)-\(plus).pt"
                let expected = try floats(directory.appendingPathComponent(name))
                let samples = loud ? try floats(directory.appendingPathComponent("loud.f32")) : Array(source.prefix(count))
                guard samples.count == count, expected.count == count else { return XCTFail("Invalid \(name)") }
                let input = AudioBuffer(samples: samples, sampleRate: 48_000, channels: 1)
                let array = MLXArray(samples)
                try pipeline.audioSaver.save(array, to: file.path)
                let single = try pipeline.enhanceAudio(from: file.path).asArray(Float.self)
                // Check both rows against independent decodes, including two different
                // 30 s recordings and mixed lengths in both orders.
                let otherCount = loud ? count : (count == 192_000 ? 475_200 : 192_000)
                let other = MLXArray(Array(source.prefix(otherCount)))
                let otherExpected = try floats(directory.appendingPathComponent("\(otherCount)-0.pt"))
                let batch = try pipeline.enhanceAudioArrayBatch([other, array])
                let buffered = try await provider.process(input).samples
                var streamed: [Float] = []
                for try await chunk in provider.processStream(input) {
                    streamed.append(contentsOf: chunk.samples)
                }
                let label = "\(precision) \(count) plus=\(plus) \(loud ? "loud" : "input") \(policy)"
                guard batch.count == 2 else { return XCTFail("Expected two recordings") }
                XCTAssertEqual(otherExpected.count, otherCount)
                func compare(_ actual: [Float], to reference: [Float], name: String) {
                    guard actual.count == reference.count else {
                        return XCTFail("\(label) \(name) length mismatch")
                    }
                    var peak: Float = 0
                    for index in actual.indices {
                        let difference = abs(actual[index] - reference[index])
                        guard difference.isFinite else { return XCTFail("\(label) \(name) non-finite sample") }
                        peak = max(peak, difference)
                    }
                    let line = "SE waveform \(label) \(name) max=\(peak)\n"
                    FileHandle.standardError.write(Data(line.utf8))
                    if precision == .fp32 { XCTAssertLessThanOrEqual(peak, 1e-5, "\(label) \(name)") }
                }
                compare(single, to: expected, name: "pipeline")
                compare(batch[0].asArray(Float.self), to: otherExpected, name: "batch-first")
                compare(batch[1].asArray(Float.self), to: expected, name: "batch")
                compare(buffered, to: expected, name: "provider")
                compare(streamed, to: expected, name: "stream")
                // Separate GPU executions can round differently even with identical noise.
                compare(streamed, to: buffered, name: "stream-vs-provider")
            }
            await provider.unload()
        }
    }
}

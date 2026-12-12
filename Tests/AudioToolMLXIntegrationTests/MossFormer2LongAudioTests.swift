//
//  MossFormer2LongAudioTests.swift
//  AudioToolMLXIntegrationTests
//
//  Coverage at the end of the standalone and batch SE pipelines.
//

import XCTest
import AudioToolCore
import AudioToolMLX
@preconcurrency import MLX
@testable import Mossformer2MLXSwift

final class MossFormer2LongAudioTests: MLXTestCase {
    func testKeptRangesTileTheInputExactly() {
        // Seven windows reach 22 s. Crossing the old 21.5 s trim point
        // by even one sample used to cost an eighth full model pass.
        let cases = [
            (960_001, 7), (1_031_999, 7), (1_032_000, 7), (1_032_001, 7),
            (1_044_000, 7), (1_055_999, 7), (1_056_000, 7), (1_056_001, 8),
            (1_176_000, 8), (1_176_001, 8), (1_200_000, 8),
        ]
        let ramp = MLX.cumsum(MLXArray.ones([1_200_000], dtype: .float32), axis: 0)
        for (count, expectedPasses) in cases {
            let input = ramp[0..<count]
            var passes = 0
            let output = MossFormer2Pipeline.processWindows(input, window: 192_000) { segment in
                passes += 1
                XCTAssertEqual(segment.shape, [192_000])
                // The ramp starts at one. Only the last window can move
                // off the 3 s grid, and its last sample must be real.
                let end = passes == expectedPasses ? count : (passes - 1) * 144_000 + 192_000
                XCTAssertEqual(segment[0].item(Float.self), Float(end - 192_000 + 1))
                XCTAssertEqual(segment[191_999].item(Float.self), Float(end))
                return segment
            }
            XCTAssertEqual(passes, expectedPasses, "length \(count)")
            XCTAssertEqual(output.shape, [count])
            if output.shape == input.shape {
                XCTAssertTrue(MLX.all(output .== input).item(Bool.self), "length \(count)")
            }
        }
    }

    func testLastJoinStaysAtThePreviousKeptEdge() {
        // 21.75 s puts the final window at 17.75 s. It must take over
        // at 18.5 s, where the sixth pass stops, without repeating audio.
        var pass = 0
        let input = MLXArray.zeros([1_044_000])
        let output = MossFormer2Pipeline.processWindows(input, window: 192_000) { segment in
            pass += 1
            return segment + Float(pass)
        }
        XCTAssertEqual(output[887_999].item(Float.self), 6)
        XCTAssertEqual(output[888_000].item(Float.self), 7)
        XCTAssertEqual(output[1_043_999].item(Float.self), 7)
    }
}

final class MossFormer2LongAudioModelTests: IntegrationTestCase {
    private func weightsPath() async throws -> String {
        let environment = ProcessInfo.processInfo.environment
        if let path = environment["AUDIOTOOL_MOSSFORMER2_SE_WEIGHTS"] {
            try XCTSkipUnless(FileManager.default.isReadableFile(atPath: path), "Unreadable SE checkpoint")
            return path
        }
        guard environment["AUDIOTOOL_DOWNLOAD_MOSSFORMER2_SE"] == "1" else {
            throw XCTSkip("Set AUDIOTOOL_MOSSFORMER2_SE_WEIGHTS to the FP32 SE checkpoint")
        }
        let file = ModelPrecision.fp32.weightsFilename
        let directory = try await ModelDownloader.shared.downloadAndGetPath(
            repo: MossFormer2SE48KProvider.repo, matching: [file])
        return directory.appendingPathComponent(file).path
    }

    func loadPipeline() async throws -> MossFormer2Pipeline {
        let path = try await weightsPath()
        let pipeline = MossFormer2Pipeline(configuration: PipelineConfiguration(
            enableFloat16: false, normalizationMode: .disabled))
        try pipeline.loadWeights(from: path)
        return pipeline
    }

    func testStandaloneAndBatchKeepTheLastHalfSecond() async throws {
        let pipeline = try await loadPipeline()
        let rate = 48_000
        let period = (0..<rate).map { i in
            Float(0.25 * sin(2 * Double.pi * 220 * Double(i) / Double(rate)))
        }
        let audio = MLXArray(Array(repeating: period, count: 25).flatMap { $0 })
        let file = try outputDirectory().appendingPathComponent("tone.wav")
        try pipeline.audioSaver.save(audio[0..<(22 * rate)], to: file.path)
        let single = try pipeline.enhanceAudio(from: file.path)
        checkTail(single, count: 22 * rate, start: 21 * rate + rate / 2)

        let partial = 21 * rate + 3 * rate / 4
        let batch = try pipeline.enhanceAudioArrayBatch([audio[0..<partial], audio])
        XCTAssertEqual(batch.count, 2)
        guard batch.count == 2 else { return }
        checkTail(batch[0], count: partial, start: 21 * rate + rate / 2)
        checkTail(batch[1], count: 25 * rate, start: 24 * rate + rate / 2)
    }

    func testStreamKeepsTheLastPartialStride() async throws {
        let path = try await weightsPath()
        let provider = MossFormer2SE48KProvider(weightsPath: path)
        try await provider.load()
        let count = 1_044_000 // 21.75 s, including 0.25 s the old loop dropped.
        let samples = (0..<count).map { i in
            Float(0.25 * sin(2 * Double.pi * 220 * Double(i) / 48_000))
        }
        let input = AudioBuffer(samples: samples, sampleRate: 48_000, channels: 1)
        var output: [Float] = []
        for try await chunk in provider.processStream(input) {
            output.append(contentsOf: chunk.samples)
        }
        XCTAssertEqual(output.count, count)
        XCTAssertTrue(output.allSatisfy(\.isFinite))
        XCTAssertTrue(output.suffix(480).contains { $0 != 0 })
    }

    func testHumDoesNotReturnAtTheEndOfTheLastWindow() async throws {
        let pipeline = try await loadPipeline()
        // End near a 50 Hz crest. At 21.75 s, the old final pass saw
        // 0.75 s of hum followed by 3.25 s of digital silence.
        let period = (0..<960).map { i in
            Float(0.1 * cos(2 * Double.pi * Double(i) / 960))
        }
        let count = 1_044_000
        let samples = Array(repeating: period, count: 1_088).flatMap { $0 }
        let input = MLXArray(Array(samples.suffix(count)))
        let batch = try pipeline.enhanceAudioArrayBatch([input])
        let output = try XCTUnwrap(batch.first).asArray(Float.self)
        XCTAssertEqual(output.count, count)
        // The FP32 checkpoint gave about -43 dBFS in the last 8 ms
        // with padding. Allow headroom for the model's random dither.
        let power = output.suffix(384).reduce(0.0) { $0 + Double($1) * Double($1) } / 384
        XCTAssertLessThan(power, 1e-6, "Final 8 ms exceeded -60 dBFS")
    }

    private func checkTail(_ output: MLXArray, count: Int, start: Int) {
        let samples = output.asArray(Float.self)
        XCTAssertEqual(samples.count, count)
        XCTAssertTrue(samples.allSatisfy(\.isFinite))
        let tail = samples.dropFirst(start)
        let peak = tail.map { abs($0) }.max() ?? 0
        print("SE \(count) samples, final \(tail.count) samples peak \(peak)")
        XCTAssertGreaterThan(peak, 1e-7)
        XCTAssertTrue(tail.suffix(480).contains { $0 != 0 })
    }
}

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
    func testSubframeSilencePrecedesTheChunkingLimit() throws {
        let config = PipelineConfiguration()
        for limit in [0, 383, 1920, 960_000] {
            for count in [1, 383, 1919] {
                let plan = MossFormer2Pipeline.windows(count: count, configuration: config, directLimit: limit)
                XCTAssertEqual(plan.count, 1)
                let window = try XCTUnwrap(plan.first)
                XCTAssertTrue(window.source.isEmpty)
                XCTAssertEqual(window.kept, 0..<count)
            }
            let plan = MossFormer2Pipeline.windows(count: 1920, configuration: config, directLimit: limit)
            XCTAssertEqual(plan.first?.source, 0..<1920)
        }
    }

    func testKeptRangesTileTheInputExactly() {
        let cases = [
            (960_001, 7), (1_031_999, 7), (1_032_000, 7), (1_032_001, 8),
            (1_044_000, 8), (1_055_999, 8), (1_056_000, 7), (1_056_001, 8),
            (1_176_000, 8), (1_176_001, 9), (1_200_000, 8), (5_760_000, 40),
        ]
        let config = PipelineConfiguration()
        XCTAssertTrue(MossFormer2Pipeline.windows(count: 0, configuration: config).isEmpty)
        for count in [192_001, 475_200, 480_000, 960_000] {
            let plan = MossFormer2Pipeline.windows(count: count, configuration: config)
            XCTAssertEqual(plan.map(\.kept), [0..<count])
            XCTAssertEqual(plan.map(\.padding), [0])
        }
        for (count, expectedPasses) in cases {
            for policy in [MossFormer2TailPolicy.upstream, .complete] {
                let config = PipelineConfiguration(tailPolicy: policy)
                let plan = MossFormer2Pipeline.windows(count: count, configuration: config)
                let exact = count == 1_056_000 || count == 1_200_000
                var written = 0
                var passes = 0
                for window in plan {
                    if window.source.isEmpty {
                        XCTAssertEqual(policy, .upstream)
                        XCTAssertTrue(exact)
                        XCTAssertEqual(written, count - 24_000)
                        XCTAssertEqual(window.kept.count, 24_000)
                    } else {
                        XCTAssertEqual(window.source.lowerBound, passes * 144_000)
                        XCTAssertEqual(window.source.count + window.padding, 192_000)
                        XCTAssertEqual(window.source.lowerBound + window.kept.lowerBound, written)
                        XCTAssertLessThanOrEqual(window.kept.upperBound, 168_000)
                        passes += 1
                    }
                    written += window.kept.count
                }
                XCTAssertEqual(written, count)
                XCTAssertEqual(passes, expectedPasses + (exact && policy == .complete ? 1 : 0))
            }
        }
    }
}

final class MossFormer2LongAudioModelTests: IntegrationTestCase {
    func weightsPath() async throws -> String {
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
        let pipeline = MossFormer2Pipeline()
        try pipeline.loadWeights(from: path)
        return pipeline
    }

    func testStandaloneAndBatchCompleteOnlyTheMissingTail() async throws {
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
        let exact = MossFormer2Pipeline(configuration: PipelineConfiguration(tailPolicy: .upstream))
        exact.model = pipeline.model
        let stock = try exact.enhanceAudioArrayBatch([audio])
        XCTAssertEqual(stock[0].size, 25 * rate)
        XCTAssertTrue(stock[0].asArray(Float.self).suffix(24_000).allSatisfy { $0 == 0 })
    }

    func testFileBatchPadsOnlyAfterDecoding() async throws {
        let pipeline = try await loadPipeline()
        let directory = try outputDirectory()
        let first = directory.appendingPathComponent("short.wav")
        let second = directory.appendingPathComponent("silent.wav")
        let samples = (0..<48_192).map { i in
            Float(0.25 * sin(2 * Double.pi * 220 * Double(i) / 48_000))
        }
        try pipeline.audioSaver.save(MLXArray(samples), to: first.path)
        try pipeline.audioSaver.save(MLXArray.zeros([96_000]), to: second.path)
        let batch = try await pipeline.enhanceAudioBatch(from: [first.path, second.path])
        XCTAssertEqual(batch.shape, [2, 96_000])
        let row = batch[0].asArray(Float.self)
        XCTAssertTrue(row.prefix(48_000).contains { $0 != 0 })
        // The uncovered 192 samples and the rectangular batch padding are silent.
        XCTAssertTrue(row.dropFirst(48_000).allSatisfy { $0 == 0 })
        XCTAssertTrue(batch[1].asArray(Float.self).allSatisfy { $0 == 0 })
    }

    func testForcedChunkingLeavesSubframeInputSilent() async throws {
        let path = try await weightsPath()
        let provider = MossFormer2SE48KProvider(weightsPath: path, maxDirectDuration: -1)
        try await provider.load()
        let input = AudioBuffer(samples: Array(repeating: 0.25, count: 383), sampleRate: 48_000, channels: 1)
        let output = try await provider.process(input)
        XCTAssertEqual(output.samples, [Float](repeating: 0, count: 383))
        var streamed: [Float] = []
        for try await chunk in provider.processStream(input) {
            streamed.append(contentsOf: chunk.samples)
        }
        XCTAssertEqual(streamed, output.samples)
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

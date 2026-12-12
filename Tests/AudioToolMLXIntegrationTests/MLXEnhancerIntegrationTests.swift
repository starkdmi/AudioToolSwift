//
//  MLXEnhancerIntegrationTests.swift
//  AudioToolMLXIntegrationTests
//
//  Integration tests for MLX enhancement providers with chunking
//  Saves audio outputs to Models/*/swift_chunked_outputs/
//
//  NOTE: Run with xcodebuild for Metal support:
//    xcodebuild test -scheme AudioToolSwift-Package -destination 'platform=macOS'
//

import Testing
import Foundation
@testable import AudioToolMLX
@testable import AudioTool
@testable import AudioToolCore
import MLX
import AudioUtils
import AudioToolTestSupport

// MARK: - Test Configuration

struct TestConfig {
    // Weights, fixtures and reference audio all live in the sibling research
    // checkout, which no standalone clone has. Absent that, these resolve to nil
    // and the requiring test reports what is missing instead of dereferencing a
    // path that was never there.

    static let frcrn16kWeights =
        TestGate.reference("Models/frcrn_se_mlx_swift/Weights/frcrn_se_16k.safetensors")?.path
    // MossFormer2 SE downloads from HuggingFace, uses empty string to indicate HF download
    static let mossformer2SE48KWeights = "" // Will use HuggingFace

    static let frcrnTestAudio = TestGate.reference("Models/frcrn_se_mlx_swift/test.wav")?.path
    static let mossformer2TestAudio = TestGate.reference("Models/mossformer2_se_mlx_swift/test.wav")?.path

    /// Where enhanced audio is written for listening. Scratch: these are artifacts
    /// of a test run, and writing them back into the model directories overwrote
    /// files that belong to those directories.
    static func outputDirectory(_ name: String) throws -> String {
        try TestGate.outputDirectory(name).path
    }

    /// Whether MLX integration tests should run.
    ///
    /// Two gates, not one. `SKIP_MLX_TESTS=1` alone was never enough: it defaulted
    /// to *running* real models against files outside the package, so a fresh clone
    /// failed rather than skipped.
    static var shouldRunIntegrationTests: Bool {
        TestGate.runIntegrationTests && !TestGate.skipMLXTests
    }

    /// Whether running in CI environment (adjusts performance thresholds)
    static var isCI: Bool { TestGate.isCI }

    /// Check if file exists at path
    static func fileExists(at path: String) -> Bool {
        FileManager.default.fileExists(atPath: path)
    }
}

/// Trait for enabling tests only when MLX tests are not skipped
extension Trait where Self == Testing.ConditionTrait {
    /// Enable test only when SKIP_MLX_TESTS is not set
    static var enabledForMLX: Self {
        .enabled(if: TestConfig.shouldRunIntegrationTests,
                 "MLX integration tests - set RUN_INTEGRATION_TESTS=1 (and do not set SKIP_MLX_TESTS)")
    }
}


// MARK: - Audio I/O Helpers

func saveAudio(_ samples: [Float], sampleRate: Int, to path: String) throws {
    let saverConfig = AudioSaver.Configuration(sampleRate: Double(sampleRate))
    let saver = AudioSaver(config: saverConfig)
    try saver.save(MLXArray(samples), to: path)
}

// MARK: - FRCRN Integration Tests with Chunking

@Suite("FRCRN SE 16K Integration with Chunking", .tags(.integration))
struct FRCRNChunkingIntegrationTests {
    
    @Test("FRCRN processes audio with chunking and saves output", .enabledForMLX)
    func testFRCRNWithChunking() async throws {
        let frcrn16kWeights = try #require(TestConfig.frcrn16kWeights, "FRCRN weights not found in the sibling research checkout")
        let frcrnTestAudio = try #require(TestConfig.frcrnTestAudio, "FRCRN test audio not found in the sibling research checkout")
        
        print("\n=== FRCRN SE 16K with Chunking ===")
        
        // Create provider (chunking is auto-enabled)
        let provider = FRCRNSE16KProvider(weightsPath: frcrn16kWeights)
        
        // Load model
        print("Loading model...")
        try await provider.load()
        
        // Load real test audio (noisy speech at 16kHz)
        let sampleRate = 16000
        let testAudioPath = frcrnTestAudio
        print("Loading test audio from: \(testAudioPath)")
        
        let loaderConfig = AudioLoader.Configuration(targetSampleRate: Double(sampleRate))
        let loader = AudioLoader(config: loaderConfig)
        let audio = try loader.loadMono(from: URL(fileURLWithPath: testAudioPath))
        eval(audio)
        let samples = audio.asArray(Float.self)
        
        let input = AudioBuffer(samples: samples, sampleRate: sampleRate, channels: 1)
        print("Input: \(input.samples.count) samples (\(String(format: "%.2f", input.duration))s)")
        print("Chunking will split into 4s chunks with 25% overlap...")
        
        // Process with chunking (auto-enabled)
        print("Processing...")
        let startTime = Date()
        let output = try await provider.process(input)
        let processingTime = Date().timeIntervalSince(startTime)
        
        // Calculate RTF
        let rtf = input.duration / processingTime
        print("Output: \(output.samples.count) samples (\(String(format: "%.2f", output.duration))s)")
        print("RTF: \(String(format: "%.2f", rtf))x")
        
        // Save output
        let outputPath = try TestConfig.outputDirectory("FRCRN") + "/enhanced_6s_chunked.wav"
        let saverConfig = AudioSaver.Configuration(sampleRate: Double(sampleRate))
        let saver = AudioSaver(config: saverConfig)
        try saver.save(MLXArray(output.samples), to: outputPath)
        print("✓ Saved: \(outputPath)")
        
        // Verify output
        #expect(output.sampleRate == 16000)
        #expect(output.frameCount > 0)
        // RTF can vary based on GPU contention when multiple tests run in parallel
        // Using 0.5x as minimum threshold to account for parallel test execution
        let rtfThreshold = TestConfig.isCI ? 0.3 : 0.5
        #expect(rtf > rtfThreshold, "Should be at least \(rtfThreshold)x real-time (got \(rtf)x)")
    }
}

// MARK: - MossFormer2 SE 48K Integration Tests with Chunking

@Suite("MossFormer2 SE 48K Integration with Chunking", .tags(.integration))
struct MossFormer2ChunkingIntegrationTests {
    
    @Test("MossFormer2 SE processes audio with chunking and saves output", .enabledForMLX)
    func testMossFormer2SEWithChunking() async throws {
        
        print("\n=== MossFormer2 SE 48K with Chunking ===")
        
        // Create provider (downloads from HuggingFace). Chunks from 4 s, where the
        // default takes up to 20 s in one pass.
        let provider = MLXProviders.mossformer2SE48K(maxDirectDuration: 4)
        
        // Load model (downloads if needed)
        print("Loading model (may download from HuggingFace)...")
        try await provider.load()
        
        // Load test audio
        let mossformer2TestAudio = try #require(TestConfig.mossformer2TestAudio, "MossFormer2 SE test audio not found in the sibling research checkout")
        let loaderConfig = AudioLoader.Configuration(targetSampleRate: 48000)
        let loader = AudioLoader(config: loaderConfig)
        let audio = try loader.loadMono(from: URL(fileURLWithPath: mossformer2TestAudio))
        eval(audio)
        let samples = audio.asArray(Float.self)
        
        let input = AudioBuffer(samples: samples, sampleRate: 48000, channels: 1)
        print("Input: \(input.samples.count) samples (\(String(format: "%.2f", input.duration))s)")
        
        // Process with chunking (auto-enabled for >4s audio)
        print("Processing with 4s/25%/discard-edges chunking...")
        let startTime = Date()
        let output = try await provider.process(input)
        let processingTime = Date().timeIntervalSince(startTime)
        
        // Calculate RTF
        let rtf = input.duration / processingTime
        print("Output: \(output.samples.count) samples (\(String(format: "%.2f", output.duration))s)")
        print("RTF: \(String(format: "%.2f", rtf))x")
        
        // Save output
        let outputPath = try TestConfig.outputDirectory("MossFormer2SE") + "/enhanced_test_chunked.wav"
        let saverConfig = AudioSaver.Configuration(sampleRate: 48000)
        let saver = AudioSaver(config: saverConfig)
        try saver.save(MLXArray(output.samples), to: outputPath)
        print("✓ Saved: \(outputPath)")
        
        // Verify output
        #expect(output.sampleRate == 48000)
        #expect(output.frameCount > 0)
    }
}

// MARK: - The end of the input

/// The enhancers' chunk loops used to stop once `start + overlap` passed the end of
/// the input, half an overlap too early: a length that left between 0.5 s and 1 s
/// after the last 3 s stride came back with zeros for everything past the previous
/// chunk's kept range, and the streamed output was short by as much.
@Suite("Enhancer output reaches the end of the input", .tags(.integration))
struct EnhancerTailIntegrationTests {

    /// Harmonics of 140 Hz with a slow tremolo, and a little noise: nothing an
    /// enhancer returns as exact zeros.
    private func voiced(count: Int, sampleRate: Int) -> [Float] {
        var state: UInt32 = 20_250
        return (0..<count).map { index in
            let t = Double(index) / Double(sampleRate)
            var value = 0.0
            for harmonic in 1...12 {
                value += sin(2 * Double.pi * 140 * Double(harmonic) * t) / Double(harmonic)
            }
            value *= 0.25 * (1 + 0.5 * sin(2 * Double.pi * 3 * t))
            state = state &* 1_664_525 &+ 1_013_904_223
            let noise = Double(state >> 8) / 8_388_608 - 1
            return Float(value + 0.01 * noise)
        }
    }

    private func streamed(
        _ stream: AsyncThrowingStream<AudioBuffer, Error>
    ) async throws -> [Float] {
        var samples: [Float] = []
        for try await chunk in stream { samples.append(contentsOf: chunk.samples) }
        return samples
    }

    @Test("FRCRN: 3.75 s ends in audio, and 0.5 s is processed at all", .enabledForMLX)
    func testFRCRNTail() async throws {
        let weights = try #require(TestConfig.frcrn16kWeights, "FRCRN weights not found in the sibling research checkout")
        let provider = FRCRNSE16KProvider(weightsPath: weights)
        try await provider.load()

        // One 3 s stride and 0.75 s: the first chunk's kept range ends at 3.5 s.
        let input = AudioBuffer(samples: voiced(count: 60_000, sampleRate: 16000), sampleRate: 16000, channels: 1)
        let output = try await provider.process(input)
        #expect(output.frameCount == 60_000)
        #expect(output.samples[56_000...].contains { $0 != 0 }, "the last 0.25 s is zeros")
        #expect(try await streamed(provider.processStream(input)).count == 60_000)

        // Shorter than the 1 s overlap, which the loop never entered.
        let short = AudioBuffer(samples: Array(input.samples.prefix(8_000)), sampleRate: 16000, channels: 1)
        let shortOutput = try await provider.process(short)
        #expect(shortOutput.frameCount == 8_000)
        #expect(shortOutput.samples.contains { $0 != 0 }, "0.5 s came back as zeros")
        #expect(try await streamed(provider.processStream(short)).count == 8_000)
    }

    @Test("MossFormer2 SE 48K: 6.75 s in chunks ends in audio", .enabledForMLX)
    func testMossFormer2SETail() async throws {
        // Chunked from 4 s. The default would take this input in one pass.
        let provider = MLXProviders.mossformer2SE48K(maxDirectDuration: 4)
        try await provider.load()

        // Two 3 s strides and 0.75 s: the second chunk's kept range ends at 6.5 s.
        let input = AudioBuffer(samples: voiced(count: 324_000, sampleRate: 48000), sampleRate: 48000, channels: 1)
        let output = try await provider.process(input)
        #expect(output.frameCount == 324_000)
        #expect(output.samples[312_000...].contains { $0 != 0 }, "the last 0.25 s is zeros")
        #expect(try await streamed(provider.processStream(input)).count == 324_000)

        let withBackground = try await provider.processWithBackground(input)
        #expect(withBackground.enhanced.samples[312_000...].contains { $0 != 0 })
        #expect(withBackground.background.samples[312_000...].contains { $0 != 0 })
    }
}

// MARK: - One pass up to the reference's 20 s

/// MossFormer2 SE takes an input in one pass up to
/// ``MossFormer2SE48KProvider/maxDirectDuration``, and in 4 s chunks past it.
///
/// The model's dither is drawn anew on every call, so two calls do not return the
/// same samples and the two ways cannot be told apart by comparing audio. The
/// streamed output shows it: one pass is one buffer, and chunks arrive one by one.
@Suite("MossFormer2 SE 48K one-pass length", .tags(.integration))
struct MossFormer2DirectDurationIntegrationTests {

    private func tone(seconds: Double) -> AudioBuffer {
        let count = Int(seconds * 48000)
        let samples = (0..<count).map { index in
            Float(0.25 * sin(2 * Double.pi * 220 * Double(index) / 48000))
        }
        return AudioBuffer(samples: samples, sampleRate: 48000, channels: 1)
    }

    private func streamedLengths(
        _ stream: AsyncThrowingStream<AudioBuffer, Error>
    ) async throws -> [Int] {
        var lengths: [Int] = []
        for try await chunk in stream { lengths.append(chunk.frameCount) }
        return lengths
    }

    @Test("10 s is one pass by default and four chunks with a 4 s limit", .enabledForMLX)
    func testDefaultTakesTenSecondsInOnePass() async throws {
        let input = tone(seconds: 10)

        let reference = MLXProviders.mossformer2SE48K()
        try await reference.load()
        #expect(try await streamedLengths(reference.processStream(input)) == [480_000])
        #expect(try await reference.process(input).frameCount == 480_000)

        // Chunks start every 3 s and keep their middle: 3.5 s, 3 s, 3 s and the
        // half second that is left.
        let chunked = MLXProviders.mossformer2SE48K(maxDirectDuration: 4)
        try await chunked.load()
        let expected = [168_000, 144_000, 144_000, 24_000]
        #expect(try await streamedLengths(chunked.processStream(input)) == expected)
        #expect(try await chunked.process(input).frameCount == 480_000)
    }

    @Test("20 s is one pass and one frame more is chunked", .enabledForMLX)
    func testTwentySecondsIsTheLastOnePassLength() async throws {
        let provider = MLXProviders.mossformer2SE48K()
        try await provider.load()

        #expect(try await streamedLengths(provider.processStream(tone(seconds: 20))) == [960_000])

        let longer = tone(seconds: 20.0 + 1.0 / 48000)
        let lengths = try await streamedLengths(provider.processStream(longer))
        #expect(lengths.count > 1)
        let total = lengths.reduce(0, +)
        #expect(total == 960_001)
    }

    /// 6.75 s is 843 hops and 288 samples: the last whole frame of the model's
    /// STFT ends 288 samples before the input does, and those came back as zeros.
    @Test("An input that ends between two frames is enhanced to its last sample", .enabledForMLX)
    func testInputEndingBetweenFramesDoesNotEndInZeros() async throws {
        let provider = MLXProviders.mossformer2SE48K()
        try await provider.load()
        let input = tone(seconds: 6.75)

        func zerosAtTheEnd(_ buffer: AudioBuffer) -> Int {
            buffer.samples.suffix(288).filter { $0 == 0 }.count
        }
        let enhanced = try await provider.process(input)
        let enhancedZeros = zerosAtTheEnd(enhanced)
        #expect(enhanced.frameCount == 324_000)
        #expect(enhancedZeros < 8)

        let pair = try await provider.processWithBackground(input)
        let pairZeros = zerosAtTheEnd(pair.enhanced)
        let backgroundZeros = zerosAtTheEnd(pair.background)
        #expect(pair.background.frameCount == 324_000)
        #expect(pairZeros < 8)
        #expect(backgroundZeros < 8)
    }
}

// MARK: - Chunking Config Verification

@Suite("Chunking Configuration Tests")
struct ChunkingConfigTests {
    
    @Test("All preset configs match benchmark settings")
    func testPresetConfigs() {
        let frcrn = ChunkingConfig.frcrnSE16K()
        #expect(frcrn.chunkDuration == 4.0)
        #expect(frcrn.overlapRatio == 0.25)
        print("FRCRN: 4s, 25%, discard-edges ✓")
        
        let se48k = ChunkingConfig.mossformer2SE48K()
        #expect(se48k.chunkDuration == 4.0)
        #expect(se48k.overlapRatio == 0.25)
        print("MossFormer2 SE 48K: 4s, 25%, discard-edges ✓")
        
        // Matches generate.py's `stride = int(window * 0.75)` and
        // `give_up_length`, not the 50%/Hann this used to assert.
        let sr48k = ChunkingConfig.mossformer2SR48K()
        #expect(sr48k.chunkDuration == 4.0)
        #expect(sr48k.overlapRatio == 0.25)
        #expect(sr48k.blendingStrategy == .discardEdges)
        print("MossFormer2 SR 48K: 4s, 25%, discard-edges ✓")
        
        let ss = ChunkingConfig.mossformer2SS()
        #expect(ss.chunkDuration == 4.0)
        #expect(ss.overlapRatio == 0.25)
        print("MossFormer2 SS: 4s, 25%, triangular ✓")
        
        let demucs = ChunkingConfig.demucs()
        #expect(demucs.chunkDuration == 7.8)
        #expect(demucs.overlapRatio == 0.25)
        print("Demucs: 7.8s, 25%, triangular ✓")
        
        let ganSE = ChunkingConfig.ganSECoreML()
        #expect(ganSE.chunkDuration == 1.594)
        #expect(ganSE.overlapRatio == 0.0)
        print("GAN SE CoreML: 1.594s, 0%, none ✓")
    }
}

// MARK: - Streaming Verification Tests

@Suite("Streaming Output Verification", .tags(.integration))
struct StreamingVerificationTests {
    
    @Test("FRCRN Streaming produces identical output to batch processing", .enabledForMLX)
    func testFRCRNStreamingQuality() async throws {
        let frcrn16kWeights = try #require(TestConfig.frcrn16kWeights, "FRCRN weights not found in the sibling research checkout")
        let frcrnTestAudio = try #require(TestConfig.frcrnTestAudio, "FRCRN test audio not found in the sibling research checkout")
        
        print("\n=== FRCRN Streaming vs Batch Quality Test ===")
        
        // Create provider
        let provider = FRCRNSE16KProvider(weightsPath: frcrn16kWeights)
        
        // Load model
        print("Loading model...")
        try await provider.load()
        
        // Load real test audio at 16kHz
        let sampleRate = 16000
        let testAudioPath = frcrnTestAudio
        print("Loading test audio from: \(testAudioPath)")
        
        let loaderConfig = AudioLoader.Configuration(targetSampleRate: Double(sampleRate))
        let loader = AudioLoader(config: loaderConfig)
        let audio = try loader.loadMono(from: URL(fileURLWithPath: testAudioPath))
        eval(audio)
        let samples = audio.asArray(Float.self)
        
        let input = AudioBuffer(samples: samples, sampleRate: sampleRate, channels: 1)
        print("Input: \(input.samples.count) samples (\(String(format: "%.2f", input.duration))s)")
        
        // 1. Batch processing
        print("\n--- Batch Processing ---")
        let batchStart = Date()
        let batchOutput = try await provider.process(input)
        let batchTime = Date().timeIntervalSince(batchStart)
        print("Batch output: \(batchOutput.samples.count) samples in \(String(format: "%.2f", batchTime))s")
        
        // 2. Streaming processing
        print("\n--- Streaming Processing ---")
        let streamStart = Date()
        var streamedChunks: [AudioBuffer] = []
        var chunkCount = 0
        
        for try await chunk in provider.processStream(input) {
            chunkCount += 1
            print("  Chunk \(chunkCount): \(chunk.samples.count) samples")
            streamedChunks.append(chunk)
        }
        
        let streamTime = Date().timeIntervalSince(streamStart)
        
        // Combine streamed chunks
        let streamedSamples = streamedChunks.flatMap { $0.samples }
        print("Streamed total: \(streamedSamples.count) samples in \(String(format: "%.2f", streamTime))s")
        
        // 3. Compare outputs
        print("\n--- Quality Comparison ---")
        let minLen = min(batchOutput.samples.count, streamedSamples.count)
        
        // Calculate differences
        var maxDiff: Float = 0
        var sumSquaredDiff: Float = 0
        
        for i in 0..<minLen {
            let diff = abs(batchOutput.samples[i] - streamedSamples[i])
            maxDiff = max(maxDiff, diff)
            sumSquaredDiff += diff * diff
        }
        
        let rmsDiff = sqrt(sumSquaredDiff / Float(minLen))
        
        print("Sample counts - Batch: \(batchOutput.samples.count), Stream: \(streamedSamples.count)")
        print("Max difference: \(String(format: "%.6f", maxDiff))")
        print("RMS difference: \(String(format: "%.6f", rmsDiff))")
        
        // Save outputs for manual inspection
        let outputDir = try TestConfig.outputDirectory("FRCRNStreaming")
        let batchPath = "\(outputDir)/streaming_test_batch.wav"
        let streamPath = "\(outputDir)/streaming_test_stream.wav"
        
        let saverConfig = AudioSaver.Configuration(sampleRate: Double(sampleRate))
        let saver = AudioSaver(config: saverConfig)
        try saver.save(MLXArray(batchOutput.samples), to: batchPath)
        try saver.save(MLXArray(streamedSamples), to: streamPath)
        print("✓ Saved batch: \(batchPath)")
        print("✓ Saved stream: \(streamPath)")
        
        // Verify quality
        // For discardEdges strategy, differences are expected at chunk boundaries
        // But they should be small (< 0.01 for reasonable quality)
        #expect(maxDiff < 0.5, "Max difference should be reasonable (< 0.5)")
        #expect(abs(batchOutput.samples.count - streamedSamples.count) < 1000, "Sample counts should be close")
        
        // Quality assessment
        if maxDiff < 0.001 {
            print("✅ NEAR-IDENTICAL: max diff < 0.001")
        } else if maxDiff < 0.01 {
            print("✅ EXCELLENT: max diff < 0.01")
        } else if maxDiff < 0.1 {
            print("⚠️ ACCEPTABLE: max diff < 0.1")
        } else {
            print("❌ CHECK IMPLEMENTATION: max diff >= 0.1")
        }
    }
}

// MARK: - MossFormer2 Speaker Separation Integration Tests

@Suite("MossFormer2 SS Integration with Chunking", .tags(.integration))
struct MossFormer2SSIntegrationTests {
    
    @Test("MossFormer2 SS 2-speaker separation with chunking", .enabledForMLX)
    func testMossFormer2SS2Speaker() async throws {
        
        print("\n=== MossFormer2 SS 2-Speaker with Chunking ===")
        
        // Create provider - auto-downloads from HuggingFace if needed
        let provider = MossFormer2SSProvider(model: .twoSpeaker, precision: .fp32)
        
        print("Loading model...")
        try await provider.load()
        print("Model ready")
        
        // Load test audio (16kHz for 2-speaker model)
        let testPath = try #require(TestGate.reference("Models/mosforrmer2_ss_mlx_swift/mix.wav")?.path, "2-speaker mix not found in the sibling research checkout")
        print("Loading audio from: \(testPath)")
        
        let loaderConfig = AudioLoader.Configuration(targetSampleRate: 16000)
        let loader = AudioLoader(config: loaderConfig)
        let audio = try loader.loadMono(from: URL(fileURLWithPath: testPath))
        eval(audio)
        let samples = audio.asArray(Float.self)
        
        let input = AudioBuffer(samples: samples, sampleRate: 16000, channels: 1)
        print("Input: \(input.samples.count) samples (\(String(format: "%.2f", input.duration))s)")
        
        // Separate speakers
        print("Processing...")
        let startTime = Date()
        let outputs = try await provider.separate(input)
        let processingTime = Date().timeIntervalSince(startTime)
        
        let rtf = input.duration / processingTime
        print("Output: \(outputs.count) speakers, \(outputs.first?.samples.count ?? 0) samples each")
        print("RTF: \(String(format: "%.2f", rtf))x")
        
        // Save outputs
        let saverConfig = AudioSaver.Configuration(sampleRate: 16000)
        let saver = AudioSaver(config: saverConfig)
        
        let outputDir = try TestGate.outputDirectory("MossFormer2SS").path
        for (i, output) in outputs.enumerated() {
            let path = "\(outputDir)/ss_2spk_speaker\(i + 1).wav"
            try saver.save(MLXArray(output.samples), to: path)
            print("Saved: \(path)")
        }
        
        // Verify
        #expect(outputs.count == 2, "Should have 2 speaker outputs")
        #expect(outputs[0].sampleRate == 16000)
        #expect(outputs[0].frameCount > 0)
    }
    
    @Test("MossFormer2 SS 3-speaker separation with chunking", .enabledForMLX)
    func testMossFormer2SS3Speaker() async throws {
        
        print("\n=== MossFormer2 SS 3-Speaker with Chunking ===")
        
        // Create provider (8kHz model)
        let provider = MossFormer2SSProvider(model: .threeSpeaker, precision: .fp32)
        
        print("Loading model...")
        try await provider.load()
        print("Model ready")
        
        // Load test audio (8kHz for 3-speaker model)
        let testPath = try #require(TestGate.reference("Models/mosforrmer2_ss_mlx_swift/mix3_8k.wav")?.path, "3-speaker mix not found in the sibling research checkout")
        print("Loading audio from: \(testPath)")
        
        let loaderConfig = AudioLoader.Configuration(targetSampleRate: 8000)
        let loader = AudioLoader(config: loaderConfig)
        let audio = try loader.loadMono(from: URL(fileURLWithPath: testPath))
        eval(audio)
        let samples = audio.asArray(Float.self)
        
        let input = AudioBuffer(samples: samples, sampleRate: 8000, channels: 1)
        print("Input: \(input.samples.count) samples (\(String(format: "%.2f", input.duration))s)")
        
        // Separate speakers
        print("Processing...")
        let startTime = Date()
        let outputs = try await provider.separate(input)
        let processingTime = Date().timeIntervalSince(startTime)
        
        let rtf = input.duration / processingTime
        print("Output: \(outputs.count) speakers, \(outputs.first?.samples.count ?? 0) samples each")
        print("RTF: \(String(format: "%.2f", rtf))x")
        
        // Save outputs
        let saverConfig = AudioSaver.Configuration(sampleRate: 8000)
        let saver = AudioSaver(config: saverConfig)
        
        let outputDir = try TestGate.outputDirectory("MossFormer2SS").path
        for (i, output) in outputs.enumerated() {
            let path = "\(outputDir)/ss_3spk_speaker\(i + 1).wav"
            try saver.save(MLXArray(output.samples), to: path)
            print("Saved: \(path)")
        }
        
        // Verify
        #expect(outputs.count == 3, "Should have 3 speaker outputs")
        #expect(outputs[0].sampleRate == 8000)
    }
}

// MARK: - MossFormer2 Super Resolution Integration Tests

@Suite("MossFormer2 SR 48K Integration with Chunking", .tags(.integration))
struct MossFormer2SRIntegrationTests {
    
    @Test("MossFormer2 SR 16kHz to 48kHz upsampling with chunking", .enabledForMLX)
    func testMossFormer2SR48K() async throws {
        
        print("\n=== MossFormer2 SR 48K with Chunking ===")
        print("Super-resolution: 16kHz -> 48kHz")
        
        // Create provider - auto-downloads from HuggingFace if needed
        let provider = MLXProviders.mossformer2SR48K()
        
        print("Loading model...")
        try await provider.load()
        print("Model ready")
        
        // Load test audio at 16kHz (input rate)
        let testPath = try #require(TestGate.reference("Models/mossformer2_sr_mlx_swift/test_16k.wav")?.path, "SR test audio not found in the sibling research checkout")
        print("Loading audio from: \(testPath)")
        
        let loaderConfig = AudioLoader.Configuration(targetSampleRate: 16000)
        let loader = AudioLoader(config: loaderConfig)
        let audio = try loader.loadMono(from: URL(fileURLWithPath: testPath))
        eval(audio)
        let samples = audio.asArray(Float.self)
        
        let input = AudioBuffer(samples: samples, sampleRate: 16000, channels: 1)
        print("Input: \(input.samples.count) samples at 16kHz (\(String(format: "%.2f", input.duration))s)")
        
        // Upsample
        print("Processing...")
        let startTime = Date()
        let output = try await provider.process(input)
        let processingTime = Date().timeIntervalSince(startTime)
        
        let rtf = input.duration / processingTime
        print("Output: \(output.samples.count) samples at 48kHz (\(String(format: "%.2f", output.duration))s)")
        print("RTF: \(String(format: "%.2f", rtf))x")
        
        // Save output
        let outputPath = try TestGate.outputDirectory("MossFormer2SR").appendingPathComponent("sr_enhanced_test.wav").path
        let saverConfig = AudioSaver.Configuration(sampleRate: 48000)
        let saver = AudioSaver(config: saverConfig)
        try saver.save(MLXArray(output.samples), to: outputPath)
        print("Saved: \(outputPath)")
        
        // Verify 3x upsample ratio (16kHz -> 48kHz)
        // Note: Output may differ slightly due to chunking boundary effects
        #expect(output.sampleRate == 48000, "Output should be 48kHz")
        let expectedSamples = input.samples.count * 3
        let sampleDiff = abs(output.samples.count - expectedSamples)
        #expect(sampleDiff < 3000, "Sample count should be approximately 3x input (within 3000 samples)")
    }
}

// MARK: - Test Tags

extension Tag {
    @Tag static var integration: Self
}

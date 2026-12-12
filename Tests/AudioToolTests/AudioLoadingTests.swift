//
//  AudioLoadingTests.swift
//  AudioToolTests
//
//  What AudioEngine.loadAudio returns for a file whose contents are known
//

import Testing
import Foundation
import AVFoundation
@testable import AudioTool
import AudioToolCore

/// Files written here as 32-bit float WAV, which stores a `Float` exactly, and read
/// back through the engine.
///
/// Hermetic: no model and no MLX evaluation. Serialized, so that the resampling in
/// these does not compete for cores with the timing-sensitive suites beside them.
@Suite("Loading audio files", .serialized)
struct AudioLoadingTests {

    /// A directory for one test's files, removed when the test is done with it.
    private func withTemporaryDirectory<T>(_ body: (URL) async throws -> T) async throws -> T {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("AudioLoadingTests-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        return try await body(directory)
    }

    private func writeWAV(_ samples: [Float], sampleRate: Int, in directory: URL) throws -> URL {
        try writeWAV(channels: [samples], sampleRate: sampleRate, in: directory)
    }

    /// One array per channel, all the same length.
    private func writeWAV(channels: [[Float]], sampleRate: Int, in directory: URL) throws -> URL {
        let url = directory.appendingPathComponent("\(UUID().uuidString).wav")
        let count = channels[0].count
        let format = try #require(AVAudioFormat(
            commonFormat: .pcmFormatFloat32, sampleRate: Double(sampleRate),
            channels: AVAudioChannelCount(channels.count), interleaved: false))
        let buffer = try #require(AVAudioPCMBuffer(
            pcmFormat: format, frameCapacity: AVAudioFrameCount(count)))
        buffer.frameLength = AVAudioFrameCount(count)
        let destination = try #require(buffer.floatChannelData)
        for (index, samples) in channels.enumerated() {
            samples.withUnsafeBufferPointer {
                destination[index].update(from: $0.baseAddress!, count: count)
            }
        }
        // The file is closed, and its header completed, when it is released.
        try autoreleasepool {
            let file = try AVAudioFile(
                forWriting: url, settings: format.settings,
                commonFormat: .pcmFormatFloat32, interleaved: false)
            try file.write(from: buffer)
        }
        return url
    }

    /// Distinct, exactly representable values, so a dropped, repeated or averaged
    /// frame cannot go unnoticed.
    private func ramp(_ count: Int) -> [Float] {
        (0..<count).map { Float($0 % 9973) / 16384 - 0.25 }
    }

    /// The lengths are ones at which `count / sampleRate * sampleRate`, evaluated in
    /// `Double`, comes out below `count`. Those are the lengths for which SwiftAudio
    /// 1.5.0's `loadMonoBuffer` returned half the file; a whole number of seconds
    /// never showed it.
    @Test("A file comes back with every frame it holds", arguments: [
        (16000, 16002), (22050, 22055), (44100, 44109), (48000, 48005), (44100, 176_401),
    ])
    func everyFrameIsLoaded(sampleRate: Int, count: Int) async throws {
        #expect(Int(Double(count) / Double(sampleRate) * Double(sampleRate)) != count)
        try await withTemporaryDirectory { directory in
            let samples = ramp(count)
            let url = try writeWAV(samples, sampleRate: sampleRate, in: directory)

            let loaded = try await AudioEngine().loadAudio(from: url)
            #expect(loaded.sampleRate == sampleRate)
            #expect(loaded.channels == 1)
            #expect(loaded.samples.count == count)
            #expect(loaded.samples == samples)
        }
    }

    /// Both channels are multiples of 1/16384, so their sum and half of it are exact
    /// in `Float`. Before SwiftAudio 1.6.0 the loader returned the left channel and
    /// dropped the right.
    @Test("A stereo file comes back as the mean of its channels")
    func stereoIsMixedDown() async throws {
        try await withTemporaryDirectory { directory in
            let left = ramp(16002)
            let right = left.indices.map { Float(($0 * 7) % 4096) / 8192 - 0.125 }
            let url = try writeWAV(channels: [left, right], sampleRate: 16000, in: directory)

            let loaded = try await AudioEngine().loadAudio(from: url)
            #expect(loaded.channels == 1)
            #expect(loaded.samples.count == left.count)
            // Named and typed outside the macro: Swift 6.2 cannot type-check the
            // closure inside `#expect` in reasonable time.
            let mean: [Float] = zip(left, right).map { ($0 + $1) / 2 }
            #expect(loaded.samples == mean)
            #expect(loaded.samples != left)
        }
    }

    // MARK: - At another rate

    /// A file loaded at a rate is the file loaded and then resampled to it: one
    /// resampler, whichever way the audio arrives.
    @Test("Loading at a rate is loading, then resampling", arguments: [
        (48000, 16000), (44100, 16000), (16000, 48000), (22050, 44100),
    ])
    func loadingAtARateMatchesResampling(from: Int, to: Int) async throws {
        try await withTemporaryDirectory { directory in
            let count = from / 4 + 9
            let samples = (0..<count).map { index -> Float in
                let t = Double(index) / Double(from)
                let low = 0.4 * sin(2 * Double.pi * 440 * t)
                let high = 0.2 * sin(2 * Double.pi * 0.3 * Double(from) * t)
                return Float(low + high)
            }
            let url = try writeWAV(samples, sampleRate: from, in: directory)
            let engine = AudioEngine()

            let atRate = try await engine.loadAudio(from: url, targetSampleRate: to)
            let native = try await engine.loadAudio(from: url)
            #expect(native.samples == samples)
            #expect(atRate.sampleRate == to)
            #expect(atRate.channels == 1)
            // One frame for every output instant inside the file.
            let expectedFrames = (count * to + from - 1) / from
            #expect(atRate.frameCount == expectedFrames)
            #expect(atRate.samples == (try native.resampled(to: to, quality: .auto)).samples)
        }
    }

    @Test("Asking for the file's own rate changes nothing")
    func loadingAtTheSameRate() async throws {
        try await withTemporaryDirectory { directory in
            let samples = ramp(16002)
            let url = try writeWAV(samples, sampleRate: 16000, in: directory)
            let loaded = try await AudioEngine().loadAudio(from: url, targetSampleRate: 16000)
            #expect(loaded.sampleRate == 16000)
            #expect(loaded.samples == samples)
        }
    }

    /// 0.9 for 5 ms and then silence. Through SwiftAudio 1.5.0's own downsampling the
    /// converter reads the start of the file as look-ahead past its end, and the
    /// opening of the file reappears in the last samples.
    @Test("A file that ends in silence still does at a lower rate")
    func theEndOfTheFileIsTheEndOfTheOutput() async throws {
        try await withTemporaryDirectory { directory in
            var samples = [Float](repeating: 0, count: 48000)
            for index in 0..<240 { samples[index] = 0.9 }
            let url = try writeWAV(samples, sampleRate: 48000, in: directory)

            let loaded = try await AudioEngine().loadAudio(from: url, targetSampleRate: 16000)
            #expect(loaded.frameCount == 16000)
            #expect((loaded.samples.suffix(64).map { abs($0) }.max() ?? 1) < 1e-6)
            #expect((loaded.samples[400...].map { abs($0) }.max() ?? 1) < 1e-3)
        }
    }
}

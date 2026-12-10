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

/// Files written here as 32-bit float WAV, which stores a `Float` exactly, and read
/// back through the engine.
///
/// Hermetic: no model and no MLX evaluation.
@Suite("Loading audio files")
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
        let url = directory.appendingPathComponent("\(UUID().uuidString).wav")
        let format = try #require(AVAudioFormat(
            commonFormat: .pcmFormatFloat32, sampleRate: Double(sampleRate),
            channels: 1, interleaved: false))
        let buffer = try #require(AVAudioPCMBuffer(
            pcmFormat: format, frameCapacity: AVAudioFrameCount(samples.count)))
        buffer.frameLength = AVAudioFrameCount(samples.count)
        let destination = try #require(buffer.floatChannelData)
        samples.withUnsafeBufferPointer {
            destination[0].update(from: $0.baseAddress!, count: samples.count)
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
}

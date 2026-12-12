//
//  Mocks.swift
//  AudioTool
//
//  Mock implementations for testing
//

import Foundation
import AudioToolCore

// MARK: - Mock VAD

/// Mock VAD that returns predefined segments
public final class MockVAD: VADProvider, @unchecked Sendable {
    
    public let sampleRate: Int = 16000
    public let inputChannels: Int = 1
    public let outputChannels: Int = 1
    public let minChunkSize: Int = 512
    public let recommendedChunkSize: Int = 16000
    
    public var mockSegments: [VADSegment] = [
        VADSegment(timeRange: TimeRange(start: 0.0, end: 2.5), isSpeech: true, probability: 0.95),
        VADSegment(timeRange: TimeRange(start: 2.5, end: 3.0), isSpeech: false, probability: 0.1),
        VADSegment(timeRange: TimeRange(start: 3.0, end: 5.5), isSpeech: true, probability: 0.92),
    ]
    
    public var processDelay: Duration = .milliseconds(10)
    public var detectCallCount = 0
    
    public init() {}
    
    public func detect(_ audio: AudioBuffer) async throws -> [VADSegment] {
        detectCallCount += 1
        try await Task.sleep(for: processDelay)
        return mockSegments
    }
    
    public func process(_ input: AudioBuffer) async throws -> AudioBuffer {
        input
    }
    
    public func stream(_ input: AsyncStream<AudioBuffer>) -> AsyncThrowingStream<AudioBuffer, Error> {
        AsyncThrowingStream { continuation in
            Task {
                for await chunk in input {
                    continuation.yield(chunk)
                }
                continuation.finish()
            }
        }
    }
    
    public func streamDetection(_ audio: AsyncStream<AudioBuffer>) -> AsyncThrowingStream<VADSegment, Error> {
        AsyncThrowingStream { continuation in
            let producer = Task {
                do {
                    for segment in mockSegments {
                        try await Task.sleep(for: .milliseconds(5))
                        continuation.yield(segment)
                    }
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in producer.cancel() }
        }
    }
    
    public func reset() async {}
}

// MARK: - Mock Diarization

/// Mock diarization that returns predefined speaker timeline
public final class MockDiarization: DiarizationProvider, @unchecked Sendable {
    
    public let sampleRate: Int = 16000
    public let inputChannels: Int = 1
    public let outputChannels: Int = 1
    
    public var mockTimeline: SpeakerTimeline = SpeakerTimeline(segments: [
        DiarizedSegment(timeRange: TimeRange(start: 0.0, end: 2.5), speakerID: SpeakerID(0), confidence: 0.9),
        DiarizedSegment(timeRange: TimeRange(start: 3.0, end: 5.5), speakerID: SpeakerID(1), confidence: 0.85),
    ])
    
    public var processDelay: Duration = .milliseconds(10)
    public var diarizeCallCount = 0
    
    public init() {}
    
    public func diarize(_ audio: AudioBuffer) async throws -> SpeakerTimeline {
        diarizeCallCount += 1
        try await Task.sleep(for: processDelay)
        return mockTimeline
    }
    
    public func diarize(_ audio: AudioBuffer, vadHint: [VADSegment]) async throws -> SpeakerTimeline {
        diarizeCallCount += 1
        try await Task.sleep(for: processDelay)
        return mockTimeline
    }
    
    public func process(_ input: AudioBuffer) async throws -> AudioBuffer {
        input
    }
}

// MARK: - Mock Enhancer

/// Mock enhancer that applies a small modification to verify processing
public final class MockEnhancer: SpeechEnhancer, @unchecked Sendable {
    
    public let sampleRate: Int = 16000
    public let inputChannels: Int = 1
    public let outputChannels: Int = 1
    public let minChunkSize: Int = 512
    public let recommendedChunkSize: Int = 16000
    
    public var processDelay: Duration = .milliseconds(10)
    public var scaleFactor: Float = 0.99
    public var processCallCount = 0

    /// Rate of every buffer handed to `process`, in order. Lets tests assert how many
    /// conversions a chain actually performed rather than inferring it.
    public var receivedSampleRates: [Int] = []

    /// Enforce the provider contract, as a real provider does.
    public var enforcesSampleRate = true
    
    public init() {}
    
    public func process(_ input: AudioBuffer) async throws -> AudioBuffer {
        processCallCount += 1
        receivedSampleRates.append(input.sampleRate)
        if enforcesSampleRate {
            try validateSampleRate(input)
        }
        try await Task.sleep(for: processDelay)
        return AudioBuffer(
            samples: input.samples.map { $0 * scaleFactor },
            sampleRate: input.sampleRate,
            channels: input.channels
        )
    }
    
    public func stream(_ input: AsyncStream<AudioBuffer>) -> AsyncThrowingStream<AudioBuffer, Error> {
        AsyncThrowingStream { continuation in
            let producer = Task {
                do {
                    for await chunk in input {
                        let processed = try await process(chunk)
                        continuation.yield(processed)
                    }
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in producer.cancel() }
        }
    }
    
    public func reset() async {}
}

// MARK: - Mock Separator

/// Mock separator that splits audio into `outputCount` scaled copies
public final class MockSeparator: SpeechSeparator, @unchecked Sendable {
    
    public let sampleRate: Int = 16000
    public let inputChannels: Int = 1
    public let outputChannels: Int = 1

    /// Fixed at init, like real separation weights. The mock used to advertise
    /// `supportedSpeakerCounts = [2, 3]`, a capability no real provider has.
    public let outputCount: Int
    
    public var processDelay: Duration = .milliseconds(10)
    public var separateCallCount = 0
    
    public init(outputCount: Int = 2) {
        self.outputCount = outputCount
    }
    
    /// Every buffer handed to `separate`, in order. Lets a test assert *which* audio
    /// a stage was given - `useOriginal: true` is only meaningful if the original is
    /// what arrives.
    public var receivedInputs: [AudioBuffer] = []

    public func separate(_ audio: AudioBuffer) async throws -> [AudioBuffer] {
        separateCallCount += 1
        receivedInputs.append(audio)
        try await Task.sleep(for: processDelay)
        
        // Return scaled copies, one per output track
        return (0..<outputCount).map { index in
            let scale = 1.0 - Float(index) * 0.1  // Each track slightly different
            return AudioBuffer(
                samples: audio.samples.map { $0 * scale },
                sampleRate: audio.sampleRate,
                channels: audio.channels
            )
        }
    }
}

// MARK: - Mock Transcriber

/// Mock transcriber with predictable output
public final class MockTranscriber: Transcriber, @unchecked Sendable {
    
    public let sampleRate: Int = 16000
    public let inputChannels: Int = 1
    public let outputChannels: Int = 1
    
    public var mockTranscription = Transcription(
        text: "Hello world. This is a test.",
        segments: [
            TranscriptionSegment(text: "Hello world.", timeRange: TimeRange(start: 0, end: 1.5), confidence: 0.95),
            TranscriptionSegment(text: "This is a test.", timeRange: TimeRange(start: 1.5, end: 3.0), confidence: 0.92),
        ],
        language: "en"
    )
    
    public var processDelay: Duration = .milliseconds(10)
    public var transcribeCallCount = 0
    
    public init() {}
    
    public func transcribe(_ audio: AudioBuffer) async throws -> Transcription {
        transcribeCallCount += 1
        try await Task.sleep(for: processDelay)
        return mockTranscription
    }
    
    public func process(_ input: AudioBuffer) async throws -> AudioBuffer {
        input
    }
    
    public func streamTranscription(_ audio: AsyncStream<AudioBuffer>) -> AsyncThrowingStream<TranscriptionSegment, Error> {
        AsyncThrowingStream { continuation in
            let producer = Task {
                do {
                    for segment in mockTranscription.segments {
                        try await Task.sleep(for: .milliseconds(10))
                        continuation.yield(segment)
                    }
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in producer.cancel() }
        }
    }
}

// MARK: - Mock Upscaler

/// Mock upscaler that doubles sample rate
public final class MockUpscaler: AudioUpscaler, @unchecked Sendable {
    
    public let sampleRate: Int = 16000
    public let inputChannels: Int = 1
    public let outputChannels: Int = 1
    public let inputSampleRate: Int = 16000
    public let outputSampleRate: Int = 48000
    
    public var processDelay: Duration = .milliseconds(10)
    public var processCallCount = 0

    /// Rate of every buffer handed to `process`, in order.
    public var receivedSampleRates: [Int] = []

    /// Exact samples of the last buffer received. Lets a test detect whether audio
    /// was round-tripped through another rate before arriving.
    public var lastReceivedSamples: [Float] = []
    
    public init() {}
    
    public func process(_ input: AudioBuffer) async throws -> AudioBuffer {
        processCallCount += 1
        receivedSampleRates.append(input.sampleRate)
        lastReceivedSamples = input.samples
        try validateSampleRate(input)
        try await Task.sleep(for: processDelay)
        
        // Simple upsampling by tripling samples
        var upsampled: [Float] = []
        for sample in input.samples {
            upsampled.append(sample)
            upsampled.append(sample)
            upsampled.append(sample)
        }
        
        return AudioBuffer(
            samples: upsampled,
            sampleRate: outputSampleRate,
            channels: input.channels
        )
    }
}

// MARK: - Mock Classifier

/// Mock classifier that returns predefined classifications
public final class MockClassifier: SoundClassifier, @unchecked Sendable {
    
    public let sampleRate: Int = 16000
    public let inputChannels: Int = 1
    public let outputChannels: Int = 1
    
    public var mockClassifications: [SoundClassification] = [
        SoundClassification(label: "speech", confidence: 0.9, timeRange: TimeRange(start: 0, end: 2)),
        SoundClassification(label: "music", confidence: 0.7, timeRange: TimeRange(start: 2, end: 4)),
    ]
    
    public var processDelay: Duration = .milliseconds(10)
    public var classifyCallCount = 0
    
    public init() {}
    
    public func classify(_ audio: AudioBuffer) async throws -> [SoundClassification] {
        classifyCallCount += 1
        try await Task.sleep(for: processDelay)
        return mockClassifications
    }
    
    public func process(_ input: AudioBuffer) async throws -> AudioBuffer {
        input
    }
}

// MARK: - Mock Streaming Upscaler

/// An upscaler that streams, so the pipeline takes its progress-reporting path.
///
/// ``MockUpscaler`` is batch-only, which is why the streaming branch went untested
/// long enough for it to stop resampling its input.
public final class MockStreamingUpscaler: AudioUpscaler, StreamableOutput, @unchecked Sendable {

    public let sampleRate: Int = 16000
    public let inputChannels: Int = 1
    public let outputChannels: Int = 1
    public let inputSampleRate: Int = 16000
    public let outputSampleRate: Int = 48000

    /// Rate of every buffer handed to `process` or `processStream`, in order.
    public var receivedSampleRates: [Int] = []

    public init() {}

    private func upsample(_ input: AudioBuffer) -> AudioBuffer {
        var upsampled: [Float] = []
        upsampled.reserveCapacity(input.samples.count * 3)
        for sample in input.samples {
            upsampled.append(contentsOf: [sample, sample, sample])
        }
        return AudioBuffer(samples: upsampled, sampleRate: outputSampleRate, channels: input.channels)
    }

    public func process(_ input: AudioBuffer) async throws -> AudioBuffer {
        receivedSampleRates.append(input.sampleRate)
        try validateSampleRate(input)
        return upsample(input)
    }

    public nonisolated func processStream(_ input: AudioBuffer) -> AsyncThrowingStream<AudioBuffer, Error> {
        AsyncThrowingStream { continuation in
            Task {
                self.receivedSampleRates.append(input.sampleRate)
                do {
                    try self.validateSampleRate(input)
                } catch {
                    continuation.finish(throwing: error)
                    return
                }
                // Two chunks, so a consumer that only handles one is caught.
                let midpoint = input.samples.count / 2
                let head = AudioBuffer(samples: Array(input.samples[..<midpoint]),
                                       sampleRate: input.sampleRate, channels: input.channels)
                let tail = AudioBuffer(samples: Array(input.samples[midpoint...]),
                                       sampleRate: input.sampleRate, channels: input.channels)
                continuation.yield(self.upsample(head))
                continuation.yield(self.upsample(tail))
                continuation.finish()
            }
        }
    }
}

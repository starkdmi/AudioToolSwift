//
//  AudioTool.swift
//  AudioTool
//
//  Main unified API actor for audio ML processing
//

import Foundation
import AVFoundation
import AudioToolCore
@preconcurrency import AudioUtils


/// Main entry point - thread-safe model coordinator
public actor AudioEngine {
    
    // MARK: - Configuration
    
    private let configuration: AudioToolConfiguration
    
    // MARK: - Model Lifecycle Management
    
    /// Model lifecycle manager for memory tracking and LRU eviction
    public let modelManager: ModelResidency
    
    // MARK: - Model Providers (injectable for testing)
    
    internal var vadProvider: (any VADProvider)?
    internal var diarizationProvider: (any DiarizationProvider)?
    internal var enhancerProviders: [EnhancementModel: any SpeechEnhancer] = [:]
    internal var separatorProviders: [SeparationModel: any SpeechSeparator] = [:]
    internal var transcriberProviders: [TranscriptionModel: any Transcriber] = [:]
    internal var upscalerProvider: (any AudioUpscaler)?
    internal var classifierProvider: (any SoundClassifier)?
    internal var ussProvider: (any UniversalSoundSeparator)?
    internal var synthesizerProviders: [String: any SpeechSynthesizer] = [:]
    internal var translatorProviders: [TranslationModel: any TextTranslator] = [:]
    internal var textPreprocessorProviders: [String: any TextPreprocessor] = [:]
    internal var embeddingExtractorProvider: (any SpeakerEmbeddingExtractor)?
    
    // MARK: - Initialization
    
    /// Production initializer
    public init(
        configuration: AudioToolConfiguration = .default,
        modelManager: ModelResidency? = nil
    ) {
        self.configuration = configuration
        self.modelManager = modelManager ?? ModelResidency(
            memoryLimitBytes: configuration.modelMemoryLimit
        )
    }
    
    /// Testing initializer with injectable providers
    internal init(
        configuration: AudioToolConfiguration = .default,
        vad: (any VADProvider)? = nil,
        diarization: (any DiarizationProvider)? = nil,
        enhancer: (EnhancementModel, any SpeechEnhancer)? = nil,
        separator: (SeparationModel, any SpeechSeparator)? = nil,
        transcriber: (TranscriptionModel, any Transcriber)? = nil,
        upscaler: (any AudioUpscaler)? = nil,
        classifier: (any SoundClassifier)? = nil
    ) {
        self.configuration = configuration
        self.modelManager = ModelResidency(
            memoryLimitBytes: configuration.modelMemoryLimit
        )
        self.vadProvider = vad
        self.diarizationProvider = diarization
        if let (model, provider) = enhancer {
            self.enhancerProviders[model] = provider
        }
        if let (model, provider) = separator {
            self.separatorProviders[model] = provider
        }
        if let (model, provider) = transcriber {
            self.transcriberProviders[model] = provider
        }
        self.upscalerProvider = upscaler
        self.classifierProvider = classifier
    }
    
    // MARK: - Provider Registration (for external libraries like AudioToolMLX, AudioToolCoreML)

    /// Run `body` with `provider` resident and protected from eviction.
    ///
    /// Providers that conform to ``ManagedModel`` participate in memory accounting
    /// and LRU eviction; those that do not are used directly. Residency is engaged
    /// here, at the point of use, rather than at registration - which is both where
    /// the LRU timestamp is meaningful and the only place an evicted model can be
    /// brought back before someone tries to run inference on it.
    ///
    /// Registering a provider deliberately does *not* load it. An earlier version
    /// registered from the synchronous `register(...)` methods via a detached task,
    /// which meant a call that looked like bookkeeping could start a multi-hundred-
    /// megabyte download and swallow its error.
    ///
    /// Eviction remains best-effort in one respect: memory figures are per-provider
    /// estimates, not measurements.
    private func withResidency<T>(
        _ provider: Any,
        _ body: () async throws -> T
    ) async throws -> T {
        try await Self.withLease(on: provider, from: modelManager, body)
    }

    /// ``withResidency(_:_:)`` for a caller in any isolation, including none: the
    /// body runs where the caller does. ``enhanceStream(_:model:)`` and
    /// ``streamSynthesis(_:voice:model:)`` take their claims through here from off
    /// the actor.
    private static func withLease<T>(
        on provider: Any,
        from modelManager: ModelResidency,
        isolation: isolated (any Actor)? = #isolation,
        _ body: () async throws -> T
    ) async throws -> T {
        guard let managed = provider as? any ManagedModel else {
            return try await body()
        }
        let lease = try await modelManager.beginUse(managed)
        do {
            let value = try await body()
            await modelManager.endUse(lease)
            return value
        } catch {
            await modelManager.endUse(lease)
            throw error
        }
    }

    /// Convert once at the facade boundary to the exact format a provider declares.
    private func adaptedInput(
        _ audio: AudioToolCore.AudioBuffer,
        for processor: any AudioProcessor
    ) throws -> AudioToolCore.AudioBuffer {
        let channelAdapted = try audio.converted(toChannels: processor.inputChannels)
        return try channelAdapted.resampled(
            to: processor.sampleRate,
            quality: processor.preferredResamplingQuality
        )
    }

    /// Register an enhancement provider
    public func register(enhancer: any SpeechEnhancer, for model: EnhancementModel) {
        self.enhancerProviders[model] = enhancer
    }

    /// Register a voice-activity provider.
    ///
    /// Without this, ``detect(_:model:)`` throws ``AudioToolError/modelNotLoaded(_:)``
    /// and so do the pipeline's `detect()` and `analyze()` stages - `analyze` runs
    /// VAD and diarization concurrently and fails on the VAD half. The slot existed
    /// from the start but was reachable only from the internal testing initializer,
    /// which made two documented pipeline stages unusable outside this package.
    public func register(vad: any VADProvider) {
        self.vadProvider = vad
    }

    /// Register a diarization provider
    public func register(diarization: any DiarizationProvider) {
        self.diarizationProvider = diarization
    }

    /// Register a sound-classification provider.
    ///
    /// Same gap as ``register(vad:)``: ``classify(_:)`` and the pipeline's
    /// `classify()` stage had no way to be satisfied from outside the package.
    public func register(classifier: any SoundClassifier) {
        self.classifierProvider = classifier
    }
    
    /// Register a separator provider
    public func register(separator: any SpeechSeparator, for model: SeparationModel) {
        self.separatorProviders[model] = separator
    }
    
    /// Register an upscaler provider
    public func register(upscaler: any AudioUpscaler) {
        self.upscalerProvider = upscaler
    }
    
    /// Register a synthesizer provider
    public func register(synthesizer: any SpeechSynthesizer, for model: SynthesisModel) {
        self.synthesizerProviders[model.modelName] = synthesizer
    }
    
    /// Register a translation provider
    public func register(translator: any TextTranslator, for model: TranslationModel) {
        self.translatorProviders[model] = translator
    }
    
    /// Register a transcriber provider
    public func register(transcriber: any Transcriber, for model: TranscriptionModel) {
        self.transcriberProviders[model] = transcriber
    }
    
    /// Register a USS (Universal Sound Separation) provider
    public func register(uss: any UniversalSoundSeparator) {
        self.ussProvider = uss
    }
    
    /// Register a text preprocessor provider (e.g., RUAccent for Russian stress marking)
    public func register(preprocessor: any TextPreprocessor, for model: TextPreprocessorModel) {
        self.textPreprocessorProviders[model.modelName] = preprocessor
    }
    
    /// Register a speaker embedding extractor provider (e.g., WeSpeaker for voice matching)
    public func register(embeddingExtractor: any SpeakerEmbeddingExtractor) {
        self.embeddingExtractorProvider = embeddingExtractor
    }
    
    // MARK: - Audio I/O
    
    /// Load audio from file
    ///
    /// Decodes with SwiftAudio (AudioUtils), which returns one channel, and converts
    /// the rate with this package's own resampler at ``ResamplingQuality/auto``, so a
    /// file loaded at a rate and a buffer resampled to it are the same samples.
    /// Supports WAV, CAF, MP3, M4A, and other formats supported by AVFoundation.
    ///
    /// - Parameters:
    ///   - url: Path to audio file
    ///   - targetSampleRate: Optional target sample rate for resampling. If nil, preserves source sample rate.
    /// - Returns: Loaded audio buffer
    public func loadAudio(from url: URL, targetSampleRate: Int? = nil) async throws -> AudioToolCore.AudioBuffer {
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw AudioToolError.audioFileNotFound(url)
        }
        
        // The loader decodes and nothing more. Its own resampling is left out so that
        // there is one resampler here and not two to keep in step: SwiftAudio 1.5.0's
        // default interpolates upward and, downward, runs a converter that reads the
        // start of the file as what follows its end.
        let loader = AudioLoader(config: AudioLoader.Configuration(
            targetSampleRate: 48000,  // Ignored when resamplingMethod is .none
            maxDuration: 3600.0,  // 1 hour max
            normalizationMode: .none,
            resamplingMethod: .none
        ))
        
        let decoded: AudioToolCore.AudioBuffer
        do {
            // `loadBuffer`, not `loadMonoBuffer`. Both return one channel, and in
            // SwiftAudio 1.5.0 the second takes a mono buffer for interleaved stereo
            // at some lengths - about one in twelve at 44.1 and 48 kHz - and returns
            // every pair of frames averaged into one: half the audio.
            let audioData = try loader.loadBuffer(from: url)
            decoded = AudioToolCore.AudioBuffer(
                samples: audioData.samples,
                sampleRate: audioData.sampleRate,
                channels: 1
            )
        } catch let error as AudioLoaderError {
            // Map AudioLoader errors to AudioTool errors
            switch error {
            case .fileNotFound(let path):
                throw AudioToolError.audioFileNotFound(URL(fileURLWithPath: path))
            case .unsupportedFormat(let ext):
                throw AudioToolError.invalidAudioFormat(expected: "wav/mp3/m4a/flac", found: ext)
            case .fileTooLarge, .audioTooLong:
                throw AudioToolError.resourceUnavailable(error.localizedDescription)
            default:
                throw AudioToolError.resourceUnavailable(error.localizedDescription)
            }
        }
        
        guard let targetSampleRate, targetSampleRate != decoded.sampleRate else {
            return decoded
        }
        return try decoded.resampled(to: targetSampleRate, quality: .auto)
    }
    
    /// Save audio to file
    ///
    /// Exports audio buffer to a file in the specified format.
    ///
    /// The buffer's own channel count and sample rate are written; multi-channel
    /// audio stays multi-channel. `.wav`, `.m4a` and `.flac` produce those
    /// containers. `.mp3` throws - Apple platforms ship an MP3 decoder but no
    /// encoder, and the previous behaviour of writing WAV bytes to a `.mp3` path
    /// produced files that no downstream tool could make sense of.
    ///
    /// - Parameters:
    ///   - buffer: Audio buffer to save
    ///   - url: Destination file path
    ///   - format: Output format (default: .wav)
    /// - Throws: ``AudioToolError/invalidAudioFormat(expected:found:)`` for `.mp3`.
    public func saveAudio(_ buffer: AudioToolCore.AudioBuffer, to url: URL, format: AudioFormat = .wav) async throws {
        try AudioFileWriter.write(buffer, to: url, format: format)
    }
    
    // MARK: - Analysis
    
    /// Voice activity detection
    public func detect(
        _ audio: AudioToolCore.AudioBuffer,
        model: VADModel = .silero
    ) async throws -> [VADSegment] {
        guard let vad = vadProvider else {
            throw AudioToolError.modelNotLoaded("VAD")
        }
        
        // Resample to model's expected sample rate if needed
        let input = try adaptedInput(audio, for: vad)
        return try await withResidency(vad) { try await vad.detect(input) }
    }
    
    /// Speaker diarization
    public func diarize(
        _ audio: AudioToolCore.AudioBuffer,
        vadHint: [VADSegment]? = nil
    ) async throws -> SpeakerTimeline {
        guard let diarizer = diarizationProvider else {
            throw AudioToolError.modelNotLoaded("Diarization")
        }
        
        let input = try adaptedInput(audio, for: diarizer)
        
        return try await withResidency(diarizer) {
            if let hint = vadHint {
                return try await diarizer.diarize(input, vadHint: hint)
            } else {
                return try await diarizer.diarize(input)
            }
        }
    }
    
    /// Combined VAD + Diarization (parallel execution)
    public func analyze(_ audio: AudioToolCore.AudioBuffer) async throws -> AnalysisResult {
        async let vadResult = detect(audio)
        async let diarizeResult = diarize(audio)
        
        return AnalysisResult(
            segments: try await vadResult,
            speakers: try await diarizeResult
        )
    }
    
    // MARK: - Enhancement
    
    /// Enhance full audio
    ///
    /// - Parameters:
    ///   - audio: Input audio, at any rate
    ///   - model: Enhancement model to use
    ///   - preservingSampleRate: Return audio at the input's rate. On by default so a
    ///     single call is lossless in format terms. Pass `false` when composing
    ///     operations by hand, so the result can go straight into the next model
    ///     without a pointless round trip - a 16 kHz enhancer's output upsampled back
    ///     to 48 kHz and then downsampled again by the next stage is strictly worse
    ///     than leaving it at 16 kHz.
    public func enhance(
        _ audio: AudioToolCore.AudioBuffer,
        model: EnhancementModel = .mossformerSE16k,
        preservingSampleRate: Bool = true
    ) async throws -> AudioToolCore.AudioBuffer {
        guard let enhancer = enhancerProviders[model] else {
            throw AudioToolError.modelNotLoaded(model.modelName)
        }
        
        // Adapt to the provider's rate - it validates rather than resampling.
        let input = try adaptedInput(audio, for: enhancer)
        let output = try await withResidency(enhancer) { try await enhancer.process(input) }
        
        guard preservingSampleRate, output.sampleRate != audio.sampleRate else {
            return output
        }
        return try output.resampled(to: audio.sampleRate)
    }
    
    /// Enhance only speech segments (VAD-gated)
    public func enhance(
        _ audio: AudioToolCore.AudioBuffer,
        segments: [VADSegment],
        model: EnhancementModel = .mossformerSE16k,
        preservingSampleRate: Bool = true
    ) async throws -> AudioToolCore.AudioBuffer {
        guard let enhancer = enhancerProviders[model] else {
            throw AudioToolError.modelNotLoaded(model.modelName)
        }
        
        // Adapt to the provider's rate - it validates rather than resampling.
        let resampledAudio = try adaptedInput(audio, for: enhancer)
        
        var result = resampledAudio
        let speechSegments = segments.filter(\.isSpeech)
        
        // One residency bracket around the whole segment loop, not one per segment:
        // the model is in continuous use, and re-checking per chunk would only add
        // actor hops.
        try await withResidency(enhancer) {
            for segment in speechSegments {
                // Scale time ranges to resampled audio
                let scaledStart = segment.timeRange.start
                let scaledEnd = segment.timeRange.end
                let chunk = resampledAudio.slice(scaledStart..<scaledEnd)
                let enhanced = try await enhancer.process(chunk)
                result = result.replacing(scaledStart..<scaledEnd, with: enhanced)
            }
        }
        
        guard preservingSampleRate, result.sampleRate != audio.sampleRate else {
            return result
        }
        return try result.resampled(to: audio.sampleRate)
    }

    // MARK: - Live Enhancement

    /// Enhance live audio through a registered enhancer, keeping it resident until
    /// the stream ends.
    ///
    /// Forwards `input` to the enhancer's ``StreamableProcessor/stream(_:)`` and
    /// passes through whatever it yields. For a model that carries state across
    /// buffers, such as the causal Voice Isolator, that state lives as long as
    /// this stream does.
    ///
    /// The reason to call this rather than `stream(_:)` on the provider directly is
    /// residency. The engine evicts its least recently used idle model whenever it
    /// admits another, and a provider streaming on its own holds no claim against
    /// that, so an unrelated `enhance` call could unload it mid-stream. This stream
    /// holds the same claim a batch call does, for the whole of its life: the model
    /// is made resident when the stream is created (loaded, if it had been
    /// evicted) and released on every exit - the input ending, an error, the
    /// consumer cancelling, or the consumer dropping the stream. The release
    /// happens before the stream finishes, so a consumer that has seen the end
    /// can rely on the model being evictable again.
    ///
    /// Only an explicit ``unloadModel(_:)`` or ``unloadAllModels()`` still ends a
    /// stream early. That is deliberate, the same as for a batch call in flight.
    ///
    /// Two consequences of the claim being a batch call's claim, held longer. A
    /// stream opened while that model is being unloaded fails at once with
    /// ``AudioToolError/resourceUnavailable(_:)`` rather than waiting for the
    /// unload; open it again to reload the model. And while it is open, another
    /// instance with the same ``ManagedModel/modelId`` cannot be used through the
    /// engine - after re-registering a replacement, batch calls on it fail with
    /// ``AudioToolError/pipelineConfigurationInvalid(_:)`` until this stream ends.
    ///
    /// **Format.** Each buffer must already be at the enhancer's
    /// ``AudioProcessor/sampleRate``; a buffer at any other rate ends the stream
    /// with ``AudioToolError/sampleRateMismatch(expected:found:)`` before it
    /// reaches the model. Channels are adapted per buffer, as the batch API does,
    /// because a downmix is exact frame by frame. Rate conversion is not: every
    /// resampler here converts one whole buffer at a time, so resampling a live
    /// signal piecewise would restart the filter at every buffer edge and round
    /// each buffer's length separately, putting artefacts at the buffer rate into
    /// the model's state and drifting the output timeline. Convert at the source -
    /// an `AVAudioEngine` tap or `AVAudioConverter` keeps its filter state between
    /// buffers. Output is at the enhancer's rate.
    ///
    /// Buffers sent before the model is resident wait in `input`, so preload or
    /// `configure` the model before opening a stream on a live source.
    ///
    /// - Parameters:
    ///   - input: Live audio at the enhancer's sample rate.
    ///   - model: The registered enhancer to stream through.
    /// - Returns: The enhancer's output. Fails with
    ///   ``AudioToolError/modelNotLoaded(_:)`` at once if nothing is registered
    ///   for `model`.
    public func enhanceStream(
        _ input: AsyncStream<AudioToolCore.AudioBuffer>,
        model: EnhancementModel
    ) -> AsyncThrowingStream<AudioToolCore.AudioBuffer, Error> {
        guard let enhancer = enhancerProviders[model] else {
            return AsyncThrowingStream { continuation in
                continuation.finish(throwing: AudioToolError.modelNotLoaded(model.modelName))
            }
        }
        let residency = modelManager
        return AsyncThrowingStream { continuation in
            // Detached so no part of the stream runs on this actor - not its
            // start, not the lease release before its end, and not its buffers,
            // which a closure inheriting the actor would resume on after every
            // await. A batch call adapts its whole input synchronously on the
            // actor, and a live stream must not wait behind that. Detaching drops
            // the caller's priority unless it is passed on, and a live source is
            // the one place that priority matters.
            let producer = Task.detached(priority: Task.currentPriority) {
                do {
                    try await Self.runLiveEnhancement(
                        input,
                        through: enhancer,
                        residency: residency,
                        into: continuation
                    )
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { @Sendable _ in producer.cancel() }
        }
    }

    /// The stream's residency bracket: the same one every batch call takes, run
    /// off the actor.
    private static func runLiveEnhancement(
        _ input: AsyncStream<AudioToolCore.AudioBuffer>,
        through enhancer: any SpeechEnhancer,
        residency: ModelResidency,
        into continuation: AsyncThrowingStream<AudioToolCore.AudioBuffer, Error>.Continuation
    ) async throws {
        try await withLease(on: enhancer, from: residency) {
            try await forwardLiveEnhancement(input, through: enhancer, into: continuation)
        }
    }

    /// Pump `input` into the enhancer through a format check, and its output into
    /// `continuation`.
    ///
    /// Two child tasks so that either side can end the stream. A rejected buffer
    /// fails the pump, and the group then cancels the enhancer's stream rather than
    /// letting it see the input end and flush a tail nobody should hear. The
    /// enhancer's output ending - normally, after its input ended, or early -
    /// cancels the pump, which may still be waiting on a live source.
    private static func forwardLiveEnhancement(
        _ input: AsyncStream<AudioToolCore.AudioBuffer>,
        through enhancer: any SpeechEnhancer,
        into continuation: AsyncThrowingStream<AudioToolCore.AudioBuffer, Error>.Continuation
    ) async throws {
        let (adapted, adaptedContinuation) = AsyncStream<AudioToolCore.AudioBuffer>.makeStream()
        // Also on the error paths, after the enhancer's stream has been cancelled,
        // so a provider that ignores cancellation still sees its input end.
        defer { adaptedContinuation.finish() }

        // Each child returns whether it was the enhancer's output that ended.
        try await withThrowingTaskGroup(of: Bool.self) { group in
            group.addTask {
                for await chunk in input {
                    if Task.isCancelled { return false }
                    adaptedContinuation.yield(try adaptedLiveInput(chunk, for: enhancer))
                }
                // Cancellation also ends the loop above; only a real end of input
                // may tell the enhancer to flush. The pump never reports the
                // cancellation itself: whoever cancelled it has an outcome of its own.
                if Task.isCancelled { return false }
                adaptedContinuation.finish()
                return false
            }
            group.addTask {
                for try await output in enhancer.stream(adapted) {
                    try Task.checkCancellation()
                    if case .terminated = continuation.yield(output) {
                        throw CancellationError()
                    }
                }
                try Task.checkCancellation()
                return true
            }
            // `next()` rethrows the first failure at once, and leaving the group on
            // an error cancels the other child. `waitForAll()` would wait for both.
            while let outputEnded = try await group.next() {
                if outputEnded { group.cancelAll() }
            }
        }
    }

    /// One live buffer in the enhancer's format. See ``enhanceStream(_:model:)``
    /// for why the rate is checked rather than converted.
    private static func adaptedLiveInput(
        _ buffer: AudioToolCore.AudioBuffer,
        for enhancer: any SpeechEnhancer
    ) throws -> AudioToolCore.AudioBuffer {
        guard buffer.sampleRate == enhancer.sampleRate else {
            throw AudioToolError.sampleRateMismatch(
                expected: enhancer.sampleRate,
                found: buffer.sampleRate
            )
        }
        return try buffer.converted(toChannels: enhancer.inputChannels)
    }

    // MARK: - Separation

    /// Pick a separation model for a number of overlapping speakers.
    ///
    /// This is a policy choice, not a property of the models, which is why it lives on
    /// the facade rather than on `SeparationModel`: two speakers could reasonably be
    /// sent to either the clean 16 kHz model or the WHAMR one, and the right answer
    /// depends on your audio. The default here favours WHAMR because overlapping
    /// speech in real recordings is usually noisy.
    ///
    /// - Parameter overlappingSpeakers: Speaker count from diarization
    /// - Returns: A model, or nil when separation does not apply (0-1 speakers) or is
    ///   unsupported (4+).
    public static func separationModel(forOverlappingSpeakers overlappingSpeakers: Int) -> SeparationModel? {
        switch overlappingSpeakers {
        case 2: return .mossformerWhamr
        case 3: return .mossformer3spk
        default: return nil
        }
    }

    /// Separate speakers
    ///
    /// The track count comes from `model` - separation weights are trained for a
    /// fixed number of speakers - so there is no separate `speakers:` argument to
    /// disagree with it.
    public func separate(
        _ audio: AudioToolCore.AudioBuffer,
        model: SeparationModel = .mossformer2spk,
        preservingSampleRate: Bool = true
    ) async throws -> [AudioToolCore.AudioBuffer] {
        try await separate(audio, model: model,
                           preservingSampleRate: preservingSampleRate, onProgress: nil)
    }
    
    /// Separate speakers with progress reporting
    /// - Parameters:
    ///   - audio: Input audio buffer
    ///   - model: Separation model to use; determines how many tracks come back
    ///   - onProgress: Progress callback (0.0 to 100.0) as chunks are processed
    /// - Returns: Array of separated audio buffers, one per speaker
    public func separate(
        _ audio: AudioToolCore.AudioBuffer,
        model: SeparationModel = .mossformer2spk,
        preservingSampleRate: Bool = true,
        onProgress: ProgressCallback?
    ) async throws -> [AudioToolCore.AudioBuffer] {
        guard let separator = separatorProviders[model] else {
            throw AudioToolError.modelNotLoaded(model.modelName)
        }
        
        // Adapt to the provider's rate - it validates rather than resampling.
        let input = try adaptedInput(audio, for: separator)
        
        // Use progress-aware separation
        let outputs = try await withResidency(separator) {
            try await separator.separate(input, onProgress: onProgress)
        }
        
        guard preservingSampleRate, separator.sampleRate != audio.sampleRate else {
            return outputs
        }
        return try outputs.map { try $0.resampled(to: audio.sampleRate) }
    }
    
    // MARK: - Speaker Separation with Re-identification (NOT YET WORKING)
    
    /// Separate and identify speakers in overlapping audio
    ///
    /// - Warning: **Re-identification is unreliable.** Speaker re-identification after separation
    /// fails because the diarizer's speaker cache (spkcache) is contaminated with mixture audio
    /// during overlap periods. The separated clean audio doesn't match the contaminated cache.
    ///
    /// Current status: Separation works, but speaker IDs may be incorrect.
    /// Use `separate(_:model:)` directly and assign speakers manually.
    ///
    /// ## The Problem
    /// During diarization, the spkcache learns speaker characteristics from:
    /// - Single-speaker segments: Clean embeddings ✓
    /// - Overlapping segments: **Mixture** embeddings ✗ (contaminated)
    ///
    /// After separation, we have clean single-speaker audio, but the reference embeddings
    /// in spkcache are contaminated with mixture during those exact time periods.
    ///
    /// ## Possible Solutions (not yet implemented)
    /// - Extract speaker embeddings from non-overlapping segments only
    /// - Use a separate embedding model (WeSpeaker) with clean reference samples
    /// - Modify FluidAudio to support spkcache save/restore
    private func separateAndIdentify(
        _ audio: AudioToolCore.AudioBuffer,
        timeline: SpeakerTimeline,
        sourceTimeRange: TimeRange,
        onProgress: ProgressCallback? = nil
    ) async throws -> [SeparatedSpeakerTrack] {
        // Determine speaker count from overlap
        let overlappingSpeakers = timeline.segments.filter { segment in
            segment.timeRange.overlaps(with: sourceTimeRange)
        }
        let speakerCount = Set(overlappingSpeakers.map(\.speakerID)).count
        
        guard speakerCount >= 2 else {
            // No overlap - return single track without separation
            return [SeparatedSpeakerTrack(
                audio: audio,
                speakerSlot: nil,
                speakerID: overlappingSpeakers.first?.speakerID,
                confidence: 1.0,
                sourceTimeRange: sourceTimeRange,
                trackIndex: 0
            )]
        }
        
        // Select separation model based on speaker count
        let model = Self.separationModel(forOverlappingSpeakers: speakerCount)
        guard let separationModel = model else {
            throw AudioToolError.resourceUnavailable("No separation model available for \(speakerCount) speakers")
        }
        
        guard separatorProviders[separationModel] != nil else {
            throw AudioToolError.modelNotLoaded(separationModel.modelName)
        }
        
        // Separate audio
        await onProgress?(10.0)
        let separatedTracks = try await separate(audio, model: separationModel) { percent in
            // Map separation progress to 10-70% of total
            await onProgress?(10.0 + percent * 0.6)
        }
        await onProgress?(70.0)
        
        // Re-identify speakers using diarization provider
        guard let diarizer = diarizationProvider else {
            throw AudioToolError.modelNotLoaded("Diarization")
        }
        
        // Check if diarizer supports speaker identification
        // For now, we support FluidAudioSortformerProvider via protocol extension
        let identifiedTracks = try await withResidency(diarizer) {
            try await identifyTracksWithDiarizer(
                separatedTracks,
                diarizer: diarizer,
                timeline: timeline,
                sourceTimeRange: sourceTimeRange,
                onProgress: { percent in
                    // Map identification progress to 70-100% of total
                    await onProgress?(70.0 + percent * 0.3)
                }
            )
        }
        
        await onProgress?(100.0)
        return identifiedTracks
    }
    
    /// Identify separated tracks using the diarization provider
    private func identifyTracksWithDiarizer(
        _ tracks: [AudioToolCore.AudioBuffer],
        diarizer: any DiarizationProvider,
        timeline: SpeakerTimeline,
        sourceTimeRange: TimeRange,
        onProgress: ProgressCallback?
    ) async throws -> [SeparatedSpeakerTrack] {
        // Get speakers that were active in this time range
        let activeSegments = timeline.segments.filter { segment in
            segment.timeRange.overlaps(with: sourceTimeRange)
        }
        let activeSpeakers = Array(Set(activeSegments.map(\.speakerID)))
        
        // Build slot-to-speaker mapping
        var slotToSpeaker: [Int: SpeakerID] = [:]
        for speaker in activeSpeakers {
            // Extract slot number from speaker_X format
            if let slotStr = speaker.id.split(separator: "_").last,
               let slot = Int(slotStr) {
                slotToSpeaker[slot] = speaker
            }
        }
        
        var results: [SeparatedSpeakerTrack] = []
        
        // Check if diarizer supports direct speaker identification
        if let identifier = diarizer as? SpeakerIdentifier {
            // Try identifySpeaker() first
            for (index, track) in tracks.enumerated() {
                let progressPerTrack = 100.0 / Double(tracks.count)
                await onProgress?(Double(index) * progressPerTrack)
                
                let identifierInput = try adaptedInput(track, for: diarizer)
                let identification = try await identifier.identifySpeaker(identifierInput)
                let speakerSlot = identification.speakerSlot
                let mappedSpeaker = slotToSpeaker[speakerSlot]
                
                results.append(SeparatedSpeakerTrack(
                    audio: track,
                    speakerSlot: speakerSlot,
                    speakerID: mappedSpeaker,
                    confidence: identification.confidence,
                    sourceTimeRange: sourceTimeRange,
                    trackIndex: index
                ))
            }
            
            // Check if identification worked:
            // 1. All tracks should be matched to active speakers
            // 2. No duplicate assignments (multiple tracks assigned to same speaker)
            // NOTE: Re-identification is unreliable because the diarizer's spkcache
            // is contaminated with mixture audio during overlap periods.
            // For now, we just return what Sortformer gives, even if incomplete.
            let matchedCount = results.filter { $0.speakerID != nil }.count
            if matchedCount < tracks.count {
                // Some tracks couldn't be identified - this is expected with current limitations
                // Log for debugging but don't try unprofessional heuristics
            }
        } else {
            // Fallback: Use diarize() (may reset state, less accurate)
            for (index, track) in tracks.enumerated() {
                let progressPerTrack = 100.0 / Double(tracks.count)
                await onProgress?(Double(index) * progressPerTrack)
                
                let diarizerInput = try adaptedInput(track, for: diarizer)
                let trackTimeline = try await diarizer.diarize(diarizerInput)
                
                // Find dominant speaker from timeline
                var speakerDurations: [SpeakerID: Double] = [:]
                for segment in trackTimeline.segments {
                    speakerDurations[segment.speakerID, default: 0] += segment.timeRange.duration
                }
                
                let dominantSpeaker = speakerDurations.max(by: { $0.value < $1.value })?.key
                
                // Extract slot from speaker ID
                var speakerSlot: Int? = nil
                if let speaker = dominantSpeaker,
                   let slotStr = speaker.id.split(separator: "_").last,
                   let slot = Int(slotStr) {
                    speakerSlot = slot
                }
                
                // Calculate confidence based on dominant speaker's share
                let totalDuration = speakerDurations.values.reduce(0, +)
                let dominantDuration = speakerDurations[dominantSpeaker ?? SpeakerID("unknown")] ?? 0
                let confidence = totalDuration > 0 ? Float(dominantDuration / totalDuration) : 0.0
                
                results.append(SeparatedSpeakerTrack(
                    audio: track,
                    speakerSlot: speakerSlot,
                    speakerID: dominantSpeaker,
                    confidence: confidence,
                    sourceTimeRange: sourceTimeRange,
                    trackIndex: index
                ))
            }
        }
        
        await onProgress?(100.0)
        
        // Sort by speaker slot for consistent ordering
        return results.sorted { ($0.speakerSlot ?? 999) < ($1.speakerSlot ?? 999) }
    }
    
    // MARK: - Upscaling
    
    /// Super-resolution upscaling
    public func upscale(_ audio: AudioToolCore.AudioBuffer) async throws -> AudioToolCore.AudioBuffer {
        guard let upscaler = upscalerProvider else {
            throw AudioToolError.modelNotLoaded("Upscaler")
        }
        
        // Adapt to the upscaler's input rate. There is deliberately no
        // preservingSampleRate here: changing the rate is the entire operation, so
        // the result always comes back at the upscaler's output rate.
        let input = try adaptedInput(audio, for: upscaler)
        return try await withResidency(upscaler) { try await upscaler.process(input) }
    }
    
    // MARK: - Transcription
    
    /// Transcribe audio
    public func transcribe(
        _ audio: AudioToolCore.AudioBuffer,
        model: TranscriptionModel = .parakeet
    ) async throws -> Transcription {
        guard let transcriber = transcriberProviders[model] else {
            throw AudioToolError.modelNotLoaded(model.modelName)
        }
        
        let input = try adaptedInput(audio, for: transcriber)
        return try await withResidency(transcriber) { try await transcriber.transcribe(input) }
    }
    
    /// Transcribe audio with progress reporting
    /// - Parameters:
    ///   - audio: Audio buffer to transcribe
    ///   - model: Transcription model to use
    ///   - onProgress: Progress callback (0.0 to 100.0) as segments are recognized
    /// - Returns: Complete transcription result
    public func transcribe(
        _ audio: AudioToolCore.AudioBuffer,
        model: TranscriptionModel = .parakeet,
        onProgress: ProgressCallback?
    ) async throws -> Transcription {
        guard let transcriber = transcriberProviders[model] else {
            throw AudioToolError.modelNotLoaded(model.modelName)
        }
        
        let input = try adaptedInput(audio, for: transcriber)
        return try await withResidency(transcriber) {
            try await transcriber.transcribe(input, onProgress: onProgress)
        }
    }
    
    // MARK: - Transcription + Diarization Merge
    
    /// Merge transcription with speaker timeline to create speaker-attributed transcription
    ///
    /// For each transcription segment, finds the speaker with the most overlap at that timestamp.
    /// If multiple speakers are active (overlap region), marks the segment accordingly.
    ///
    /// - Parameters:
    ///   - transcription: ASR transcription result
    ///   - timeline: Speaker diarization timeline
    /// - Returns: Transcription with speaker attribution
    public func mergeTranscriptionWithTimeline(
        transcription: Transcription,
        timeline: SpeakerTimeline
    ) -> DiarizedTranscription {
        var diarizedSegments: [DiarizedTranscriptSegment] = []
        
        for segment in transcription.segments {
            // Find all speakers active during this segment
            let activeDiarizedSegments = timeline.segments.filter { diarizedSegment in
                diarizedSegment.timeRange.overlaps(with: segment.timeRange)
            }
            
            // Calculate overlap duration for each speaker
            var speakerOverlaps: [(speaker: SpeakerID, duration: Double, confidence: Float)] = []
            for diarizedSegment in activeDiarizedSegments {
                if let intersection = diarizedSegment.timeRange.intersection(with: segment.timeRange) {
                    speakerOverlaps.append((
                        speaker: diarizedSegment.speakerID,
                        duration: intersection.duration,
                        confidence: diarizedSegment.confidence
                    ))
                }
            }
            
            // Group by speaker and sum durations (a speaker may have multiple segments in range)
            var speakerTotalDurations: [SpeakerID: (duration: Double, maxConfidence: Float)] = [:]
            for overlap in speakerOverlaps {
                let existing = speakerTotalDurations[overlap.speaker] ?? (0, 0)
                speakerTotalDurations[overlap.speaker] = (
                    existing.duration + overlap.duration,
                    max(existing.maxConfidence, overlap.confidence)
                )
            }
            
            // Pick speaker with most overlap
            let bestMatch = speakerTotalDurations.max { $0.value.duration < $1.value.duration }
            let activeSpeakers = Array(speakerTotalDurations.keys).sorted { $0.id < $1.id }
            
            // Calculate attribution confidence:
            // - High if single speaker dominates the segment
            // - Low if multiple speakers with similar overlap
            let attributionConfidence: Float
            if let best = bestMatch, speakerTotalDurations.count == 1 {
                // Single speaker - use their diarization confidence
                attributionConfidence = best.value.maxConfidence
            } else if let best = bestMatch {
                // Multiple speakers - confidence based on dominance ratio
                let totalDuration = speakerTotalDurations.values.reduce(0) { $0 + $1.duration }
                let dominance = Float(best.value.duration / max(totalDuration, 0.001))
                attributionConfidence = dominance * best.value.maxConfidence
            } else {
                // No speaker found
                attributionConfidence = 0
            }
            
            let diarizedSegment = DiarizedTranscriptSegment(
                text: segment.text,
                timeRange: segment.timeRange,
                speakerID: bestMatch?.key,
                activeSpeakers: activeSpeakers,
                transcriptionConfidence: segment.confidence,
                attributionConfidence: attributionConfidence,
                translation: nil  // Translation not yet implemented
            )
            
            diarizedSegments.append(diarizedSegment)
        }
        
        return DiarizedTranscription(
            text: transcription.text,
            segments: diarizedSegments,
            language: transcription.language,
            translation: nil
        )
    }
    
    // MARK: - Classification
    
    /// Classify sounds
    public func classify(_ audio: AudioToolCore.AudioBuffer) async throws -> [SoundClassification] {
        guard let classifier = classifierProvider else {
            throw AudioToolError.modelNotLoaded("Classifier")
        }
        let input = try adaptedInput(audio, for: classifier)
        return try await withResidency(classifier) { try await classifier.classify(input) }
    }
    
    // MARK: - Speaker Embedding Extraction
    
    /// Extract speaker embedding from audio
    ///
    /// Uses WeSpeaker (or other registered extractor) to produce a 256-dimensional
    /// L2-normalized embedding vector that can be used for:
    /// - Speaker verification (is this the same speaker?)
    /// - Voice matching (find similar voices)
    /// - Speaker re-identification (for 5+ speaker scenarios)
    ///
    /// - Parameter audio: Audio buffer (will be resampled to 16kHz if needed)
    /// - Returns: L2-normalized embedding vector (typically 256 dimensions)
    /// - Throws: `AudioToolError.modelNotLoaded` if no embedding extractor registered
    ///
    /// Example:
    /// ```swift
    /// let voice = AudioEngine()
    /// voice.register(embeddingExtractor: speakerEmbeddingProvider)
    /// 
    /// let embedding1 = try await voice.extractSpeakerEmbedding(audio1)
    /// let embedding2 = try await voice.extractSpeakerEmbedding(audio2)
    /// let similarity = cosineSimilarity(embedding1, embedding2)
    /// ```
    public func extractSpeakerEmbedding(
        _ audio: AudioToolCore.AudioBuffer
    ) async throws -> [Float] {
        guard let extractor = embeddingExtractorProvider else {
            throw AudioToolError.modelNotLoaded("SpeakerEmbeddingExtractor")
        }
        let input = try adaptedInput(audio, for: extractor)
        return try await withResidency(extractor) { try await extractor.extractEmbedding(input) }
    }
    
    /// Extract speaker embeddings from multiple audio segments
    ///
    /// Batch version of `extractSpeakerEmbedding(_:)` for efficiency.
    ///
    /// - Parameter audioSegments: Array of audio buffers
    /// - Returns: Array of embedding vectors
    public func extractSpeakerEmbeddings(
        _ audioSegments: [AudioToolCore.AudioBuffer]
    ) async throws -> [[Float]] {
        guard let extractor = embeddingExtractorProvider else {
            throw AudioToolError.modelNotLoaded("SpeakerEmbeddingExtractor")
        }
        let inputs = try audioSegments.map { try adaptedInput($0, for: extractor) }
        return try await withResidency(extractor) { try await extractor.extractEmbeddings(inputs) }
    }
    
    /// Identify separated tracks using embedding similarity
    ///
    /// This is the fallback method for 5+ speaker scenarios where Sortformer
    /// cannot be used. It compares embeddings from separated tracks against
    /// reference embeddings from the diarization timeline.
    ///
    /// ## Algorithm
    /// 1. Extract embedding from each separated track
    /// 2. Compare against reference embeddings using cosine similarity
    /// 3. Assign best-matching speaker ID to each track
    ///
    /// - Parameters:
    ///   - tracks: Separated audio tracks to identify
    ///   - referenceEmbeddings: Map of speaker ID to reference embedding
    ///   - threshold: Minimum similarity threshold (default 0.7)
    /// - Returns: Array of identification results with speaker IDs and confidence
    ///
    /// Example:
    /// ```swift
    /// // Build reference embeddings from non-overlapping segments
    /// var referenceEmbeddings: [SpeakerID: [Float]] = [:]
    /// for speaker in timeline.speakerIDs {
    ///     let segment = timeline.longestNonOverlappingSegment(for: speaker)
    ///     let audio = fullAudio.slice(segment.timeRange)
    ///     referenceEmbeddings[speaker] = try await voice.extractSpeakerEmbedding(audio)
    /// }
    ///
    /// // Identify separated tracks
    /// let results = try await voice.identifyByEmbedding(
    ///     tracks: separatedTracks,
    ///     referenceEmbeddings: referenceEmbeddings
    /// )
    /// ```
    public func identifyByEmbedding(
        tracks: [AudioToolCore.AudioBuffer],
        referenceEmbeddings: [SpeakerID: [Float]],
        threshold: Float = 0.7
    ) async throws -> [EmbeddingIdentificationResult] {
        guard let extractor = embeddingExtractorProvider else {
            throw AudioToolError.modelNotLoaded("SpeakerEmbeddingExtractor")
        }
        
        // Extract embeddings for all tracks
        let inputs = try tracks.map { try adaptedInput($0, for: extractor) }
        let trackEmbeddings = try await withResidency(extractor) {
            try await extractor.extractEmbeddings(inputs)
        }
        
        var results: [EmbeddingIdentificationResult] = []
        
        for trackEmbedding in trackEmbeddings {
            // Find best matching reference speaker
            var bestMatch: SpeakerID?
            var bestSimilarity: Float = -1.0
            
            for (speakerID, refEmbedding) in referenceEmbeddings {
                let similarity = cosineSimilarity(trackEmbedding, refEmbedding)
                if similarity > bestSimilarity {
                    bestSimilarity = similarity
                    bestMatch = speakerID
                }
            }
            
            // Use "unknown" if no match or below threshold
            let matchedSpeaker = (bestSimilarity >= threshold && bestMatch != nil)
                ? bestMatch!
                : SpeakerID("unknown")
            
            results.append(EmbeddingIdentificationResult(
                speakerID: matchedSpeaker,
                similarity: max(0, bestSimilarity),
                embedding: trackEmbedding
            ))
        }
        
        return results
    }
    
    /// Compute cosine similarity between two embedding vectors
    private func cosineSimilarity(_ a: [Float], _ b: [Float]) -> Float {
        guard a.count == b.count, !a.isEmpty else { return 0.0 }
        
        var dotProduct: Float = 0.0
        var normA: Float = 0.0
        var normB: Float = 0.0
        
        for i in 0..<a.count {
            dotProduct += a[i] * b[i]
            normA += a[i] * a[i]
            normB += b[i] * b[i]
        }
        
        let denominator = sqrt(normA) * sqrt(normB)
        guard denominator > 0 else { return 0.0 }
        
        return dotProduct / denominator
    }
    
    // MARK: - Speech Synthesis
    
    /// Synthesize text to speech
    /// - Parameters:
    ///   - text: Text to synthesize
    ///   - voice: Voice identifier (must be loaded by the provider)
    ///   - model: Synthesis model to use
    /// - Returns: Audio buffer with synthesized speech
    public func synthesize(
        _ text: String,
        voice: String,
        model: SynthesisModel = .kokoro(language: .americanEnglish, voice: "af_heart")
    ) async throws -> AudioToolCore.AudioBuffer {
        guard let synthesizer = synthesizerProviders[model.modelName] else {
            throw AudioToolError.modelNotLoaded(model.modelName)
        }
        return try await withResidency(synthesizer) { try await synthesizer.synthesize(text, voice: voice) }
    }
    
    /// Synthesized audio from a registered synthesizer, delivered as a stream.
    ///
    /// Passes through whatever the provider yields, holding residency for the
    /// duration. How much that buys depends on the provider: Apple TTS streams
    /// incrementally, while Kokoro and Chatterbox currently yield one buffer for the
    /// whole utterance.
    ///
    /// Runs off the engine actor, as ``enhanceStream(_:model:)`` does: neither its
    /// chunks nor its end wait behind a batch call that is adapting its input on
    /// the actor.
    ///
    /// - Parameters:
    ///   - text: Text to synthesize
    ///   - voice: Voice identifier
    ///   - model: Synthesis model to use
    /// - Returns: Async stream of audio chunks
    public func streamSynthesis(
        _ text: String,
        voice: String,
        model: SynthesisModel = .kokoro(language: .americanEnglish, voice: "af_heart")
    ) -> AsyncThrowingStream<AudioToolCore.AudioBuffer, Error> {
        guard let synthesizer = synthesizerProviders[model.modelName] else {
            return AsyncThrowingStream { continuation in
                continuation.finish(throwing: AudioToolError.modelNotLoaded(model.modelName))
            }
        }
        let residency = modelManager
        return AsyncThrowingStream { continuation in
            // Detached, at the caller's priority; see `enhanceStream`. A `Task {}`
            // here inherits this actor. The loop itself escaped it only because
            // its closure captures nothing isolated - which nonisolated(nonsending)
            // by default would undo - but the task's start, and the lease release
            // that precedes `finish()`, ran on the actor and waited behind
            // whatever held it.
            let producer = Task.detached(priority: Task.currentPriority) {
                do {
                    try await Self.withLease(on: synthesizer, from: residency) {
                        let upstream = synthesizer.streamSynthesis(text, voice: voice)
                        for try await chunk in upstream {
                            try Task.checkCancellation()
                            if case .terminated = continuation.yield(chunk) {
                                throw CancellationError()
                            }
                        }
                    }
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { @Sendable _ in
                producer.cancel()
            }
        }
    }
    
    // MARK: - Translation
    
    /// Translate text
    /// - Parameters:
    ///   - text: Source text to translate
    ///   - source: Source language code (BCP-47) or nil for auto-detect
    ///   - target: Target language code (BCP-47)
    ///   - model: Translation model to use
    /// - Returns: Translation result
    public func translate(
        _ text: String,
        from source: String? = nil,
        to target: String,
        model: TranslationModel = .appleTranslation
    ) async throws -> TranslationResult {
        guard let translator = translatorProviders[model] else {
            throw AudioToolError.modelNotLoaded(model.modelName)
        }
        return try await withResidency(translator) {
            try await translator.translate(text, from: source, to: target)
        }
    }
    
    /// Translate batch of texts
    /// - Parameters:
    ///   - texts: Array of source texts
    ///   - source: Source language code (BCP-47) or nil for auto-detect
    ///   - target: Target language code (BCP-47)
    ///   - model: Translation model to use
    /// - Returns: Batch translation result
    public func translateBatch(
        _ texts: [String],
        from source: String? = nil,
        to target: String,
        model: TranslationModel = .appleTranslation
    ) async throws -> BatchTranslationResult {
        guard let translator = translatorProviders[model] else {
            throw AudioToolError.modelNotLoaded(model.modelName)
        }
        return try await withResidency(translator) {
            try await translator.translateBatch(texts, from: source, to: target)
        }
    }
    
    // MARK: - Text Preprocessing
    
    /// Preprocess text (e.g., add stress marks for Russian TTS)
    ///
    /// Text preprocessing transforms input text before TTS synthesis.
    /// For example, RUAccent adds stress marks to Russian text.
    ///
    /// - Parameters:
    ///   - text: Input text to preprocess
    ///   - model: Preprocessing model to use
    /// - Returns: Preprocessed text
    ///
    /// Example:
    /// ```swift
    /// let stressed = try await voice.preprocess("привет мир", model: .ruaccent(profile: .balanced))
    /// // stressed = "прив+ет м+ир"
    /// ```
    public func preprocess(
        _ text: String,
        model: TextPreprocessorModel
    ) throws -> String {
        guard let preprocessor = textPreprocessorProviders[model.modelName] else {
            throw AudioToolError.modelNotLoaded(model.modelName)
        }
        return try preprocessor.process(text)
    }
    
    // MARK: - Pipeline Builder
    
    /// Create declarative pipeline
    public nonisolated func pipeline() -> PipelineBuilder {
        PipelineBuilder(voice: self)
    }
    
    // MARK: - Pipeline Execution
    
    /// Execute pipeline (internal)
    /// Run a pipeline.
    ///
    /// Audio is carried between stages at whatever rate the previous stage produced,
    /// and converted only when the next stage needs a different one. Stages used to
    /// resample to their model's rate and then back again, so a chain compounded
    /// conversions: enhance at 16 kHz followed by upscale, on 48 kHz input, ran
    /// 48 -> 16 -> 48 -> 16 -> 48. The two middle conversions cancelled out on paper
    /// and destroyed signal in practice.
    ///
    /// - Parameter outputSampleRate: Rate for the returned audio. Defaults to the
    ///   input's rate, so callers who do not care see no change.
    internal func executePipeline(
        _ pipeline: PipelineBuilder,
        audio: AudioToolCore.AudioBuffer,
        outputSampleRate: Int? = nil,
        eventHandler: (@Sendable (PipelineEvent) async -> Void)? = nil
    ) async throws -> PipelineResult {
        try await runPipeline(
            pipeline,
            audio: audio,
            outputSampleRate: outputSampleRate,
            inheriting: nil,
            eventHandler: eventHandler
        ).result
    }

    /// What a nested run tells its parent beyond the result itself.
    private struct PipelineRun {
        let result: PipelineResult
        /// The rate the run wants its audio delivered at. A nested run reports this
        /// upward instead of converting, so an `upscale` inside a branch is not
        /// undone by the parent's edge conversion.
        let targetSampleRate: Int
    }

    /// The pipeline loop.
    ///
    /// - Parameter parentContext: The enclosing run's context, for a nested run.
    ///   Nesting used to start from scratch: every recursive call seeded
    ///   `originalAudio` with whatever audio it was handed, so a `separate(useOriginal:
    ///   true)` inside a `conditionally` branch received the already-enhanced audio
    ///   that `useOriginal` exists to bypass, and `analysis` came back nil - which is
    ///   what made `separateOverlappingSpeakers` silently skip its three-speaker
    ///   branch, since that branch's condition reads `context.analysis`.
    ///   `nil` marks a top-level run: the audio it is given is the original.
    private func runPipeline(
        _ pipeline: PipelineBuilder,
        audio: AudioToolCore.AudioBuffer,
        outputSampleRate: Int? = nil,
        inheriting parentContext: PipelineContext?,
        eventHandler: (@Sendable (PipelineEvent) async -> Void)? = nil
    ) async throws -> PipelineRun {
        let isNested = parentContext != nil
        let startTime = ContinuousClock.now
        var metrics = PipelineMetrics()

        var context = PipelineContext(
            analysis: parentContext?.analysis,
            currentAudio: audio,
            originalAudio: parentContext?.originalAudio ?? audio
        )

        var result = PipelineResult(metrics: metrics)

        // Where the audio should end up. Defaults to the caller's rate so a pipeline
        // is format-neutral, but a stage whose whole purpose is to change the rate -
        // upscaling - raises it, because converting that back down would discard
        // exactly what the stage was asked to produce. An explicit outputSampleRate
        // always wins.
        var targetOutputRate = outputSampleRate ?? audio.sampleRate
        
        for stage in pipeline.stages {
            try Task.checkCancellation()
            
            let stageStart = ContinuousClock.now
            let stageName = stage.name
            
            switch stage.type {
            case .detect:
                await eventHandler?(.progress(stage: stageName, percent: 0))
                
                // Use progress-aware detection if available
                let progressCallback: ProgressCallback? = if let handler = eventHandler {
                    { @Sendable percent in
                        await handler(.progress(stage: stageName, percent: percent))
                    }
                } else {
                    nil
                }
                
                let segments: [VADSegment]
                if let vad = vadProvider {
                    let input = try adaptedInput(context.currentAudio, for: vad)
                    segments = try await withResidency(vad) {
                        try await vad.detect(input, onProgress: progressCallback)
                    }
                } else {
                    throw AudioToolError.modelNotLoaded("VAD")
                }
                
                let timeline = SpeakerTimeline(segments: [])
                context = PipelineContext(
                    analysis: AnalysisResult(segments: segments, speakers: timeline),
                    currentAudio: context.currentAudio,
                    originalAudio: context.originalAudio
                )
                result = PipelineResult(
                    audio: result.audio,
                    separatedTracks: result.separatedTracks,
                    identifiedTracks: result.identifiedTracks,
                    ussSeparated: result.ussSeparated,
                    transcription: result.transcription,
                    diarizedTranscription: result.diarizedTranscription,
                    classifications: result.classifications,
                    analysis: context.analysis,
                    metrics: result.metrics
                )
                await eventHandler?(.progress(stage: stageName, percent: 100))
                
            case .diarize:
                await eventHandler?(.progress(stage: stageName, percent: 0))
                
                // Use progress-aware diarization if available
                let progressCallback: ProgressCallback? = if let handler = eventHandler {
                    { @Sendable percent in
                        await handler(.progress(stage: stageName, percent: percent))
                    }
                } else {
                    nil
                }
                
                let timeline: SpeakerTimeline
                if let diarizer = diarizationProvider {
                    let input = try adaptedInput(context.currentAudio, for: diarizer)
                    timeline = try await withResidency(diarizer) {
                        try await diarizer.diarize(input, onProgress: progressCallback)
                    }
                } else {
                    throw AudioToolError.modelNotLoaded("Diarization")
                }
                
                let segments = context.analysis?.segments ?? []
                context = PipelineContext(
                    analysis: AnalysisResult(segments: segments, speakers: timeline),
                    currentAudio: context.currentAudio,
                    originalAudio: context.originalAudio
                )
                result = PipelineResult(
                    audio: result.audio,
                    separatedTracks: result.separatedTracks,
                    identifiedTracks: result.identifiedTracks,
                    ussSeparated: result.ussSeparated,
                    transcription: result.transcription,
                    diarizedTranscription: result.diarizedTranscription,
                    classifications: result.classifications,
                    analysis: context.analysis,
                    metrics: result.metrics
                )
                await eventHandler?(.progress(stage: stageName, percent: 100))
                
            case .analyze:
                await eventHandler?(.progress(stage: stageName, percent: 0))
                let analysis = try await analyze(context.currentAudio)
                context = PipelineContext(
                    analysis: analysis,
                    currentAudio: context.currentAudio,
                    originalAudio: context.originalAudio
                )
                result = PipelineResult(
                    audio: result.audio,
                    separatedTracks: result.separatedTracks,
                    identifiedTracks: result.identifiedTracks,
                    ussSeparated: result.ussSeparated,
                    transcription: result.transcription,
                    diarizedTranscription: result.diarizedTranscription,
                    classifications: result.classifications,
                    analysis: analysis,
                    metrics: result.metrics
                )
                await eventHandler?(.analysisComplete(analysis))
                await eventHandler?(.progress(stage: stageName, percent: 100))
                
            case .enhance(let model):
                await eventHandler?(.progress(stage: stageName, percent: 0))
                guard let enhancer = enhancerProviders[model] else {
                    throw AudioToolError.modelNotLoaded(model.modelName)
                }
                let speechSegments = context.analysis?.speechSegments ?? []
                let enhanced: AudioToolCore.AudioBuffer
                if let eventHandler, let streamable = enhancer as? StreamableOutput {
                    enhanced = try await withResidency(enhancer) {
                        // The provider's rate and the provider's resampler - the batch path
                        // already went through the facade for both. Using `model.sampleRate`
                        // and the default resampler here made the streaming result differ
                        // from the batch one for no reason a caller could see.
                        let resampledAudio = try adaptedInput(context.currentAudio, for: enhancer)
                        if !speechSegments.isEmpty {
                            let totalSpeechSamples = speechSegments.reduce(0) { partial, segment in
                                partial + Int(segment.timeRange.duration * Double(enhancer.sampleRate))
                            }
                            var processedSamples = 0
                            var resultBuffer = resampledAudio
                            for segment in speechSegments {
                                let chunk = resampledAudio.slice(segment.timeRange.start..<segment.timeRange.end)
                                var segmentSamples: [Float] = []
                                segmentSamples.reserveCapacity(chunk.samples.count)
                                for try await processedChunk in streamable.processStream(chunk) {
                                    segmentSamples.append(contentsOf: processedChunk.samples)
                                    processedSamples += processedChunk.samples.count
                                    let percent = min(100.0, Double(processedSamples) / Double(max(totalSpeechSamples, 1)) * 100)
                                    await eventHandler(.progress(stage: stageName, percent: percent))
                                }
                                let processedSegment = AudioBuffer(
                                    samples: segmentSamples,
                                    sampleRate: resampledAudio.sampleRate,
                                    channels: resampledAudio.channels
                                )
                                resultBuffer = resultBuffer.replacing(segment.timeRange.start..<segment.timeRange.end, with: processedSegment)
                            }
                            // Stays at the model's rate; converted once on the way out.
                            return resultBuffer
                        } else {
                            let totalSamples = resampledAudio.samples.count
                            var processedSamples = 0
                            var streamedSamples: [Float] = []
                            streamedSamples.reserveCapacity(totalSamples)
                            for try await processedChunk in streamable.processStream(resampledAudio) {
                                streamedSamples.append(contentsOf: processedChunk.samples)
                                processedSamples += processedChunk.samples.count
                                let percent = min(100.0, Double(processedSamples) / Double(max(totalSamples, 1)) * 100)
                                await eventHandler(.progress(stage: stageName, percent: percent))
                            }
                            let streamed = AudioBuffer(
                                samples: streamedSamples,
                                sampleRate: resampledAudio.sampleRate,
                                channels: resampledAudio.channels
                            )
                            // Stays at the model's rate; converted once on the way out.
                            return streamed
                        }
                    }
                } else {
                    if !speechSegments.isEmpty {
                        enhanced = try await enhance(context.currentAudio, segments: speechSegments,
                                                     model: model, preservingSampleRate: false)
                    } else {
                        enhanced = try await enhance(context.currentAudio, model: model,
                                                     preservingSampleRate: false)
                    }
                }
                await eventHandler?(.progress(stage: stageName, percent: 100))
                context = PipelineContext(
                    analysis: context.analysis,
                    currentAudio: enhanced,
                    originalAudio: context.originalAudio
                )
                result = PipelineResult(
                    audio: enhanced,
                    separatedTracks: result.separatedTracks,
                    identifiedTracks: result.identifiedTracks,
                    ussSeparated: result.ussSeparated,
                    transcription: result.transcription,
                    diarizedTranscription: result.diarizedTranscription,
                    classifications: result.classifications,
                    analysis: result.analysis,
                    metrics: result.metrics
                )
                
            case .separate(let speakers, let useOriginal):
                await eventHandler?(.progress(stage: stageName, percent: 0))
                let inputAudio = useOriginal ? context.originalAudio : context.currentAudio
                
                // Use progress-aware separation
                let progressCallback: ProgressCallback? = if let handler = eventHandler {
                    { @Sendable percent in
                        await handler(.progress(stage: stageName, percent: percent))
                    }
                } else {
                    nil
                }
                
                // Auto-select model based on speaker count.
                //
                // Exhaustive rather than a ternary on `== 3`. Only two models exist,
                // and the ternary silently routed every other count - 0, 1, 4, a
                // negative - to two-speaker WHAMR, so a pipeline asking for five
                // speakers got two tracks back and no indication that the request
                // had not been honoured.
                let model: SeparationModel
                switch speakers {
                case 2: model = .mossformerWhamr
                case 3: model = .mossformer3spk
                default:
                    throw AudioToolError.pipelineConfigurationInvalid(
                        "separate(speakers: \(speakers)) is not supported. "
                        + "Available separation models handle 2 or 3 speakers."
                    )
                }
                let tracks = try await separate(inputAudio, model: model, onProgress: progressCallback)
                
                result = PipelineResult(
                    audio: result.audio,
                    separatedTracks: tracks,
                    identifiedTracks: result.identifiedTracks,
                    ussSeparated: result.ussSeparated,
                    transcription: result.transcription,
                    diarizedTranscription: result.diarizedTranscription,
                    classifications: result.classifications,
                    analysis: result.analysis,
                    metrics: result.metrics
                )
                // Note: 100% progress already emitted by separator
                
            case .separateOverlap(let handling, let useOriginal):
                await eventHandler?(.progress(stage: stageName, percent: 0))
                
                guard let analysis = context.analysis else {
                    throw AudioToolError.pipelineConfigurationInvalid("separateOverlap requires diarize() stage first")
                }
                
                // Skip if not handling overlaps
                if handling == .skip {
                    await eventHandler?(.progress(stage: stageName, percent: 100))
                    continue
                }
                
                let timeline = analysis.speakers
                let overlaps = timeline.overlappingRanges()
                
                // Skip if no overlaps
                if overlaps.isEmpty {
                    await eventHandler?(.progress(stage: stageName, percent: 100))
                    continue
                }
                
                let inputAudio = useOriginal ? context.originalAudio : context.currentAudio
                var allIdentifiedTracks: [SeparatedSpeakerTrack] = []
                
                for (idx, overlapRange) in overlaps.enumerated() {
                    // Emit overlap detected event
                    let overlapSegments = timeline.segments.filter { $0.timeRange.overlaps(with: overlapRange) }
                    let speakerCount = Set(overlapSegments.map(\.speakerID)).count
                    await eventHandler?(.overlapDetected(timeRange: overlapRange, speakerCount: speakerCount))
                    
                    // Skip if we can't separate (1 or 4+ speakers)
                    guard speakerCount >= 2 && speakerCount <= 3 else {
                        let overlapProgress = Double(idx + 1) / Double(overlaps.count) * 100.0
                        await eventHandler?(.progress(stage: stageName, percent: overlapProgress))
                        continue
                    }
                    
                    // Extract overlap audio
                    let overlapAudio = inputAudio.slice(overlapRange.start..<overlapRange.end)
                    
                    if handling == .separate {
                        // Just separate, don't identify
                        let model = Self.separationModel(forOverlappingSpeakers: speakerCount)!
                        let tracks = try await separate(overlapAudio, model: model)
                        
                        for (trackIdx, track) in tracks.enumerated() {
                            let separatedTrack = SeparatedSpeakerTrack(
                                audio: track,
                                speakerSlot: nil,
                                speakerID: nil,
                                confidence: 0,
                                sourceTimeRange: overlapRange,
                                trackIndex: trackIdx
                            )
                            allIdentifiedTracks.append(separatedTrack)
                        }
                    } else {
                        // .separateAndIdentify or .separateIdentifyAndMerge requested
                        // Note: Re-identification is currently unreliable because spkcache is
                        // contaminated with mixture audio during overlap periods.
                        // For now, we just separate without reliable speaker identification.
                        let model = Self.separationModel(forOverlappingSpeakers: speakerCount)!
                        let tracks = try await separate(overlapAudio, model: model)
                        
                        for (trackIdx, track) in tracks.enumerated() {
                            let separatedTrack = SeparatedSpeakerTrack(
                                audio: track,
                                speakerSlot: nil,
                                speakerID: nil,  // Cannot reliably identify - see note above
                                confidence: 0,
                                sourceTimeRange: overlapRange,
                                trackIndex: trackIdx
                            )
                            allIdentifiedTracks.append(separatedTrack)
                            await eventHandler?(.trackIdentified(track: separatedTrack))
                        }
                    }
                    
                    let overlapProgress = Double(idx + 1) / Double(overlaps.count) * 100.0
                    await eventHandler?(.progress(stage: stageName, percent: overlapProgress))
                }
                
                result = PipelineResult(
                    audio: result.audio,
                    separatedTracks: result.separatedTracks,
                    identifiedTracks: allIdentifiedTracks.isEmpty ? nil : allIdentifiedTracks,
                    ussSeparated: result.ussSeparated,
                    transcription: result.transcription,
                    diarizedTranscription: result.diarizedTranscription,
                    classifications: result.classifications,
                    analysis: result.analysis,
                    metrics: result.metrics
                )
                
            case .separateUSS(let targets):
                await eventHandler?(.progress(stage: stageName, percent: 0))
                guard let uss = ussProvider else {
                    throw AudioToolError.modelNotLoaded("USS")
                }
                
                // Resample to USS sample rate (32kHz)
                let ussInput = try adaptedInput(context.currentAudio, for: uss)
                
                // Use progress-aware multi-type separation
                let progressCallback: ProgressCallback? = if let handler = eventHandler {
                    { @Sendable percent in
                        await handler(.progress(stage: stageName, percent: percent))
                    }
                } else {
                    nil
                }
                
                // Process each type and emit per-embedding progress
                let ussSeparatedResults: [SoundEmbedding: AudioToolCore.AudioBuffer] = try await withResidency(uss) {
                    var outputs: [SoundEmbedding: AudioToolCore.AudioBuffer] = [:]
                    for (idx, target) in targets.enumerated() {
                        try Task.checkCancellation()
                        let separated = try await uss.separateSound(ussInput, target: target)
                        outputs[target] = separated

                        // Emit per-embedding event
                        await eventHandler?(.ussSeparated(target: target, audio: separated))

                        // Emit progress per embedding
                        let percent = Double(idx + 1) / Double(targets.count) * 100.0
                        await progressCallback?(percent)
                    }
                    return outputs
                }
                
                result = PipelineResult(
                    audio: result.audio,
                    separatedTracks: result.separatedTracks,
                    identifiedTracks: result.identifiedTracks,
                    ussSeparated: ussSeparatedResults,
                    transcription: result.transcription,
                    diarizedTranscription: result.diarizedTranscription,
                    classifications: result.classifications,
                    analysis: result.analysis,
                    metrics: result.metrics
                )
                // Note: 100% progress already emitted in the loop above
                
            case .upscale:
                await eventHandler?(.progress(stage: stageName, percent: 0))
                guard let upscaler = upscalerProvider else {
                    throw AudioToolError.modelNotLoaded("Upscaler")
                }
                
                let upscaled: AudioToolCore.AudioBuffer
                
                // Use streaming for progress reporting if supported
                if let eventHandler, let streamable = upscaler as? StreamableOutput {
                    upscaled = try await withResidency(upscaler) {
                        // Adapt to the upscaler's input rate before handing it over.
                        // The batch path below does this via `upscale(_:)`; the streaming
                        // path did not, so once the provider started validating its rate,
                        // an upscale pipeline on 44.1/48 kHz audio threw sampleRateMismatch
                        // the moment a progress handler was attached - the same call
                        // succeeded without one.
                        let inputAudio = try adaptedInput(context.currentAudio, for: upscaler)
                        let totalSamples = inputAudio.samples.count
                        var processedSamples = 0
                        var streamedSamples: [Float] = []
                        let expansion = max(1, upscaler.outputSampleRate / max(upscaler.sampleRate, 1))
                        streamedSamples.reserveCapacity(totalSamples * expansion)

                        for try await processedChunk in streamable.processStream(inputAudio) {
                            streamedSamples.append(contentsOf: processedChunk.samples)
                            processedSamples += processedChunk.samples.count
                            let estimatedTotalOutput = totalSamples * expansion
                            let percent = min(100.0, Double(processedSamples) / Double(max(estimatedTotalOutput, 1)) * 100)
                            await eventHandler(.progress(stage: stageName, percent: percent))
                        }

                        return AudioBuffer(
                            samples: streamedSamples,
                            sampleRate: upscaler.outputSampleRate,
                            channels: inputAudio.channels
                        )
                    }
                } else {
                    // Fallback to batch processing
                    upscaled = try await upscale(context.currentAudio)
                }
                
                if outputSampleRate == nil {
                    targetOutputRate = upscaled.sampleRate
                }
                
                context = PipelineContext(
                    analysis: context.analysis,
                    currentAudio: upscaled,
                    originalAudio: context.originalAudio
                )
                result = PipelineResult(
                    // Must be `upscaled`, not `result.audio`. Carrying the previous
                    // stage's buffer forward ran the upscaler and threw its output
                    // away, returning the enhancer's audio merely resampled up.
                    audio: upscaled,
                    separatedTracks: result.separatedTracks,
                    identifiedTracks: result.identifiedTracks,
                    ussSeparated: result.ussSeparated,
                    transcription: result.transcription,
                    diarizedTranscription: result.diarizedTranscription,
                    classifications: result.classifications,
                    analysis: context.analysis,
                    metrics: result.metrics
                )
                await eventHandler?(.progress(stage: stageName, percent: 100))
                
            case .transcribe(let model):
                await eventHandler?(.progress(stage: stageName, percent: 0))
                
                // Use progress-aware transcription
                // For batch transcribers this reports 100% at end; streaming transcribers can report per-segment
                let transcription = try await transcribe(context.currentAudio, model: model) { percent in
                    await eventHandler?(.progress(stage: stageName, percent: percent))
                }
                
                result = PipelineResult(
                    audio: result.audio,
                    separatedTracks: result.separatedTracks,
                    identifiedTracks: result.identifiedTracks,
                    ussSeparated: result.ussSeparated,
                    transcription: transcription,
                    diarizedTranscription: result.diarizedTranscription,
                    classifications: result.classifications,
                    analysis: result.analysis,
                    metrics: result.metrics
                )
                
                // Emit per-segment events for consumers
                for segment in transcription.segments {
                    await eventHandler?(.transcriptionSegment(segment))
                }
                await eventHandler?(.progress(stage: stageName, percent: 100))
            
            case .mergeTranscriptionWithDiarization:
                await eventHandler?(.progress(stage: stageName, percent: 0))
                
                // Merge transcription with diarization by timestamp alignment
                guard let transcription = result.transcription else {
                    throw AudioToolError.pipelineConfigurationInvalid(
                        "mergeTranscriptionWithDiarization requires transcription - add .transcribe() before this stage"
                    )
                }
                guard let analysis = result.analysis ?? context.analysis else {
                    throw AudioToolError.pipelineConfigurationInvalid(
                        "mergeTranscriptionWithDiarization requires diarization - add .diarize() before this stage"
                    )
                }
                
                let diarizedTranscription = mergeTranscriptionWithTimeline(
                    transcription: transcription,
                    timeline: analysis.speakers
                )
                
                // Emit per-segment events
                for segment in diarizedTranscription.segments {
                    await eventHandler?(.diarizedTranscriptionSegment(segment))
                }
                
                result = PipelineResult(
                    audio: result.audio,
                    separatedTracks: result.separatedTracks,
                    identifiedTracks: result.identifiedTracks,
                    ussSeparated: result.ussSeparated,
                    transcription: result.transcription,
                    diarizedTranscription: diarizedTranscription,
                    classifications: result.classifications,
                    analysis: result.analysis,
                    metrics: result.metrics
                )
                await eventHandler?(.progress(stage: stageName, percent: 100))
                
            case .classify:
                await eventHandler?(.progress(stage: stageName, percent: 0))
                let classifications = try await classify(context.currentAudio)
                result = PipelineResult(
                    audio: result.audio,
                    separatedTracks: result.separatedTracks,
                    identifiedTracks: result.identifiedTracks,
                    ussSeparated: result.ussSeparated,
                    transcription: result.transcription,
                    diarizedTranscription: result.diarizedTranscription,
                    classifications: classifications,
                    analysis: result.analysis,
                    metrics: result.metrics
                )
                await eventHandler?(.progress(stage: stageName, percent: 100))
                
            case .conditional(let condition, let thenStages, let elseStages):
                let stagesToRun = condition(context) ? thenStages : elseStages
                if !stagesToRun.isEmpty {
                    var subBuilder = PipelineBuilder(voice: self)
                    subBuilder.stages = stagesToRun
                    let branchInputRate = context.currentAudio.sampleRate
                    let subRun = try await runPipeline(
                        subBuilder,
                        audio: context.currentAudio,
                        inheriting: context,
                        eventHandler: eventHandler
                    )
                    let subResult = subRun.result
                    // A branch that raised the target rate - only `upscale` does -
                    // sets the rate for everything after it, unless the caller named
                    // a rate. `outputSampleRate` wins over an upscale wherever the
                    // upscale happens; the direct `.upscale` case makes the same
                    // check.
                    if outputSampleRate == nil, subRun.targetSampleRate != branchInputRate {
                        targetOutputRate = subRun.targetSampleRate
                    }

                    // Merge AnalysisResult components (preserve VAD segments and diarization speakers)
                    let mergedAnalysis: AnalysisResult?
                    if let subAnalysis = subResult.analysis {
                        if let existingAnalysis = result.analysis {
                            mergedAnalysis = AnalysisResult(
                                segments: existingAnalysis.segments.isEmpty ? subAnalysis.segments : existingAnalysis.segments,
                                speakers: existingAnalysis.speakers.segments.isEmpty ? subAnalysis.speakers : existingAnalysis.speakers
                            )
                        } else {
                            mergedAnalysis = subAnalysis
                        }
                    } else {
                        mergedAnalysis = result.analysis
                    }
                    
                    // Merge results, preserving existing values when sub-pipeline doesn't produce them
                    result = PipelineResult(
                        audio: subResult.audio ?? result.audio,
                        separatedTracks: subResult.separatedTracks ?? result.separatedTracks,
                        identifiedTracks: subResult.identifiedTracks ?? result.identifiedTracks,
                        ussSeparated: subResult.ussSeparated ?? result.ussSeparated,
                        transcription: subResult.transcription ?? result.transcription,
                        diarizedTranscription: subResult.diarizedTranscription ?? result.diarizedTranscription,
                        classifications: subResult.classifications ?? result.classifications,
                        analysis: mergedAnalysis,
                        metrics: result.metrics
                    )
                    
                    if let audio = result.audio {
                        context = PipelineContext(
                            analysis: mergedAnalysis ?? context.analysis,
                            currentAudio: audio,
                            originalAudio: context.originalAudio
                        )
                    }
                }
                
            case .parallel(let branches):
                // Execute all branches in parallel
                // Capture values before entering task group to satisfy Swift 6 strict concurrency
                let currentAudio = context.currentAudio
                let branchContext = context
                var branchResults = [PipelineResult?](
                    repeating: nil,
                    count: branches.count
                )
                var branchTargetRates = [Int?](repeating: nil, count: branches.count)
                try await withThrowingTaskGroup(
                    of: (Int, PipelineResult, Int).self
                ) { group in
                    for (index, branchStages) in branches.enumerated() {
                        group.addTask {
                            var subBuilder = PipelineBuilder(voice: self)
                            subBuilder.stages = branchStages
                            let branchRun = try await self.runPipeline(
                                subBuilder,
                                audio: currentAudio,
                                inheriting: branchContext,
                                eventHandler: eventHandler
                            )
                            return (index, branchRun.result, branchRun.targetSampleRate)
                        }
                    }

                    // Completion order is deliberately ignored. It is scheduler
                    // state, not pipeline semantics.
                    for try await (index, branchResult, branchRate) in group {
                        branchResults[index] = branchResult
                        branchTargetRates[index] = branchRate
                    }
                }

                // The rate comes from whichever branch's audio survives the merge,
                // not from whichever branch happened to raise one.
                //
                // `mergeParallelResults` is last-branch-wins per field, in
                // declaration order. Deciding the rate separately meant a discarded
                // branch could still set it: `parallel([[upscale], [enhance]])` on
                // 16 kHz input returns the *enhanced* 16 kHz audio, and the upscale
                // branch nobody kept pushed the output target to 48 kHz - so the
                // enhanced audio was resampled up to a rate it had no content for.
                //
                // An explicit `outputSampleRate` outranks all of this, as everywhere
                // else.
                if outputSampleRate == nil,
                   let winner = branchResults.lastIndex(where: { $0?.audio != nil }),
                   let winningRate = branchTargetRates[winner] {
                    targetOutputRate = winningRate
                }

                let orderedResults = branchResults.compactMap { $0 }
                result = Self.mergeParallelResults(orderedResults, onto: result)
                for (name, duration) in result.metrics.stageDurations {
                    metrics.stageDurations[name] = duration
                }
                metrics.peakMemoryUsage = max(
                    metrics.peakMemoryUsage,
                    result.metrics.peakMemoryUsage
                )
                context = PipelineContext(
                    analysis: result.analysis ?? context.analysis,
                    currentAudio: result.audio ?? context.currentAudio,
                    originalAudio: context.originalAudio
                )
                
            case .forEach(let transform):
                // Apply transform to each separated track
                if let tracks = result.separatedTracks {
                    var processedTracks: [AudioToolCore.AudioBuffer] = []
                    for track in tracks {
                        let subBuilder = transform(PipelineBuilder(voice: self))
                        // Each track is its own original: `useOriginal` inside a
                        // per-track pipeline means this track before this branch
                        // touched it, not the mixture every track was cut from. The
                        // enclosing analysis still carries through.
                        let trackContext = PipelineContext(
                            analysis: context.analysis,
                            currentAudio: track,
                            originalAudio: track
                        )
                        let trackResult = try await runPipeline(
                            subBuilder,
                            audio: track,
                            inheriting: trackContext,
                            eventHandler: eventHandler
                        ).result
                        if let processedAudio = trackResult.audio {
                            processedTracks.append(processedAudio)
                        }
                    }
                    result = PipelineResult(
                        audio: result.audio,
                        separatedTracks: processedTracks,
                        identifiedTracks: result.identifiedTracks,
                        ussSeparated: result.ussSeparated,
                        transcription: result.transcription,
                        diarizedTranscription: result.diarizedTranscription,
                        classifications: result.classifications,
                        analysis: result.analysis,
                        metrics: result.metrics
                    )
                }
            }
            
            let stageDuration = ContinuousClock.now - stageStart
            metrics.stageDurations[stage.name] = stageDuration
            await pipeline.onStageCompleteHandler?(stage.name, stageDuration)
            await eventHandler?(.stageComplete(stage: stage.name, duration: stageDuration))
        }
        
        // The single conversion at the edge. Everything above ran at whatever rate
        // each model wanted; this is where the caller's expectation is honoured.
        //
        // A nested run is not an edge. Converting there and again at the real edge
        // is the compounding this pipeline was written to avoid, and it also
        // reverted an `upscale` performed inside a branch: the parent's target rate
        // was still the input rate, so the extra bandwidth was resampled straight
        // back out. The rate travels up in `PipelineRun` instead.
        guard !isNested else {
            metrics.totalDuration = ContinuousClock.now - startTime
            return PipelineRun(
                result: PipelineResult(
                    audio: result.audio,
                    separatedTracks: result.separatedTracks,
                    identifiedTracks: result.identifiedTracks,
                    ussSeparated: result.ussSeparated,
                    transcription: result.transcription,
                    diarizedTranscription: result.diarizedTranscription,
                    classifications: result.classifications,
                    analysis: result.analysis,
                    metrics: metrics
                ),
                targetSampleRate: targetOutputRate
            )
        }

        let targetRate = targetOutputRate
        let outputAudio = try result.audio.map { audio in
            guard audio.sampleRate != targetRate else { return audio }
            return try audio.resampled(to: targetRate)
        }
        let outputSeparatedTracks = try result.separatedTracks?.map { audio in
            guard audio.sampleRate != targetRate else { return audio }
            return try audio.resampled(to: targetRate)
        }
        let outputIdentifiedTracks = try result.identifiedTracks?.map { track in
            let audio: AudioToolCore.AudioBuffer
            if track.audio.sampleRate == targetRate {
                audio = track.audio
            } else {
                audio = try track.audio.resampled(to: targetRate)
            }
            return SeparatedSpeakerTrack(
                id: track.id,
                audio: audio,
                speakerSlot: track.speakerSlot,
                speakerID: track.speakerID,
                confidence: track.confidence,
                sourceTimeRange: track.sourceTimeRange,
                trackIndex: track.trackIndex
            )
        }
        result = PipelineResult(
            audio: outputAudio,
            separatedTracks: outputSeparatedTracks,
            identifiedTracks: outputIdentifiedTracks,
            ussSeparated: result.ussSeparated,
            transcription: result.transcription,
            diarizedTranscription: result.diarizedTranscription,
            classifications: result.classifications,
            analysis: result.analysis,
            metrics: result.metrics
        )
        
        metrics.totalDuration = ContinuousClock.now - startTime

        return PipelineRun(
            result: PipelineResult(
                audio: result.audio,
                separatedTracks: result.separatedTracks,
                identifiedTracks: result.identifiedTracks,
                ussSeparated: result.ussSeparated,
                transcription: result.transcription,
                diarizedTranscription: result.diarizedTranscription,
                classifications: result.classifications,
                analysis: result.analysis,
                metrics: metrics
            ),
            targetSampleRate: targetRate
        )
    }

    /// Merge parallel branch values deterministically in their declaration order.
    /// Later branches take precedence for fields they produce; complementary VAD
    /// and diarization analysis values are combined rather than discarded.
    internal nonisolated static func mergeParallelResults(
        _ branches: [PipelineResult],
        onto base: PipelineResult
    ) -> PipelineResult {
        var merged = base
        var mergedMetrics = base.metrics

        for (index, branch) in branches.enumerated() {
            let analysis: AnalysisResult?
            if let branchAnalysis = branch.analysis {
                if let existing = merged.analysis {
                    analysis = AnalysisResult(
                        segments: branchAnalysis.segments.isEmpty
                            ? existing.segments
                            : branchAnalysis.segments,
                        speakers: branchAnalysis.speakers.segments.isEmpty
                            ? existing.speakers
                            : branchAnalysis.speakers
                    )
                } else {
                    analysis = branchAnalysis
                }
            } else {
                analysis = merged.analysis
            }

            for (name, duration) in branch.metrics.stageDurations {
                mergedMetrics.stageDurations["parallel[\(index)].\(name)"] = duration
            }
            mergedMetrics.totalDuration = max(
                mergedMetrics.totalDuration,
                branch.metrics.totalDuration
            )
            mergedMetrics.peakMemoryUsage = max(
                mergedMetrics.peakMemoryUsage,
                branch.metrics.peakMemoryUsage
            )

            merged = PipelineResult(
                audio: branch.audio ?? merged.audio,
                separatedTracks: branch.separatedTracks ?? merged.separatedTracks,
                identifiedTracks: branch.identifiedTracks ?? merged.identifiedTracks,
                ussSeparated: branch.ussSeparated ?? merged.ussSeparated,
                transcription: branch.transcription ?? merged.transcription,
                diarizedTranscription: branch.diarizedTranscription ?? merged.diarizedTranscription,
                classifications: branch.classifications ?? merged.classifications,
                analysis: analysis,
                metrics: mergedMetrics
            )
        }

        return merged
    }
    
    // MARK: - Model Management
    
    /// Preload models into memory
    ///
    /// Note: Model loading is handled by individual providers via their `load()` methods.
    /// This method exists for batch preloading hints but actual loading should be done
    /// through provider registration and explicit load calls.
    ///
    /// Example:
    /// ```swift
    /// let provider = MossFormer2SE48KProvider()
    /// try await provider.load()
    /// clearVoice.register(enhancer: provider, for: .mossformer2SE48K)
    /// ```
    public func preload(_ models: [any ModelIdentifier]) async throws {
        // Model preloading is handled by providers - this is a no-op hint
        // Providers should be loaded via their load() methods before registration
    }

    /// Bring a provider into memory now, under this engine's memory budget.
    ///
    /// Equivalent to calling `provider.load()` except that the load goes through the
    /// residency manager, so the provider's footprint counts against
    /// ``AudioToolConfiguration/modelMemoryLimit``, older models can be evicted to
    /// make room for it, and two concurrent preloads of the same provider share one
    /// load rather than allocating it twice.
    ///
    /// This is what the `configure(...)` conveniences in AudioToolMLX, AudioToolTTS
    /// and AudioToolCoreML call. They used to call `load()` directly and then
    /// register, which put multi-gigabyte allocations outside the budget entirely:
    /// three configured models could be resident, and none of them known to the
    /// manager that is supposed to be deciding whether they fit.
    ///
    /// - Parameter provider: A provider conforming to ``ManagedModel``.
    public func preload(_ provider: any ManagedModel) async throws {
        try await withResidency(provider) { }
    }
    
    // MARK: - Model Lifecycle Convenience
    
    /// Unload a specific model by ID
    ///
    /// Calls the model's `unload()` method and removes it from tracking.
    /// Use this to free GPU/memory when a model is no longer needed.
    ///
    /// - Parameter modelId: The model identifier (e.g., "mossformer2_se_48k")
    public func unloadModel(_ modelId: String) async {
        await modelManager.unload(modelId: modelId)
    }
    
    /// Unload all models
    ///
    /// Calls `unload()` on all tracked models and clears the registry.
    /// Useful for memory cleanup before app termination or switching contexts.
    public func unloadAllModels() async {
        await modelManager.unloadAll()
    }
    
    /// Get model lifecycle statistics
    ///
    /// Returns current memory usage, loaded model count, and eviction stats.
    public var modelStats: ModelResidency.Stats {
        get async { await modelManager.stats }
    }
    
    /// Current memory usage in bytes
    ///
    /// Uses mach task_info to get the resident memory size of the current process.
    public nonisolated var memoryUsage: Int {
        var info = mach_task_basic_info()
        var count = mach_msg_type_number_t(MemoryLayout<mach_task_basic_info>.size) / 4
        
        let result = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: 1) {
                task_info(mach_task_self_, task_flavor_t(MACH_TASK_BASIC_INFO), $0, &count)
            }
        }
        
        return result == KERN_SUCCESS ? Int(info.resident_size) : 0
    }
}

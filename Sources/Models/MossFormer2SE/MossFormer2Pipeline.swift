import Foundation
import MLX
import MLXNN
import AudioUtils

/// Main pipeline for MossFormer2 SE 48K speech enhancement
public class MossFormer2Pipeline {
    // Constants
    internal static let MAX_WAV_VALUE: Float = 32768.0
    
    // Configuration
    public let configuration: PipelineConfiguration // internal
    
    // Model
    public var modelWrapper: MossFormer2SE48K
    public var model: TestNet
    
    // Audio utilities
    internal let audioLoader: AudioLoader
    internal let audioSaver: AudioSaver
    
    // Cache for window functions
    private var windowCache: [String: MLXArray] = [:]
    
    /// Initialize the pipeline
    /// - Parameter configuration: Pipeline configuration
    public init(configuration: PipelineConfiguration = PipelineConfiguration()) {
        self.configuration = configuration
        
        print("Using fast LayerNorm optimization for all LayerNorm operations")
        
        // Initialize model
        self.modelWrapper = MossFormer2SE48K(args: configuration.args)
        self.model = modelWrapper.model
        
        // Initialize audio utilities
        // Create AudioLoader configuration from pipeline configuration
        let normMode: AudioLoader.Configuration.NormalizationMode
        switch configuration.normalizationMode {
        case .automatic:
            normMode = .automatic
        case .fixedScale(let scale):
            normMode = .manual(scale: scale)
        case .disabled:
            normMode = .none
        }
        let sampleRate = Double(configuration.sampleRate)
        let audioConfig = AudioLoader.Configuration(
            targetSampleRate: sampleRate,
            enableFloat16: configuration.enableFloat16,
            normalizationMode: normMode
        )
        self.audioLoader = AudioLoader(config: audioConfig)
        self.audioSaver = AudioSaver(config: .init(sampleRate: sampleRate))
    }
    
    /// Initialize the pipeline with custom normalization
    public init(disableNormalization: Bool = false) {
        // Create config with disabled normalization to match Python behavior
        let config = PipelineConfiguration(
            normalizationMode: disableNormalization ? .disabled : .automatic
        )
        self.configuration = config
        
        print("Using fast LayerNorm optimization for all LayerNorm operations")
        
        // Initialize model
        self.modelWrapper = MossFormer2SE48K(args: config.args)
        self.model = modelWrapper.model
        
        // Initialize audio utilities
        // Create AudioLoader configuration from pipeline configuration
        let normMode: AudioLoader.Configuration.NormalizationMode
        switch config.normalizationMode {
        case .automatic:
            normMode = .automatic
        case .fixedScale(let scale):
            normMode = .manual(scale: scale)
        case .disabled:
            normMode = .none
        }
        let sampleRate = Double(configuration.sampleRate)
        let audioConfig = AudioLoader.Configuration(
            targetSampleRate: sampleRate,
            enableFloat16: config.enableFloat16,
            normalizationMode: normMode
        )
        self.audioLoader = AudioLoader(config: audioConfig)
        self.audioSaver = AudioSaver(config: .init(sampleRate: sampleRate))
    }
    
    /// Load model weights.
    ///
    /// - Parameters:
    ///   - weightsPath: Path to the weights file.
    ///   - quantization: How the checkpoint was quantized, or `nil` to work it out
    ///     from the file itself. Pass this only to override the detection.
    ///
    /// A quantized checkpoint stores each `Linear` as a packed integer `weight`
    /// alongside `scales` and `biases`, so the modules have to be replaced with
    /// their quantized equivalents *before* the parameters arrive - the same
    /// `nn.quantize(model, group_size=64, bits=bits)` the Python generator runs
    /// before its own load, at `public/python/generate.py`. The quantizable set is
    /// identical on both sides: `FFConvM.linear` and `UniDeepFSMN.linear/project`
    /// are the only `Linear` layers in the model, there are no `Embedding`s, and
    /// `ScaledSinuEmbedding` is a plain `Module` that neither runtime touches.
    public func loadWeights(
        from weightsPath: String,
        quantization: QuantizationParameters? = nil
    ) throws {
        // See FRCRN.loadWeights: no absolute paths on stdout from a library.
        #if DEBUG
        print("Loading weights from \(weightsPath)...")
        #endif
        let loadStart = Date()

        if let quantization = quantization ?? QuantizationParameters.resolve(forWeightsAt: weightsPath) {
            print("  Quantized checkpoint: \(quantization.bits)-bit, group size \(quantization.groupSize)")
            quantize(model: model, groupSize: quantization.groupSize, bits: quantization.bits)
        }

        // Load weights from MLX format (NPZ file)
        let weights = try MLX.loadArrays(url: URL(fileURLWithPath: weightsPath))
        
        // The weights have structure: model.mossformer.xxx
        // We need to apply them to model which contains mossformer
        // So we should keep the structure but remove just "model."
        var processedWeights: [String: MLXArray] = [:]
        for (key, value) in weights {
            if key.hasPrefix("model.") {
                // Remove "model." prefix since we're updating the model directly
                let newKey = String(key.dropFirst(6))
                processedWeights[newKey] = value
            } else {
                processedWeights[key] = value
            }
        }
        
        // Get model's current parameters to filter weights
        let modelParams = model.parameters()
        let flatModelParams = modelParams.flattened()
        
        // Filter processedWeights to only include keys that exist in the model
        var filteredWeights: [String: MLXArray] = [:]
        let modelParamKeys = Set(flatModelParams.map { $0.0 })
        for (key, value) in processedWeights {
            if modelParamKeys.contains(key) {
                // Handle shape mismatches for PReLU weights
                if key.contains("prelu.weight") && value.ndim == 0 {
                    // Convert scalar to shape [1] for PReLU
                    filteredWeights[key] = value.reshaped([1])
                } else {
                    filteredWeights[key] = value
                }
            }
        }
        
        // Apply only the weights that exist in the model
        let nestedParams = NestedDictionary<String, MLXArray>.unflattened(filteredWeights)

        // `.shapeMismatch`, not `.none`. The filter above drops any key the model
        // does not have, which is what let a quantized checkpoint load into an
        // unquantized model and produce audio rather than an error: `scales` and
        // `biases` were discarded as unknown, and the packed integer `weight` -
        // [out, in/8] where the model wants [out, in] - was assigned without a
        // check. Nothing downstream noticed. Shape verification is the narrowest
        // guard that catches it; `.allModelKeysSet` would too, but it also fails
        // on any parameter the checkpoint legitimately omits.
        try model.update(parameters: nestedParams, verify: .shapeMismatch)
                
        let loadEnd = Date()
        print("\nWeights loaded successfully!")
        
        // Calculate total parameters
        let totalParams = weights.values.reduce(0) { sum, array in
            sum + array.size
        }
        print("  Total parameters: \(totalParams)")
        print("  Weight loading time: \(String(format: "%.3f", loadEnd.timeIntervalSince(loadStart)))s")
    }
    
    /// Enhance audio file
    /// - Parameters:
    ///   - audioPath: Path to input audio file
    ///   - outputPath: Path for output audio file (optional)
    /// - Returns: Enhanced audio as MLXArray
    public func enhanceAudio(from audioPath: String, outputPath: String? = nil) throws -> MLXArray {
        let totalStart = Date()
        
        // Load audio
        let audio = try audioLoader.load(from: audioPath)
        
        // Decode audio through model
        let decodeStart = Date()
        let enhancedAudio = try decode(audio).enhanced
        eval(enhancedAudio) // MARK: eval for fair timing
        let decodeEnd = Date()
        
        print("Total decode time: \(String(format: "%.3f", decodeEnd.timeIntervalSince(decodeStart)))s")
        
        // Save if output path provided
        if let outputPath = outputPath {
            try audioSaver.save(enhancedAudio, to: outputPath)
            #if DEBUG
            print("Enhanced audio saved to: \(outputPath)")
            #endif
        }
        
        let totalEnd = Date()
        print("Total processing time: \(String(format: "%.3f", totalEnd.timeIntervalSince(totalStart)))s")
        
        return enhancedAudio
    }
    
    /// Replay Kaldi noise in parity tests, indexed from zero for each recording.
    package typealias DitherSource = @Sendable (_ frames: Int, _ pass: Int) throws -> MLXArray
    package var ditherSource: DitherSource?

    struct Window {
        let source: Range<Int>
        let padding: Int
        let kept: Range<Int>
    }

    /// An empty source denotes silence left by the reference decoder.
    static func windows(
        count: Int, configuration: PipelineConfiguration, directLimit: Int? = nil
    ) -> [Window] {
        guard count > 0 else { return [] }
        let rate = Double(configuration.sampleRate)
        let threshold = Int(configuration.oneTimeDecodeLength * rate)
        if count <= (directLimit ?? threshold) {
            let range = count < configuration.winLen ? 0..<0 : 0..<count
            return [Window(source: range, padding: 0, kept: 0..<count)]
        }

        let width = Int(configuration.decodeWindow * rate)
        let step = width * 3 / 4
        let margin = (width - step) / 2
        // Upstream pads by a full window plus the remainder for nonzero
        // remainders. Materialize only windows that reach the output.
        // A lower direct limit may force chunking where upstream runs once.
        let silentTail = count > threshold && configuration.tailPolicy == .upstream
            && (count - width).isMultiple(of: step)
        let limit = silentTail ? count - margin : count
        var result: [Window] = []
        var written = 0
        var start = 0
        while written < limit {
            let end = min(start + width, count)
            let next = min(start + width - margin, limit)
            result.append(Window(source: start..<end, padding: start + width - end,
                                 kept: (written - start)..<(next - start)))
            written = next
            start += step
        }
        if silentTail {
            result.append(Window(source: count..<count, padding: 0, kept: 0..<margin))
        }
        return result
    }

    /// Share segmentation, inference and cropping with buffered and streaming
    /// providers. Only the current input window needs to be on the GPU.
    package func decodeWindows(
        count: Int, directLimit: Int? = nil, gamma: Float? = nil,
        read: (Range<Int>) -> MLXArray, emit: (MLXArray, MLXArray?) throws -> Void
    ) throws {
        let plan = Self.windows(count: count, configuration: configuration, directLimit: directLimit)
        for (index, window) in plan.enumerated() {
            try Task.checkCancellation()
            if window.source.isEmpty {
                let silence = MLXArray.zeros([window.kept.count])
                try emit(silence, gamma == nil ? nil : silence)
                continue
            }
            var audio = read(window.source).asType(.float32)
            if window.padding > 0 {
                audio = MLX.concatenated([audio, MLXArray.zeros([window.padding])], axis: 0)
            }
            let scaled = audio * Self.MAX_WAV_VALUE
            let args = configuration.args
            let banks: MLXArray
            if let ditherSource {
                let frames = 1 + (audio.size - args.winLen) / args.winInc
                banks = try Fbank.computeFbank(scaled, args: args.fbankArgs,
                                               ditherSamples: ditherSource(frames, index))
            } else {
                banks = Fbank.computeFbank(scaled, args: args.fbankArgs)
            }
            let mask = model(try Self.features(from: banks)).last!
            let result = synthesize(scaledAudio: scaled, mask: mask, args: args, gamma: gamma)
            let enhanced = result.enhanced[window.kept]
            let background = result.background.map { $0[window.kept] }
            eval(enhanced)
            if let background { eval(background) }
            try emit(enhanced, background)
        }
    }

    func decode(_ input: MLXArray, gamma: Float? = nil) throws -> (enhanced: MLXArray, background: MLXArray?) {
        let audio = input.ndim == 2 ? input[0] : input
        var enhanced: [MLXArray] = []
        var background: [MLXArray] = []
        try decodeWindows(count: audio.size, gamma: gamma, read: { audio[$0] }) { speech, residual in
            enhanced.append(speech)
            if let residual { background.append(residual) }
        }
        func joined(_ pieces: [MLXArray]) -> MLXArray {
            guard let first = pieces.first else { return MLXArray.zeros([0]) }
            return pieces.count == 1 ? first : MLX.concatenated(pieces, axis: 0)
        }
        return (joined(enhanced), gamma == nil ? nil : joined(background))
    }

    /// Stack the Kaldi banks, first differences and second differences in training order.
    static func features(from banks: MLXArray) throws -> MLXArray {
        let delta = try Fbank.computeDeltas(banks.transposed(1, 0))
        let acceleration = try Fbank.computeDeltas(delta)
        return MLX.concatenated([
            banks, delta.transposed(1, 0), acceleration.transposed(1, 0)
        ], axis: 1).expandedDimensions(axis: 0)
    }

    /// Only complete, non-centred frames. ISTFT zero-fills any uncovered
    /// fraction of a hop when asked for the original length.
    func synthesize(
        scaledAudio: MLXArray, mask: MLXArray, args: PipelineConfiguration.Args, gamma: Float? = nil
    ) -> (enhanced: MLXArray, background: MLXArray?) {
        let window = createWindow(type: args.winType, length: args.winLen)
        let (real, imag) = stft(scaledAudio, nFFT: args.fftLen, hopLength: args.winInc,
                                winLength: args.winLen, window: window, center: false)
        func reconstruct(_ weights: MLXArray) -> MLXArray {
            AudioUtils.istft(real: real * weights, imag: imag * weights,
                             nFFT: args.fftLen, hopLength: args.winInc, winLength: args.winLen,
                             window: window, center: false, length: scaledAudio.size)[0] / Self.MAX_WAV_VALUE
        }
        let weights = mask.transposed(0, 2, 1)
        let background = gamma.map { exponent in
            reconstruct(MLX.pow(1 - MLX.clip(weights, min: 0, max: 1), MLXArray(exponent)))
        }
        return (reconstruct(weights), background)
    }

    internal func createWindow(type: String, length: Int) -> MLXArray {
        let cacheKey = "\(type.lowercased())_\(length)"
        
        // Check cache first
        if let cachedWindow = windowCache[cacheKey] {
            return cachedWindow
        }

        // Create window
        let window: MLXArray
        switch type.lowercased() {
        case "hamming":
            let n = MLXArray(0..<length).asType(.float32)
            let denominator = MLXArray(Float(length - 1))
            let cosArg = 2.0 * MLXArray(Float.pi) * n / denominator
            window = MLXArray(0.54) - MLXArray(0.46) * MLX.cos(cosArg)
        case "hann", "hanning":
            window = createHannWindow(length, periodic: true)
        default:
            fatalError("Unsupported window type: \(type)")
        }

        // Cache and return
        windowCache[cacheKey] = window
        return window
    }
    
    // MARK: - Background Extraction
    
    /// Result of background extraction containing both enhanced and background audio
    public struct BackgroundExtractionResult {
        public let enhanced: MLXArray
        public let background: MLXArray
    }
    
    /// Apply an inverse mask to the same spectrum and windows as the speech output.
    public func enhanceAudioWithBackground(
        _ audioArray: MLXArray, gamma: Float = 1.10
    ) throws -> BackgroundExtractionResult {
        let result = try decode(audioArray, gamma: gamma)
        return BackgroundExtractionResult(enhanced: result.enhanced, background: result.background!)
    }
}

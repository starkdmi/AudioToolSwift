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
        let enhancedAudio = try decodeOneAudio(model: model, inputs: audio, args: configuration.args)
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
    
    /// Pure MLX implementation of the audio decoding function
    private func decodeOneAudio(
        model: TestNet,
        inputs: MLXArray,
        args: PipelineConfiguration.Args
    ) throws -> MLXArray {
        // Extract the first element from the input tensor
        var inputArray = inputs
        if inputs.ndim == 2 {
            inputArray = inputs[0, 0...]
        }
        
        let inputLen = inputArray.shape[0]
        let originalLen = inputLen  // Store original length for trimming output
        
        // Clean any potential NaN values
        inputArray = MLX.where(MLX.isNaN(inputArray), MLXArray(0.0), inputArray)
        
        // NOTE: Audio scaling is done in processShortAudio/processLongAudio
        // to match Python implementation which scales just before fbank computation
        
        // Check if input length exceeds the defined threshold for online decoding
        if Double(inputLen) > Double(args.samplingRate) * args.oneTimeDecodeLength {  // 20 seconds
            // Process long audio in segments
            return try processLongAudio(
                model: model,
                audio: inputArray,
                originalLen: originalLen,
                args: args
            )
        } else {
            // Process the entire audio at once
            return try processShortAudio(
                model: model,
                audio: inputArray,
                args: args
            )
        }
    }
    
    // MARK: - The ends of a pass

    /// How many zeros an input is given in front and behind for the STFT to put its
    /// first and its last samples under as many frames as its middle.
    ///
    /// The STFT here is not centred, as in the reference: frame `k` covers `winLen`
    /// samples from `k * winInc`, and only whole frames are taken. So the first and
    /// the last `winLen - winInc` samples lie under fewer frames than the five that
    /// cover the middle, and the samples after the last whole frame under none. The
    /// inverse divides by the sum of the squared windows over a sample, which at
    /// either end is one window's edge, 0.08 for a Hamming window. A masked frame is
    /// not small at its edges the way a windowed one is, so the division raises what
    /// it holds there, and from the last whole frame to the end of the input there
    /// is nothing to divide: the output is zeros.
    ///
    /// With `lead` zeros in front, a frame starts at every hop from the first one
    /// that reaches the first sample, and with `trail` zeros behind, at every hop up
    /// to the last sample. `lead` is a whole number of hops, so the frames the model
    /// predicted a mask for stay where they were. `extended(_:leading:toFrames:)`
    /// gives the others a mask, and keeps the step from the zeros out of the output.
    ///
    /// An input shorter than a window has no frame, and is not extended.
    internal static func overlapExtension(
        of length: Int, winLen: Int, winInc: Int
    ) -> (lead: Int, trail: Int) {
        guard length >= winLen, winInc > 0 else { return (0, 0) }
        let lead = (winLen - 1) / winInc * winInc
        let complete = (length - 1) / winInc * winInc + winLen
        return (lead, max(0, complete - length))
    }

    /// Invert the non-centred spectrum [batch, bins, frames] over all complete
    /// frames. The caller trims the overlap extension back to the input.
    ///
    /// SwiftAudio 1.6.0 keeps a full normalization buffer for every frame count
    /// for the life of the process. Until we can use its uncached iSTFT, sum the
    /// squared window at the same indices as the audio and retain neither.
    internal static func inverseSTFT(
        real: MLXArray, imag: MLXArray, window: MLXArray, hop: Int
    ) -> MLXArray {
        let batch = real.dim(0)
        let frames = real.dim(-1)
        let width = window.size
        let length = (frames - 1) * hop + width
        let spectrum = real + MLXArray(real: 0, imaginary: 1) * imag
        let samples = MLX.irfft(spectrum.transposed(0, 2, 1), n: width, axis: -1) * window

        let starts = MLXArray(0..<frames).expandedDimensions(axis: 1) * hop
        let indices = (starts + MLXArray(0..<width)).flattened()
        let zeros = MLXArray.zeros([length], dtype: .float32)
        let norm = zeros.at[indices].add(tiled(window * window, repetitions: [frames]))
        let output = MLXArray.zeros([batch, length], dtype: .float32)
        for b in 0..<batch {
            output[b] = zeros.at[indices].add(samples[b].flattened())
        }
        return output / MLX.maximum(norm, MLXArray(Float(1e-8)))
    }

    /// `scaledAudio` between the zeros of `overlapExtension`, along its last axis,
    /// and how many of them are in front.
    internal static func extendedForCompleteOverlap(
        _ scaledAudio: MLXArray, args: PipelineConfiguration.Args
    ) -> (audio: MLXArray, lead: Int) {
        let (lead, trail) = overlapExtension(
            of: scaledAudio.dim(-1), winLen: args.winLen, winInc: args.winInc)
        guard lead > 0 || trail > 0 else { return (scaledAudio, 0) }
        var widths = [IntOrPair](repeating: IntOrPair(0), count: scaledAudio.ndim)
        widths[scaledAudio.ndim - 1] = IntOrPair([lead, trail])
        return (MLX.padded(scaledAudio, widths: widths), lead)
    }

    /// The lowest bins, in which the frames that complete the overlap pass nothing.
    ///
    /// Those frames hold the step from the zeros around the input to the input
    /// itself, and a step is a constant over part of a frame. Under a Hamming window
    /// a constant falls in bins 0 and 1.
    internal static let closedBinsInAddedFrames = 2

    /// `mask`, whose last two axes are frequency and time, with its first frame
    /// `leading` times in front of it and its last frame after it up to `frames` in
    /// all, and with nothing let through in the lowest bins of the frames added.
    ///
    /// The model predicts a mask for each whole frame of its input. The frames that
    /// complete the overlap reach from the zeros in front into the input's first
    /// window, and from its last window into the zeros behind. They take the mask of
    /// the nearest frame the model saw, in every bin but the lowest.
    ///
    /// The lowest bins are closed because of what those frames hold that no frame
    /// of the model's does: the input beginning and ending. An input with a low
    /// tone in it, such as mains hum, rarely begins or ends where the tone crosses
    /// zero, so against the zeros it begins and ends at a step. The model has no
    /// say there: its mask is for frames in which the tone carries on. Where speech
    /// is present it closes the lowest bins itself. Where there is none it leaves
    /// them open, 0.92 at 0 Hz and 0.66 at 25 Hz on a soundtrack with a 50 Hz hum
    /// that it took out at 50 and 75 Hz, and the step came through those two bins
    /// as a thump over the first and the last 8 ms of the output.
    internal static func extended(_ mask: MLXArray, leading: Int, toFrames frames: Int) -> MLXArray {
        let predicted = mask.dim(-1)
        guard predicted > 0 else { return mask }
        let trailing = frames - leading - predicted
        guard leading > 0 || trailing > 0 else {
            // Never more frames than the spectrum it is applied to.
            return predicted > frames ? mask[.ellipsis, 0..<frames] : mask
        }

        // One for every bin but the lowest, down the frequency axis.
        let bins = mask.dim(-2)
        let open: [Float] = (0..<bins).map { $0 < closedBinsInAddedFrames ? 0 : 1 }
        let gate = MLXArray(open).reshaped(bins, 1).asType(mask.dtype)

        var parts: [MLXArray] = []
        if leading > 0 {
            parts.append(MLX.repeated(mask[.ellipsis, 0..<1] * gate, count: leading, axis: -1))
        }
        parts.append(mask)
        if trailing > 0 {
            parts.append(
                MLX.repeated(mask[.ellipsis, (predicted - 1)...] * gate, count: trailing, axis: -1))
        }
        let extended = MLX.concatenated(parts, axis: -1)
        return extended.dim(-1) > frames ? extended[.ellipsis, 0..<frames] : extended
    }

    /// Process short audio (< 20 seconds) in one pass
    internal func processShortAudio(
        model: TestNet,
        audio: MLXArray,
        args: PipelineConfiguration.Args
    ) throws -> MLXArray {
        // Add batch dimension for compute_fbank
        // let audioBatch = audio.reshaped([1, -1])
        
        // STFT should be applied to scaled audio to match Python
        let scaledAudio = audio * Self.MAX_WAV_VALUE
        
        // Scale audio by MAX_WAV_VALUE before computing fbank
        // let scaledAudioBatch = audioBatch * Self.MAX_WAV_VALUE
        let scaledAudioBatch = scaledAudio.reshaped([1, -1])
        
        var fbanks = Fbank.computeFbank(scaledAudioBatch, args: args.fbankArgs)
        
        // Compute deltas for filter banks
        let fbankTr = fbanks.transposed(1, 0)
        let fbankDelta = try Fbank.computeDeltas(fbankTr)
        let fbankDeltaDelta = try Fbank.computeDeltas(fbankDelta)
        
        // Transpose back and concatenate
        fbanks = MLX.concatenated([
            fbanks,
            fbankDelta.transposed(1, 0),
            fbankDeltaDelta.transposed(1, 0)
        ], axis: 1)
        
        // Add batch dimension and pass through model
        fbanks = fbanks.expandedDimensions(axis: 0)
        let outList = model(fbanks)
        var predMask = outList.last!  // Get the predicted mask
        
        // Remove batch dimension for STFT masking
        predMask = predMask[0]
        
        let window = createWindow(type: args.winType, length: args.winLen)
        // Not centred, as in the reference, and extended so that the overlap is
        // complete at both ends: see `overlapExtension`.
        let (extendedAudio, lead) = Self.extendedForCompleteOverlap(scaledAudio, args: args)
        let spectrum = stft(extendedAudio,
                           nFFT: args.fftLen, 
                           hopLength: args.winInc, 
                           winLength: args.winLen, 
                           window: window,
                           center: false)
        
        // spectrum is a tuple (real, imag) from STFT
        var (realPart, imagPart) = spectrum
        
        // Remove batch dimension if present to match Python
        if realPart.ndim == 3 && realPart.shape[0] == 1 {
            realPart = realPart[0]
            imagPart = imagPart[0]
        }
        
        // Transpose mask and apply to spectrum
        predMask = predMask.transposed(1, 0).expandedDimensions(axis: -1)
        
        // Trim mask to match STFT output time dimension if needed
        /*if predMask.shape[1] != realPart.shape[1] {
            if predMask.shape[1] > realPart.shape[1] {
                // Mask has more frames, trim it
                predMask = predMask[0..., 0..<realPart.shape[1], 0...]
            } else {
                // Spectrum has more frames, trim it
                realPart = realPart[0..., 0..<predMask.shape[1]]
                imagPart = imagPart[0..., 0..<predMask.shape[1]]
            }
        }*/
        
        // Remove the extra dimension from predMask if it exists
        if predMask.ndim == 3 && predMask.shape[2] == 1 {
            predMask = predMask.squeezed(axis: 2)
        }
        
        predMask = Self.extended(predMask, leading: lead / args.winInc, toFrames: realPart.dim(-1))
        let maskedReal = realPart * predMask
        let maskedImag = imagPart * predMask
        let outputs = Self.inverseSTFT(
            real: maskedReal.expandedDimensions(axis: 0), imag: maskedImag.expandedDimensions(axis: 0),
            window: window, hop: args.winInc
        ).squeezed(axis: 0)

        // Scale back down, and back to the input: what lies between the zeros
        return outputs[lead..<(lead + audio.shape[0])] / Self.MAX_WAV_VALUE
    }
    
    /// Process long audio (> 20 seconds) in segments
    internal func processLongAudio(
        model: TestNet,
        audio: MLXArray,
        originalLen: Int,
        args: PipelineConfiguration.Args
    ) throws -> MLXArray {
        let window = Int(Double(args.samplingRate) * args.decodeWindow)  // 4s window
        let stride = Int(Double(window) * 0.75)  // 3s stride (75% overlap)
        
        // Pad input if necessary
        var paddedAudio = audio
        let audioLen = audio.shape[0]
        
        if audioLen < window {
            let padding = window - audioLen
            paddedAudio = MLX.concatenated([audio, MLXArray.zeros([padding])], axis: 0)
        } else if audioLen < window + stride {
            let padding = window + stride - audioLen
            paddedAudio = MLX.concatenated([audio, MLXArray.zeros([padding])], axis: 0)
        } else {
            let remainder = (audioLen - window) % stride
            if remainder != 0 {
                let padding = stride - remainder
                paddedAudio = MLX.concatenated([audio, MLXArray.zeros([padding])], axis: 0)
            }
        }
        
        let t = paddedAudio.shape[0]
        var outputSegments: [MLXArray] = []
        var outputRanges: [(Int, Int)] = []
        let giveUpLength = (window - stride) / 2
        
        // Process audio in sliding window segments
        var idx = 0
        while idx + window <= t {
            // Select segment
            let audioSegment = paddedAudio[idx..<(idx + window)]
            
            // Process segment (similar to processShortAudio)
            let segmentOutput = try processShortAudio(
                model: model,
                audio: audioSegment,
                args: args
            )
            
            // Store the output segment and range to use
            if idx == 0 {
                outputSegments.append(segmentOutput[0..<(segmentOutput.shape[0] - giveUpLength)])
                outputRanges.append((idx, idx + window - giveUpLength))
            } else {
                let lastWindow = segmentOutput[(segmentOutput.shape[0] - window)...]
                outputSegments.append(lastWindow[giveUpLength..<(lastWindow.shape[0] - giveUpLength)])
                outputRanges.append((idx + giveUpLength, idx + window - giveUpLength))
            }
            
            idx += stride
        }
        
        // Reconstruct the full output from segments more efficiently
        // Pre-allocate the output array
        let outputsArray = MLXArray.zeros([t])
        
        // Use a single update operation if possible
        for (segment, (start, end)) in zip(outputSegments, outputRanges) {
            outputsArray[start..<end] = segment
        }
        
        // Trim output to original length
        return outputsArray[0..<originalLen]
    }
    
    /// Create window function with caching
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
    
    /// Process short audio with background extraction
    /// - Returns: (enhanced, background) MLXArrays
    internal func processShortAudioWithBackground(
        model: TestNet,
        audio: MLXArray,
        args: PipelineConfiguration.Args,
        gamma: Float = 1.10
    ) throws -> BackgroundExtractionResult {
        let scaledAudio = audio * Self.MAX_WAV_VALUE
        let scaledAudioBatch = scaledAudio.reshaped([1, -1])
        
        var fbanks = Fbank.computeFbank(scaledAudioBatch, args: args.fbankArgs)
        let fbankTr = fbanks.transposed(1, 0)
        let fbankDelta = try Fbank.computeDeltas(fbankTr)
        let fbankDeltaDelta = try Fbank.computeDeltas(fbankDelta)
        fbanks = MLX.concatenated([
            fbanks,
            fbankDelta.transposed(1, 0),
            fbankDeltaDelta.transposed(1, 0)
        ], axis: 1).expandedDimensions(axis: 0)
        
        let outList = model(fbanks)
        var predMask = outList.last![0].transposed(1, 0)
        if predMask.ndim == 3 && predMask.shape[2] == 1 {
            predMask = predMask.squeezed(axis: 2)
        }
        
        let window = createWindow(type: args.winType, length: args.winLen)
        // Extended so that the overlap is complete at both ends, as in
        // `processShortAudio`.
        let (extendedAudio, lead) = Self.extendedForCompleteOverlap(scaledAudio, args: args)
        let kept = lead..<(lead + audio.shape[0])
        let (realPart, imagPart) = stft(extendedAudio,
                                         nFFT: args.fftLen,
                                         hopLength: args.winInc,
                                         winLength: args.winLen,
                                         window: window,
                                         center: false)
        
        var real = realPart, imag = imagPart
        if real.ndim == 3 && real.shape[0] == 1 {
            real = real[0]
            imag = imag[0]
        }
        predMask = Self.extended(predMask, leading: lead / args.winInc, toFrames: real.dim(-1))
        
        // Enhanced = clipped mask * spectrum
        let clippedMask = MLX.clip(predMask, min: 0.0, max: 1.0)
        let maskedReal = real * clippedMask
        let maskedImag = imag * clippedMask
        
        // Background = pow(1 - mask, gamma) * spectrum
        let backgroundMask = MLX.pow(1.0 - clippedMask, MLXArray(gamma))
        let bgReal = real * backgroundMask
        let bgImag = imag * backgroundMask
        
        func reconstruct(_ real: MLXArray, _ imag: MLXArray) -> MLXArray {
            Self.inverseSTFT(
                real: real.expandedDimensions(axis: 0), imag: imag.expandedDimensions(axis: 0),
                window: window, hop: args.winInc
            ).squeezed(axis: 0)[kept] / Self.MAX_WAV_VALUE
        }
        let enhanced = reconstruct(maskedReal, maskedImag)
        let background = reconstruct(bgReal, bgImag)

        return BackgroundExtractionResult(enhanced: enhanced, background: background)
    }
    
    /// Enhance audio array with background extraction
    /// - Parameters:
    ///   - audioArray: Input audio as MLXArray
    ///   - gamma: Power exponent for background mask (default 1.10)
    ///            1.10 = Closest to GAN backgrounds
    ///            1.20 = Slightly more aggressive
    ///            1.40 = More aggressive, less background bleed
    /// - Returns: BackgroundExtractionResult with enhanced and background audio
    public func enhanceAudioWithBackground(_ audioArray: MLXArray, gamma: Float = 1.10) throws -> BackgroundExtractionResult {
        return try processShortAudioWithBackground(
            model: model,
            audio: audioArray,
            args: configuration.args,
            gamma: gamma
        )
    }
}

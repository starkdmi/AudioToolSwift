import Foundation
import AudioUtils
import MLX

// MARK: - Resampling

/// Resample with `scipy.signal.resample_poly`'s own filter.
///
/// For a call site whose reference is scipy. None of the reference's conditioning
/// path is: PyTorch Chatterbox resamples with librosa in `prepare_conditionals`, for
/// which see ``conditioningSignals(_:sampleRate:)``, and with torchaudio in
/// `S3Gen.embed_ref`, for which see ``resampleAudioTorchaudio(_:origSR:targetSR:)``.
/// What is left on this filter is the voice encoder's own conversion to 16 kHz,
/// which the provider never reaches because it hands the encoder 16 kHz audio.
///
/// It is not a good filter: the cutoff sits at Nyquist, where a lowpass is only
/// -6 dB, and 61 taps give it no room to reach stopband. Measured alias rejection is
/// -20.9 dB against -55.8 dB for ``resampleAudioKaiserBest(_:origSR:targetSR:)``.
public func resampleAudioPolyphase(_ audio: MLXArray, origSR: Int, targetSR: Int) -> MLXArray {
    resampleAudio(audio, origSR: origSR, targetSR: targetSR, design: .scipyDefault)
}

/// Resample as `torchaudio.transforms.Resample(origSR, targetSR)` does with its
/// defaults: a Hann-windowed sinc of width 6 with a rolloff of 0.99.
///
/// The resampler of `S3Gen.embed_ref` in PyTorch Chatterbox, whose `get_resampler`
/// returns exactly that transform. It is a short filter that starts to roll off
/// early, and a model conditioned on its output expects that band, so this is here
/// to match it and not because it is the better filter. See
/// `AudioUtils.resampleTorchaudio` for what is reproduced and how closely.
public func resampleAudioTorchaudio(_ audio: MLXArray, origSR: Int, targetSR: Int) -> MLXArray {
    if origSR == targetSR {
        return audio
    }
    let samples = audio.asArray(Float.self)
    if samples.isEmpty {
        return audio
    }
    return MLXArray(resampleTorchaudio(samples, fromRate: origSR, toRate: targetSR))
}

/// Resample with a band-limited sinc designed for -120 dB stopband.
///
/// A sound general-purpose filter; see `ResamplerDesign.kaiserBest`. Nothing on the
/// conditioning path uses it: that path follows the reference's own resamplers,
/// ``conditioningSignals(_:sampleRate:)`` and
/// ``resampleAudioTorchaudio(_:origSR:targetSR:)``.
public func resampleAudioKaiserBest(_ audio: MLXArray, origSR: Int, targetSR: Int) -> MLXArray {
    resampleAudio(audio, origSR: origSR, targetSR: targetSR, design: .kaiserBest)
}

/// Resample as `librosa.resample` does at its default, `res_type: "soxr_hq"`.
///
/// Through SwiftAudio's filter to soxr's published HQ specification, which is a
/// design to the same numbers and not soxr's code: see
/// `ResamplerDesign.soxrHQSpecification` for how far the two are apart.
public func resampleAudioSoxrHQ(_ audio: MLXArray, origSR: Int, targetSR: Int) -> MLXArray {
    resampleAudio(audio, origSR: origSR, targetSR: targetSR, design: .soxrHQSpecification)
}

/// A reference clip as PyTorch Chatterbox's `prepare_conditionals` prepares it: at
/// S3Gen's 24 kHz, and at the 16 kHz the voice encoder and T3's prompt tokens take.
///
/// The reference loads the clip with `librosa.load(path, sr: 24000)` and makes the
/// 16 kHz signal from that with `librosa.resample`, so it is two conversions from
/// the file's rate and not one, and both are librosa's default resampler. The order
/// is kept here because it is audible to the models: a 16 kHz file goes up to
/// 24 kHz and back, and what the first filter leaves just under 8 kHz is in the band
/// the speaker encoders and the tokenizer read.
///
/// `S3Gen.embed_ref` then derives its own 16 kHz signal from `wav24` with a different
/// resampler: see ``S3Token2Mel/referenceSignals(_:ref_sr:)``.
public func conditioningSignals(
    _ audio: MLXArray, sampleRate: Int
) -> (wav24: MLXArray, wav16: MLXArray) {
    let wav24 = resampleAudioSoxrHQ(audio, origSR: sampleRate, targetSR: S3GEN_SR)
    let wav16 = resampleAudioSoxrHQ(wav24, origSR: S3GEN_SR, targetSR: S3_SR)
    return (wav24, wav16)
}

/// Chatterbox's entry point into AudioUtils' polyphase resampler.
///
/// The engine, the filter designs and the `resample_poly(padtype: "edge")` semantics
/// all live in `AudioUtils.PolyphaseResampling`; there is nothing model-specific
/// about any of it, and `AudioUtilsTests.PolyphaseResamplingTests` is what pins the
/// arithmetic. What is specific to this model is only *which* design each call site
/// gets, which is the pair of functions above.
public func resampleAudio(
    _ audio: MLXArray, origSR: Int, targetSR: Int, design: ResamplerDesign
) -> MLXArray {
    if origSR == targetSR {
        return audio
    }
    let samples = audio.asArray(Float.self)
    if samples.isEmpty {
        return audio
    }
    return MLXArray(
        AudioUtils.resamplePolyphase(samples, fromRate: origSR, toRate: targetSR, design: design)
    )
}

// MARK: - Silence trimming

/// `librosa.effects.trim(audio, top_db: topDb)`: the audio from the first to the last
/// frame whose level is within `topDb` of the loudest frame's.
///
/// Frame `t` is the 2048 samples centred on sample `t * 512`. librosa keeps from
/// `first * 512` up to `(last + 1) * 512`, one hop past the last such frame, and so
/// does this.
public func trimSilenceLibrosa(_ audio: MLXArray, topDb: Float) -> MLXArray {
    let frameLength = 2048
    let hopLength = 512
    let padAmount = frameLength / 2
    if audio.dim(0) <= 1 || audio.dim(0) <= padAmount {
        return audio
    }

    let padded = reflectPad1D(audio, padding: padAmount)
    let numFrames = (padded.dim(0) - frameLength) / hopLength + 1
    if numFrames <= 0 {
        return audio
    }

    let frames = MLX.asStrided(
        padded,
        [numFrames, frameLength],
        strides: [hopLength, 1],
        offset: 0
    )
    let power = MLX.mean(frames * frames, axis: 1)
    let rms = MLX.sqrt(power)
    let rmsDb = 20.0 * MLX.log10(MLX.maximum(rms, 1e-10))
    let maxDb = rmsDb.max().item(Float.self)
    let threshold = maxDb - topDb

    let rmsDbArray = rmsDb.asArray(Float.self)
    guard let first = rmsDbArray.firstIndex(where: { $0 > threshold }) else {
        return audio
    }
    let last = rmsDbArray.lastIndex(where: { $0 > threshold }) ?? first
    let startSample = max(0, first * hopLength)
    // One hop past the last frame, not one frame length past its start:
    // `last * hopLength + frameLength` keeps 1536 samples more than librosa does, of
    // the silence this exists to remove, at the end of every clip that has any.
    let endSample = min(audio.dim(0), (last + 1) * hopLength)
    if endSample <= startSample {
        return audio
    }
    return audio[startSample..<endSample]
}

private func reflectPad1D(_ x: MLXArray, padding: Int) -> MLXArray {
    if padding <= 0 {
        return x
    }
    let leftIdx = MLXArray(
        Array(stride(from: padding, through: 1, by: -1))
    )
    let rightStart = x.dim(0) - 2
    let rightEnd = x.dim(0) - padding - 1
    let rightIdx = MLXArray(
        Array(stride(from: rightStart, through: rightEnd, by: -1))
    )
    let left = MLX.take(x, leftIdx, axis: 0)
    let right = MLX.take(x, rightIdx, axis: 0)
    return MLX.concatenated([left, x, right], axis: 0)
}

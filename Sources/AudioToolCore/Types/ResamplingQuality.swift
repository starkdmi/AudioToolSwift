//
//  ResamplingQuality.swift
//  AudioToolCore
//
//  How audio is converted between sample rates
//

import Foundation

/// Resampling quality.
///
/// - Important: These are not simply "worse" and "better". Each model here was
///   converted from a Python implementation, and the resampler that pipeline used is
///   part of what the model was validated against - so this is a correctness setting,
///   not a speed/quality dial. Do not "upgrade" a provider's choice on
///   signal-processing grounds; changing which resampler feeds a model changes that
///   model's output, and needs measuring against the reference.
///
///   The references have been read. They do not agree with each other, and the
///   deciding evidence is the *Swift* port in each case - that is the thing that was
///   validated against Python, kaldi filters, FFT conventions and the rest:
///
///   | Model            | Python reference          | Swift generator asks for      |
///   | ---------------- | ------------------------- | ----------------------------- |
///   | MossFormer2 SE   | `scipy.signal.resample`   | `AudioLoader` default: `.auto` |
///   | MossFormer2 SR   | `librosa.resample`        | Mastering / `.max`            |
///   | MossFormer2 SS   | -                         | Mastering / `.max`            |
///   | Demucs           | `torchaudio` Resample     | `AudioLoader` default: `.auto` |
///   | FRCRN            | none - 16 kHz in          | `AudioLoader` default: `.auto` |
///   | USS              | `librosa.load`            | Mastering / `.max`            |
///   | Chatterbox       | -                         | no resampling at all          |
///
///   Two settings, not one, and the split does not follow "which is better". A model
///   whose generator names Mastering gets ``high``; a model whose generator leaves
///   `AudioLoader` alone gets ``auto``, a band-limited sinc in both directions.
///
///   ``auto`` used to copy what the loader did at the time: Catmull-Rom interpolation
///   upward and AVAudioConverter `Normal` downward. Neither leaves the band alone,
///   and neither is a resampler any of the Python references uses, so copying them
///   reproduced the loader rather than anything a model was validated behind. See
///   ``auto`` for the measurements.
///
///   The trap this table exists to close: every Python reference that resamples is
///   band-limited, so it is tempting to conclude they all want the best band-limited
///   option the platform offers. They do not. `scipy`'s FFT method, `torchaudio`'s
///   windowed sinc, librosa's soxr and AVAudioConverter's two algorithms are five
///   different filters differing in transition band, stopband and phase, and a
///   separator's output is sensitive enough to input perturbation that the difference
///   survives to the result. Reproducing the port beats approximating the paper.
///
///   For scale, on a 48 -> 16 kHz downsample of a signal carrying content to 22 kHz:
///
///   | Compared with Mastering/`.max`   | Relative RMS difference |
///   | -------------------------------- | ----------------------- |
///   | ``balanced`` (Catmull-Rom)       | 131%                    |
///   | AVAudioConverter defaults        | 25%                     |
///   | ``balanced``, band-limited input | 0.56%                   |
///
///   The 131% is aliased content exceeding the signal itself. The last row is the same
///   comparison on audio already under the target Nyquist, where there is nothing to
///   fold: aliasing is the whole difference, so the choice only bites when the
///   caller's audio is wider than the model's band. Within the band the resamplers
///   agree closely and introduce no relative group delay.
///
///   Providers declare what they want via ``AudioProcessor/preferredResamplingQuality``
///   and the facade's edge conversion honours it, so the choice travels with the model
///   rather than being decided by whoever happens to call.
public enum ResamplingQuality: Sendable {
    /// Linear interpolation (fastest, lowest quality)
    case fast
    /// Cubic interpolation - Catmull-Rom.
    ///
    /// Interpolation with no filter. On a downsample it folds content above the new
    /// Nyquist frequency back into the band at the level it had. On an upsample it
    /// rolls off the top of the band - 0.5 dB at half the source Nyquist frequency,
    /// 2.9 dB at 80% of it - and leaves an image of everything it passes above that
    /// frequency, 8 dB below the tone at 80%. It is close to the others only on
    /// material that stays well under both Nyquist frequencies. The "~84 dB SNR"
    /// figure carried over from AudioUtils describes the interpolator, not
    /// downsampling.
    case balanced
    /// AVAudioConverter with the Mastering algorithm at maximum quality.
    ///
    /// Band-limited. Requested explicitly by the MossFormer2 SR, MossFormer2 SS and
    /// USS generators. Not bit-identical to soxr, scipy or torchaudio - the nearest
    /// analogue available on the platform, and not automatically the right one.
    case high
    /// A band-limited sinc: resampy's `kaiser_best` design, in SwiftAudio's polyphase
    /// engine. The default.
    ///
    /// Whichever way the rate moves, content above the lower of the two Nyquist
    /// frequencies is removed - aliases and images measure 128 dB down or more - and
    /// what is below 0.85 of that frequency passes unchanged. Above it the response
    /// falls: 2.2 dB down at 0.90, 5.9 dB at 0.917. Adds no delay.
    ///
    /// It is computed on the CPU in `Double`, so the same input gives the same output
    /// on every OS release, which ``high`` cannot promise.
    ///
    /// This is the choice for a model whose reference resampler has not been
    /// reproduced: a correct resampler with a published design, not a match for any
    /// one pipeline's.
    case kaiserBest
    /// For a model whose port left the choice of resampler to SwiftAudio's
    /// `AudioLoader`: a band-limited sinc in both directions, the same filter as
    /// ``kaiserBest``.
    ///
    /// The providers that declare it as their preference - MossFormer2 SE 48K, FRCRN
    /// and Demucs - do so because their generators build the loader without naming a
    /// method. It is a separate case from ``kaiserBest`` so that the declaration keeps
    /// saying where the choice came from.
    ///
    /// It used to be what the loader did then: Catmull-Rom interpolation when
    /// upsampling, AVAudioConverter's `Normal` algorithm at `.high` when downsampling.
    /// Measured with tones, `Normal` from 48 to 16 kHz is 1.4 dB down at 6.4 kHz and
    /// 6 dB down at 7.2 kHz, inside the band it is there to keep, and returns 8.4 kHz
    /// at 7.6 kHz only 25 dB down; Catmull-Rom is described under ``balanced``. So a
    /// model declaring ``auto`` got a tilted band in one direction and images in the
    /// other, from two unrelated filters.
    ///
    /// The engine does not use the loader's own resampler: `AudioEngine.loadAudio`
    /// decodes with the loader and converts with this, so a file and a buffer are
    /// resampled by the same code whatever SwiftAudio version is resolved.
    case auto
}

// MARK: - Resampling Errors

public enum ResamplingError: Error, Sendable {
    case invalidFormat
    case invalidParameters(String)
    case conversionFailed
}

// MARK: - AudioBuffer Resampling Extension

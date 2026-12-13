# Audio model parity

## MossFormer2 SE 48K

**Correction for 0.2.1.** Its 109.4–116.1 dB figure described a waveform
with the edges excluded or the Swift edge treatment copied into PyTorch.
Against unmodified upstream, whole-clip SNR on the same eight four-second
clips was **7.5–38.5 dB** with dither off. The distinction matters even
when the model's mask agrees. The old reconstruction added frames at both
ends and suppressed two frequency bins in those frames.

### Candidate behavior

The candidate uses ClearerVoice-Studio's non-centred STFT and inverse
transform with the original mask and no extra frames. Up to and including
960,000 samples (20 s), it takes one pass. A final incomplete hop is
zero-filled, including the last 192 samples at 9.9 s. Longer recordings use
4 s windows starting every 3 s. At 21.75 s the final kept quarter-second
comes from the padded window starting at 21 s.

The default file loader preserves gain and uses FP32 input, including for
file batches. The previous loader normalized peaks and rounded samples to
FP16. To request that processing explicitly, pass
`PipelineConfiguration(enableFloat16: true, normalizationMode: .automatic)`.
Fewer than 1,920 samples cannot fill a frame. These inputs return silence
of the original length, even with `maxDirectDuration: 0`.

At exactly 22, 25, 28 s and every 3 s thereafter, upstream leaves 24,000
samples silent. There are two distinct comparisons for these lengths.

- `.upstream` reproduces the silence. The reference receives the original
  input. Use `MossFormer2SE48KProvider(tailPolicy: .upstream)` or
  `PipelineConfiguration(tailPolicy: .upstream)`.
- `.complete` (default) decodes the missing half-second. The comparison
  runs the same unmodified PyTorch decoder on a **different input**, the
  recording plus one zero sample, and keeps the original sample count.
  This result differs from upstream on the original input.

For other lengths the two policies coincide. For lower peak memory on iOS,
`maxDirectDuration: 4` forces earlier chunking. That changes model context
for recordings between 4 and 20 s and falls outside the parity comparison.
The FP32 provider budgets 3.55 GB at 20 s and 1.15 GB at 4 s. These are
residency estimates. Actual usage varies by machine.

### Padded frames

The independent check of `a59f042` found a maximum sample error of
`1.228e-5` on a noisy 30 s recording, above the `1e-5` limit. In the
window starting at 27 s, the batched GPU FFT in mlx-swift 0.29.1 leaked
energy into frame 375, the first frame containing only padding and dither.
Unit dither did not prevent this. Version 0.2.2 moved the Kaldi
filterbanks to CPU for both fresh and replayed draws.

The local candidate uses SwiftAudio's `independentFFT` option for
MossFormer2 SE. The Metal real FFT packs two real frames into one
complex transform. Separating them can leave roundoff from the louder
frame in its neighbor. A batched complex FFT gives each frame its own
transform. Keeping bins from DC through Nyquist gives the same spectrum
shape as the real FFT. The rest of the pipeline and dither scale are
unchanged.

CI includes a separate 30 s input of deterministic loud noise. It compares
all 60 log-mel bins at frame 375 against torchaudio with a `1e-4` absolute
limit, as well as checking every output sample under both tail policies.
On this input the former GPU path passed the waveform check (`6.97e-6`)
but failed the frame check (`0.01437`). With CPU filterbanks the frame
error fell to `7.63e-6` and the peak FP32 waveform error was `3.145e-6`.
With FP16 weights the waveform error reached `4.469e-3`. This synthetic
case exercises the leak independently of the recording on the other machine.

### Independent FFT on M1 Pro

Local Release build, FP32 weights, mlx-swift 0.29.1, 48 kHz mono input,
fresh dither. Times exclude model loading and one provider warm-up.
Provider speeds are medians of three CPU baseline and five candidate runs.
The filterbank measurements are medians of 21 evaluations after three
warm-ups, including noise generation and synchronization.

| Input | Provider, 0.2.2 | Provider, independent FFT | Filterbanks, 0.2.2 | Filterbanks, independent FFT |
|---|---:|---:|---:|---:|
| 4 s | 24.25× | 28.35× | 18.16 ms | 1.83 ms |
| 20 s | 35.15× | 42.56× | 83.86 ms | 4.90 ms |
| 120 s | 18.74× | 21.49× | 4 s windows | 4 s windows |

The largest observed MLX allocation peak during the 20 s provider call
grew from 2.143 to 2.171 GB. This excludes other process memory. At
4, 20 and 30 s with MLX seeds 41 and 42, the candidate's FP32 output
differed from the released path by at most `2.46e-6`. This comparison
uses normal inference.

With recorded PyTorch dither, the two local runs covered the CI speech
fixture and the television recording described below. Both also included
the same loud-noise case. All 180 comparisons against PyTorch met the
`1e-5` FP32 limit, including the separate tail references described above.
The maximum absolute error was `3.31e-6` on loud noise, `2.58e-6` on the
television recording and `1.44e-6` on speech. All 36 streaming versus
buffered checks were within `1.20e-7`. The padded frame error was
`9.06e-6` against the `1e-4` limit. In the separate FP16 checkpoint
run, peak waveform errors were `9.39e-4` on the television recording
and `4.469e-3` on loud noise.

The intermediate values changed slightly. On the first 4 s of the
television recording, feature SNR against PyTorch went from 131.10 to
129.54 dB and mask SNR from 107.17 to 106.49 dB. On the CI speech
fixture the corresponding values went from 140.84 to 139.04 dB and
115.87 to 115.69 dB. The independent M4 recording that exposed the
original leak was unavailable locally.

### Independent verification of `97b72d1`

All 95 FP32 comparisons against unmodified ClearerVoice passed the
`1e-5` whole-waveform limit. The maximum was `2.35e-6`, including
`1.9e-6` on the previously failing 30 s recording. Fourteen additional
comparisons, including loud noise, peaked at `6.83e-6`. The repository
suite passed all 60 checks on that recording without skips.

Throughput with CPU filterbanks fell from 54.8× to 46× real time at
4 s and from 41.3× to 32.6× at 120 s compared with `a59f042`. One of
three runs at 20 s peaked at 3.41 GB, exceeding the old 3.31 GB estimate.

### Earlier CPU filterbank measurements

The reference was ClearerVoice-Studio `6b3774dc79c46ae8bed2a4fa5f706f0ac8c75c61`,
torch and torchaudio 2.6.0 on CPU, with the original FP32 checkpoint.
Both sides used identical 48 kHz mono float samples without normalization
and identical per-frame Kaldi dither (unit scale). Normal inference draws
fresh noise. This local run used prefixes of a 30 s television recording
repeated to 120 s, so these cases test length boundaries on one recording.

The table reports the **largest absolute sample error** on these inputs.
It does not establish an upper bound for other recordings or dither draws.
The pipeline, mixed-length array batch, provider and concatenated
`processStream` output were each compared in full, including both edges.
The FP16 column uses the FP16 checkpoint with FP32 inputs and reference.

| Comparison | FP32 | FP16 weights |
|---|---:|---:|
| Same input, 14 lengths, including original silence at 22 and 25 s | 3.286e-6 | 9.403e-4 |
| Completed 22 and 25 s vs the one-sample-longer reference, cropped | 1.554e-6 | 7.344e-4 |
| Stream vs buffered provider across both groups | 8.941e-8 | 8.941e-8 |

Values are rounded up. The FP32 waveform limit is `1e-5`. The intermediate
tensors have separate scales. On the first 4 s, the complete filterbank and
delta tensor measured 131.10 dB SNR with maximum error `1.231e-4`. The
predicted mask measured 107.17 dB with maximum error `1.383e-5`. Neither
intermediate met a `1e-5` maximum absolute error limit. The smaller
[CI diagnostic](../Tests/AudioToolMLXIntegrationTests/MossFormer2ParityTests.swift)
checks 64 positions per stage with dither off and upstream reconstruction.

On the separate speech fixture used in CI, a local run with SwiftAudio
1.6.2 measured a peak FP32 waveform error of `1.468e-6` over all 64
comparisons and a peak streaming versus buffered difference of `1.193e-7`.
The first 4 s measured 140.84 dB for features and 115.87 dB for the mask.

### Reproduce the waveform check

The [model-backed CI job](../.github/workflows/ci.yml) uses the tracked
[48 kHz speech fixture](../Tests/AudioToolFluidAudioTests/Fixtures/test_48k.wav)
and the [original FP32 checkpoint](https://huggingface.co/alibabasglab/MossFormer2_SE_48K/tree/eff8c97925c8bec812af707814b3e5d777fd4503).
It checks the checkpoint's SHA-256 before loading it, caches the generated
reference files, and requires passing results for both the shared-dither
stages and the whole FP32 waveform. Skipping either fails that job.

Use the upstream checkout above and Python 3.11. For other inputs, supply
48 kHz mono PCM16 WAV or raw little-endian FP32 samples.
Regenerate older directories to include the loud-noise references.
The [generator](../Scripts/mossformer2-reference.py) repeats short recordings,
runs the stock decoder with seed 1 for each input, and independently replays
the same draws using a CPU generator. The model hook only records features
and masks. Generate files outside the repository.

```bash
python3 -m pip install -r Scripts/mossformer2-requirements.txt
python3 Scripts/mossformer2-reference.py \
  "$CLEARERVOICE_STUDIO" "$CHECKPOINT/last_best_checkpoint.pt" \
  Tests/AudioToolFluidAudioTests/Fixtures/test_48k.wav "$REFERENCE_DIR"

swift build --build-tests
./Scripts/build_mlx_metallib.sh debug
RUN_INTEGRATION_TESTS=1 \
  AUDIOTOOL_MOSSFORMER2_SE_REFERENCE="$REFERENCE_DIR" \
  AUDIOTOOL_MOSSFORMER2_SE_WEIGHTS="$WEIGHTS/model_fp32.safetensors" \
  AUDIOTOOL_MOSSFORMER2_SE_FP16_WEIGHTS="$WEIGHTS/model_fp16.safetensors" \
  swift test --filter MossFormer2LongAudioModelTests
```

The [full tests](../Tests/AudioToolMLXIntegrationTests/MossFormer2WaveformTests.swift)
cover 4 s, 4 s plus 1, 192 or 383 samples, 9.9, 10, 20, 20 plus one sample,
20.5, 21.75, 22, 25, 30 and 120 s. Both rows of each batch are checked
against their own references, including two different 30 s recordings.
Check that `testSharedDitherStages` and
`testWholeWaveformFP32` actually ran. Locally they skip without the
reference directory. The optional FP16 report needs the second weights path.

## Chatterbox

Chatterbox 0.1.7 pools each CAMPPlus channel over time with the sample
standard deviation. The Swift port used population variance and added
`1e-5` before taking the square root. The constant-channel test in
[ChatterboxSegmentPoolingTests](../Tests/AudioToolMLXIntegrationTests/ChatterboxSegmentPoolingTests.swift)
checks that zero variance produces zero deviation.

For custom voices, both `setReferenceAudio` entry points require at least
45 ms of audio. At 16 kHz that is 720 samples, enough for three 25 ms
Kaldi frames spaced 10 ms apart. The stride-two layer then leaves two
values for the sample standard deviation. The provider checks duration
before resampling and preserves the installed voice if a replacement fails.
The 45 ms limit protects the encoder. For voice cloning, use several
seconds of clear speech. Clips as short as 45–100 ms can produce audio
that hits the output limit. When reading a file, the loader rejects more
than two channels with `AudioLoaderError.invalidChannelCount` before the
duration check.

For the FP32 check, I used the original `speaker_encoder.*` weights from
`ResembleAI/chatterbox`'s `s3gen.safetensors`. Both encoders received
identical 16 kHz samples from torchaudio 2.6.0 resampling prefixes of
`speech_24k.wav`. The reference was the unmodified CPU implementation of
`CAMPPlus.inference` in Chatterbox 0.1.7. These are SNRs over all 192
speaker embedding values.

| Clip length | Previous pooling | Sample deviation | Peak absolute error after fix |
|---:|---:|---:|---:|
| 0.5 s | 35.24 dB | 104.42 dB | 1.756e-5 |
| 1 s | 41.21 dB | 108.86 dB | 9.537e-6 |
| 2 s | 47.31 dB | 103.83 dB | 1.669e-5 |
| 3 s | 51.31 dB | 108.30 dB | 1.334e-5 |

The [conditioning suite](../Tests/AudioToolMLXIntegrationTests/ChatterboxConditioningParityTests.swift)
uses the provider's file path and the pinned FP16 checkpoint in CI. Against
stored PyTorch values, local SNR was 49.18 dB on `speech_24k.wav` and
45.83 dB on `speech_dialogue.wav`. These checks cover conditioning only.
Separate tests check the vocoder waveform and T3 alignment.

## Kokoro and Misaki

### Decoder phase

Kokoro feeds both magnitude and phase to its generator. The DC and
Nyquist bins of the 20-point real FFT should have zero imaginary part.
A negative rounding residual can give a phase near −π where PyTorch
returns +π. The decoder sees a difference of nearly 2π. Swift now supplies
positive zero for those imaginary components before taking the angle.
[KokoroPhaseTests](../Tests/AudioToolMLXIntegrationTests/KokoroPhaseTests.swift)
checks the actual phase values, including a complex bin and an odd-length
FFT where the highest bin must keep its imaginary part.

In a local replay of five utterances, median generator waveform SNR against
unmodified Kokoro 0.9.4 rose from 24.19 to 73.46 dB. Both implementations
received the same generator input, style vector and harmonic source captured
from PyTorch with `af_heart` and seed 42. For “Yes.”, 1,624 of 6,481 Nyquist
phases differed by more than three radians before the fix and zero after.
These figures isolate the generator. They exclude pronunciation, predicted
pitch and the random excitation generated separately in normal synthesis.

### Text and duration

The default line split follows Kokoro's `\n+` pattern, including the LF in
CRLF. Within a line, Kokoro gives MisakiSwift spaces for bare CR, vertical
tab, form feed, NEL, U+2028 and U+2029. This keeps the words on either
side distinct without starting another synthesis pass. Kokoro omits the
inserted space next to emitted punctuation such as a full stop. Silent
marks such as parentheses keep the word boundary. In `Item\u2028#5 here.`
Swift reads “Item five” with the same space as in `Item #5 here.` Python
Misaki 0.9.4 with EspeakFallback joins the two words at the separator.

After an inline separator, Kokoro treats Unicode whitespace, invisible
scalars with the `Default_Ignorable_Code_Point` property (such as soft
hyphens and zero-width spaces), and scalars that form a single Swift
`Character` with a space as part of the gap. This keeps an unattached
accent or variation selector from pulling the gap into a word.
Kokoro replaces each UTF-8 byte of the gap with one ASCII space and
measures offsets in native UTF-8 storage before mapping word ranges back
into the caller's text, including strings bridged from NSString by
`JSONSerialization`.

For `Hello\u2028\u200Bthere.`, Swift gives “there” the same pronunciation
as with U+2028 alone (`ðɛɹ`). Python Misaki 0.9.4 with EspeakFallback
stresses it in both cases (`ðˈɛɹ`).

MisakiSwift `1.0.5-static.2` treats a single fractional digit as tenths of
the currency unit. It reads `$1.5` as “one dollar and fifty cents”. Python
misaki 0.9.4 reads “one dollar and five cents”. Swift preserves the amount.

Inline separators inside numbers can also change the reading. With the
separators written as Unicode escapes, `$\u202945.99` keeps dollars and
cents in Swift, and `$45\u2028.99` keeps “dollars” before “point nine nine”.
Python misaki 0.9.4 with EspeakFallback drops the currency unit in both
examples. In `It costs $\u202945.99`, Swift emits two phoneme spaces after
“costs” because the silent dollar sign retains the separator's space.
Swift reads `7\u0085.5` as “seven point five”, while Python
produces a punctuation break between the two digits.

There are also known tense differences. In the independent evaluation,
Swift used present-tense “read” in “She opened the letter slowly and read
it twice” and “They read the papers every Sunday.” The Python tagger
selected the past tense in both cases.

On 30 texts in both US and UK English, MisakiSwift `1.0.5-static.2` matched
Python misaki 0.9.4 on 29 phoneme strings per dialect. In “We have read that
story before” Python stressed “that” and Swift left it unstressed. Both read
the verb in the past tense. The texts included prices, years and decimals.
This is a new evaluation set and cannot establish a before-and-after score
on the earlier corpus.

For the 0.2.1 acoustic comparison, both implementations used the Swift phonemes,
the same token IDs, `af_heart` at the row for that token count and speed 1.
Across 60 utterances, the largest absolute duration encoder error against
kokoro 0.9.4 was 0.0000657. All 3,727 rounded durations and all 60 audio
lengths agreed. Mean absolute log-mel distance was 0.602 dB, compared with
0.413 dB between two PyTorch seeds (24 kHz, FFT 1,024, hop 256, 80 mel bands,
power floored at 1e-10). The decoder uses random excitation.

[KokoroDurationParityTests](../Tests/AudioToolMLXIntegrationTests/KokoroDurationParityTests.swift)
holds phonemes fixed and checks a different encoder channel at each token,
then every rounded duration. Reference values come from
`predictor.text_encoder` and `forward_with_tokens` in kokoro 0.9.4 with
the original Kokoro-82M v1.0 weights. One predicted duration in this fixture
is within 0.0005 of a half frame. The model-backed CI job sets
`AUDIOTOOL_DOWNLOAD_KOKORO=1` to fetch the pinned model and `af_heart` voice
and requires this test to pass. For a local run, set `RUN_INTEGRATION_TESTS=1`
and `AUDIOTOOL_KOKORO_WEIGHTS` to the MLX checkpoint directory.

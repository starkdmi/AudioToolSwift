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

### Local measurements

The reference was ClearerVoice-Studio `6b3774dc79c46ae8bed2a4fa5f706f0ac8c75c61`,
torch and torchaudio 2.6.0 on CPU, with the original FP32 checkpoint.
Both sides used identical 48 kHz mono float samples without normalization
and identical per-frame Kaldi dither (unit scale). Normal inference draws
fresh noise. This local run used prefixes of a 30 s television recording
repeated to 120 s, so these cases test length boundaries on one recording.

The table reports the **largest absolute sample error** over each group.
The pipeline, mixed-length array batch, provider and concatenated
`processStream` output were each compared in full, including both edges.
The FP16 column uses the FP16 checkpoint with FP32 inputs and reference.

| Comparison | FP32 | FP16 weights |
|---|---:|---:|
| Same input, 14 lengths, including original silence at 22 and 25 s | 1.871e-6 | 9.397e-4 |
| Completed 22 and 25 s vs the one-sample-longer reference, cropped | 1.871e-6 | 7.348e-4 |
| Stream vs buffered provider across both groups | 1.193e-7 | 8.941e-8 |

Values are rounded up. The FP32 waveform limit is `1e-5`. The intermediate
tensors have separate scales. On the first 4 s, the complete filterbank and
delta tensor measured 129.53 dB SNR with maximum error `1.755e-4`. The
predicted mask measured 104.61 dB with maximum error `1.586e-5`. Neither
intermediate met a `1e-5` maximum absolute error limit. The smaller
[CI diagnostic](../Tests/AudioToolMLXIntegrationTests/MossFormer2ParityTests.swift)
checks 64 positions per stage with dither off and upstream reconstruction.

On the separate speech fixture used in CI, a local run with SwiftAudio
1.6.2 measured a peak FP32 waveform error of `1.617e-6` over all 64
comparisons and a peak streaming versus buffered difference of `1.193e-7`.
The first 4 s measured 139.40 dB for features and 115.80 dB for the mask.

### Reproduce the waveform check

The [model-backed CI job](../.github/workflows/ci.yml) uses the tracked
[48 kHz speech fixture](../Tests/AudioToolFluidAudioTests/Fixtures/test_48k.wav)
and the [original FP32 checkpoint](https://huggingface.co/alibabasglab/MossFormer2_SE_48K/tree/eff8c97925c8bec812af707814b3e5d777fd4503).
It checks the checkpoint's SHA-256 before loading it, caches the generated
reference files, and requires passing results for both the shared-dither
stages and the whole FP32 waveform. Skipping either fails that job.

Use the upstream checkout above and Python 3.11. For other inputs, supply
48 kHz mono PCM16 WAV or raw little-endian FP32 samples.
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
20.5, 21.75, 22, 25, 30 and 120 s. Check that `testSharedDitherStages` and
`testWholeWaveformFP32` actually ran. Locally they skip without the
reference directory. The optional FP16 report needs the second weights path.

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

The default line split follows Kokoro's `\n+` pattern. CRLF contains a line
feed, while a bare carriage return and Unicode line separators stay within
the same pass.

MisakiSwift `1.0.5-static.2` treats a single fractional digit as tenths of
the currency unit. It reads `$1.5` as “one dollar and fifty cents”. Python
misaki 0.9.4 reads “one dollar and five cents”. Swift preserves the amount.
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

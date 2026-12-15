# Audio model parity

## MossFormer2 SE 48K

**Correction for 0.2.1.** Its 109.4–116.1 dB figure described a waveform
with the edges excluded or the Swift edge treatment copied into PyTorch.
Against unmodified upstream, whole-clip SNR on the same eight four-second
clips was **7.5–38.5 dB** with dither off. The distinction matters even
when the model's mask agrees. The old reconstruction added frames at both
ends and suppressed two frequency bins in those frames.

### Decoding behavior in 0.2.3

MossFormer2 SE uses ClearerVoice-Studio's non-centred STFT and inverse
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

Version 0.2.3 pins SwiftAudio 1.6.3 and enables `independentFFT` for
MossFormer2 SE. No local override is needed. The independent FFT
measurements below used AudioToolSwift `f6309da` with a local override
to SwiftAudio `2b2c6e6`. Its source tree matches the 1.6.3 tag.

The Metal real FFT packs two real frames into one complex transform.
Separating them can leave roundoff from the louder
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
4, 20 and 30 s with MLX seeds 41 and 42, the largest FP32 difference
between the candidate and 0.2.2 on this M1 Pro was `2.46e-6`. This
compares two Swift runs with fresh dither generated from the same seed.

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

### Independent FFT on M4

The independent M4 check used the same pair of commits. All 21,132
frame-isolation cases passed. SwiftAudio's default path matched 1.6.2
bit for bit in 102 cases. At 4 s, three candidate runs were near 42×
real time and three were near 54×.

| Input | Provider, 0.2.2 | Provider, independent FFT | Filterbanks, 0.2.2 | Filterbanks, independent FFT |
|---|---:|---:|---:|---:|
| 4 s | 45.05× | 48.18× | 12.35 ms | 2.24 ms |
| 20 s | 43.32× | 50.17× | 60.48 ms | 11.24 ms |
| 120 s | 32.53× | 38.07× | 4 s windows | 4 s windows |

With MLX seed 41, the two Swift paths differed by `5.156e-6` at 30 s.
With recorded PyTorch draws, all 95 FP32 waveform comparisons passed
against unmodified ClearerVoice (maximum `2.086e-6`, noisy 30 s recording
`1.937e-6`). Eight additional comparisons peaked at `6.422e-6`. The
loud-noise waveform error was `5.886e-6` and the padded frame error was
`1.395e-5` (frame limit `1e-4`). The speech fixture measured 135.81 dB
for features and 114.56 dB for the mask.

**Additional dither draws exceeded the waveform limit on both paths.**
On the noisy recording (PyTorch seeds 21–44) and loud noise (21–35),
each path passed 37 of 39 full-waveform comparisons at `1e-5`. The
candidate peaked at `1.737e-5` on the recording with seed 31, at zero-based
sample 1,439,821 of 1,440,000. The large errors on that recording were
174–183 samples from the end, counting the final sample as 1. Version
0.2.2 peaked at `1.066e-5` on loud noise with seed 34 and reached
`1.025e-5` on the recording with seed 28.

### M4 tail diagnostic

The follow-up replayed the noisy recording's window starting at 27 s
with identical dither draws. The table gives the peak absolute sample
error in the kept part of that window against the unmodified FP32
reference. Both paths ran the Swift model and reconstruction. Only the
filterbank computation changed.

| PyTorch reference | Seed | Independent GPU FFT | CPU filterbanks |
|---|---:|---:|---:|
| 2.14.1 | 31 | `1.737e-5` | `1.76e-6` |
| 2.6.0 | 31 | `1.884e-5` | `7.2e-7` |
| 2.14.1 | 28 | `7.45e-6` | `1.028e-5` |
| 2.14.1 | 11 | `1.94e-6` | `1.94e-6` |

At seed 31, the largest differences feeding the spike were in the
predicted mask at frames 370–374, bins 5–8 (125–200 Hz). The mask error
there was `4.6e-5` to `5.5e-5` with GPU filterbanks and `5e-6` to
`7e-6` with CPU filterbanks. With the PyTorch mask, Swift reconstruction
alone differed by `4.2e-7`. The overlap-add denominator was about 1.986.

The following substitutions were diagnostic only. Against PyTorch
2.14.1, supplying PyTorch features to the Swift model gave `2.38e-6`.
Feeding Swift GPU features to the PyTorch model gave `4.53e-6`. Replacing
only frames 371–375 of the PyTorch features with their Swift values gave
`1.18e-5`. These errors do not add linearly.

The two PyTorch versions produced identical draws and features for seed
31. Their tail waveforms differed by `1.55e-6`. In a separate precision
check the FP32 reference differed from its FP64 run by `5.57e-6` at
seed 31. The GPU and CPU paths differed from that FP64 run by `2.29e-5`
and `3.93e-6` respectively. The release criterion remains `1e-5` against
the original FP32 output over the whole waveform.

### M4 sweep across 100 dither draws

The independent follow-up used PyTorch seeds 21–120 on the **same**
30 s recording. Each observation is the maximum absolute sample error
over samples 1,320,000 through 1,439,999, the kept part of the last pass.
The reference used torch 2.14.1 and torchaudio 2.11.0. The Swift Debug
build used Swift Build's bundled `default.metallib`.

| Comparison | Median | Maximum (seed) | Above `1e-5` |
|---|---:|---:|---:|
| GPU vs PyTorch FP32 | `1.52e-6` | `2.083e-5` (57) | 7/100 |
| CPU vs PyTorch FP32 | `1.55e-6` | `3.12e-5` (69) | 3/100 |
| GPU vs FP64 diagnostic | `1.66e-6` | `2.295e-5` (31) | 4/100 |
| CPU vs FP64 diagnostic | `1.51e-6` | `2.019e-5` (69) | 2/100 |
| PyTorch FP32 vs FP64 diagnostic | `7.58e-7` | `1.281e-5` (57) | 2/100 |

Only seed 69 exceeded the FP32 limit on both Swift paths. The paired
counts give an exact two-sided McNemar p-value of 0.289. This sample
does not establish equivalence. The GPU model inputs had higher RMS
error against FP64 than the CPU inputs on every draw. Feature error
near the tail was a poor predictor of waveform error. The FP64 results
measure sensitivity to precision and leave the FP32 target unchanged.

### Where the M4 tail error grows

The follow-up traced 57 activations per feature path on the same M4.
All seven runs reproduced the stock Swift masks exactly and passed the
PyTorch replay checks. Five selected seeds used the noisy recording, one
run repeated seed 31 and one used loud noise. The comparisons below use
the original FP32 waveform as the fixed target.

**Early layers influence the final sample.** Each column moves the
boundary between Swift and PyTorch. Swift computed the GPU features
and ran through the indicated stage, then PyTorch ran everything left,
including synthesis. Values are signed errors at sample 1,439,821 in
units of `1e-6`. The last column uses the full Swift model with PyTorch
synthesis.

| Seed | Features only | Input norm | Encoder | Position added | First attention | Final mask |
|---|---:|---:|---:|---:|---:|---:|
| 31 | −4.53 | −10.76 | −7.72 | −8.08 | −17.43 | −17.29 |
| 52 | +1.82 | +6.26 | +7.66 | +7.27 | +13.98 | +13.56 |
| 57 | −9.09 | −8.23 | −9.24 | −8.91 | −20.09 | −20.74 |
| 69 | +12.13 | +8.11 | +8.14 | +8.17 | +10.76 | +11.50 |
| 102 | −0.33 | −0.24 | −0.33 | −0.33 | −0.06 | −0.06 |

Across GPU, CPU, reference and patched features for these five seeds,
the first-attention boundary and the ordinary Swift path agreed on
whether this one sample exceeded `1e-5` in all 20 cases (nine above).
The largest difference between the two results was `1.82e-6`. These
selected cases cannot estimate a failure rate. Even with reference
features, the Swift model and synthesis reached `−1.33e-5` on seed 57.

**The last two blocks amplify earlier differences.** In frames 370–374,
GPU-path RMS error relative to the reference activation grew from
`4.5e-6` after block 21 to `2.83e-5` after block 23 on seed 31. On seed
102 it fell from `3.7e-6` to `2.8e-6`. At the last memory unit on seed
31, evaluating PyTorch on the incoming Swift state produced an RMS
difference of `1.13e-3` from PyTorch on its own state. Switching that
unit to Swift on the same input added a much smaller local difference
of `1.71e-5`. The trace does not isolate a single faulty operation.

### Loud-noise seed sweep on M1 Pro

A local Debug diagnostic replayed PyTorch seeds 21–35 on the same 30 s
synthetic noise, comparing all 1,440,000 samples per seed with the stock
ClearerVoice decode (torch and torchaudio 2.6.0, FP32). The GPU candidate
passed 15/15 with a peak of `9.57e-6` at seed 31. Replaying the 0.2.2 CPU
filterbank path in the same build passed 14/15 with a peak of `1.0513e-5`
at seed 34. Both maxima were at zero-based sample 879,930, in the
unpadded window starting at 15 s.

For seed 34, using PyTorch log-mel bins and computing the deltas in Swift
reproduced the PyTorch model inputs exactly. The waveform error across
that window's kept samples then peaked at `3.89e-6`. Supplying the PyTorch
mask instead reduced it to `1.42e-7`. The reference waveform stayed
unchanged. The M4 control peaked at the same sample on loud noise with
seed 34 (`1.066e-5` CPU and `9.64e-6` GPU). This interior peak and the
noisy recording's tail spike occur in different windows.

Repeating the sweep with a single test executable and two Metal libraries
gave the same pass counts. With the previously cached library the peaks
were `9.57e-6` GPU and `1.050e-5` CPU. With Xcode 27.2 and
[`build_mlx_metallib.sh`](../Scripts/build_mlx_metallib.sh) targeting
`air64-apple-macos13.3`, they were `9.17e-6` GPU and `1.093e-5` CPU.
Both paths run the model on the GPU. The CPU label applies only to
filterbanks. With the rebuilt shaders the seed-1 television and loud-noise
suite passed all 90 FP32 waveform comparisons (maximum `3.45e-6`).

### SiLU with direct division

The [FFConvM activation](../Sources/Models/MossFormer2SE/FFConvM.swift)
uses `x / (1 + exp(-x))`. For large negative inputs the original MLX
Metal sigmoid loses precision when it subtracts a value close to one
from one. On the M4, direct division reduced RMS error against float64
SiLU on negative first-block inputs from `7.15e-8` to `1.11e-8` on loud
noise (seed 34, pass 5).

**FP16 checkpoint, FP32 activation.** A temporary M1 Pro Debug trace
inside `FFConvM` recorded the MLX tensor types while running
[`testWholeWaveformFP16`](../Tests/AudioToolMLXIntegrationTests/MossFormer2WaveformTests.swift)
on the television and loud-noise fixtures. Each of ten graph traces
covered 120 projections across 24 blocks. All weights were FP16 and
every SiLU input, exponential and result was FP32. All 90 waveform
comparisons returned finite samples at the expected length. The peak
error against FP32 was `4.4655e-3`. A separate 8,201-input grid forced
FP16 arithmetic and division returned zero for 1,183 representable
nonzero outputs. The measured checkpoint path needs no extra cast.

With division, the **standard FP32 waveform gate** passed 180/180 local
comparisons across the speech and television suites, including loud
noise, with a peak of `5.1931e-6`. The limit remains `1e-5`. The stress
tests below vary the recorded dither and include failures outside that
gate. They use unmodified ClearerVoice FP32 outputs and the same draws
in Swift and PyTorch.

**Whole-file stress test.** Each draw uses the GPU filterbank and one
array batch row. The table summarizes the peak absolute error over all
1,440,000 samples of the 30 s loud-noise input for seeds 21–35. Both
builds used `f6309da` with an activation selector, SwiftAudio `2b2c6e6`
and the same bundled Metal library. The original column uses MLX SiLU.

| Build and PyTorch reference | Original median | Division median | Original worst (seed) | Division worst (seed) | Within limit, original → division |
|---|---:|---:|---:|---:|---:|
| M1 Pro Release, 2.6.0 | `6.89e-6` | `5.60e-6` | `9.56e-6` (31) | `1.0684e-5` (25) | 15/15 → 14/15 |
| M4 Debug, 2.6.0 | `6.96e-6` | `6.04e-6` | `9.90e-6` (33) | `8.78e-6` (25) | 15/15 → 15/15 |
| M4 Debug, 2.14.1 | `7.17e-6` | `5.97e-6` | `1.042e-5` (33) | `8.60e-6` (25) | 14/15 → 15/15 |

Division reduced the peak on 12 of 15 draws in each comparison. On
the M1 Pro it increased seed 25 from `9.07e-6` to `1.0684e-5` at sample
879,930. That draw passed on the M4 against both references. The two
PyTorch versions differed by up to `2.89e-6` on identical loud inputs
and draws. Machine and build configuration also varied together.

The same array test used seeds 28, 31 and 34 on **different recordings**
on the two machines. On the M1 Pro television recording, both activations
passed all three draws against PyTorch 2.6.0. The worst peak rose from
`1.32e-6` to `2.00e-6`. On the M4 noisy recording, division reduced
the seed 31 peak from `1.737e-5` to `1.246e-5` against PyTorch 2.14.1.
It still exceeded the limit.

**M4 noisy recording, last window only.** The activation comparison
repeated the [100-draw sweep](#m4-sweep-across-100-dither-draws) with
both activations in one Debug build against PyTorch 2.14.1. Each peak
covers the 120,000 kept samples of pass 9. GPU and CPU identify where
the filterbanks ran.

| Filterbanks | Original median | Division median | Original worst | Division worst | Above `1e-5`, original → division |
|---|---:|---:|---:|---:|---:|
| GPU | `1.535e-6` | `1.088e-6` | `2.083e-5` | `1.600e-5` | 7/100 → 5/100 |
| CPU | `1.550e-6` | `1.296e-6` | `3.126e-5` | `2.798e-5` | 3/100 → 3/100 |

With GPU filterbanks, division moved 71 peaks closer to PyTorch and
27 farther away, with two ties. Seeds 31, 69, 75, 89 and 109 exceeded
the limit. Seed 89 was a new miss at `1.00136e-5`.

### Independent M4 verification of `768bab7`

With SwiftAudio `2b2c6e6` and direct-division SiLU, all 95 FP32
comparisons passed the `1e-5` gate against the stored seed-11 references.
The maximum was `2.503e-6` on a 192,383-sample batch item. The noisy
30 s recording measured `1.013e-6` through the file pipeline, provider
and stream. Eight additional comparisons peaked at `6.154e-6`. With
FP16 weights the outputs had the expected lengths and finite samples,
and all 1,200 traced SiLU inputs, exponentials and outputs were FP32.

On the repository's separate seed-1 loud-noise fixture, the worst FP32
error **rose** from `5.886e-6` at `f6309da` to `8.375e-6`. Outside the
gate set, all 15 loud draws and 23 of 24 noisy draws passed. Noisy seed
31 still reached `1.246e-5`. These measurements precede the GatedFSMN
epsilon change below.

### GatedFSMN channel normalization

ClearerVoice `6b3774d` constructs both channel normalizations in each
GatedFSMN block with PyTorch LayerNorm's default epsilon of `1e-5`.
The [Swift block](../Sources/Models/MossFormer2SE/GatedFSMNBlock.swift)
now passes that value explicitly at both sites, covering 48 layers.
The closing LayerNorm still uses `1e-6`. The gate sigmoids and direct
SiLU division are unchanged. The [regression test](../Tests/AudioToolMLXIntegrationTests/MossFormer2SENormTests.swift)
uses a synthetic frame with variance `1e-6` to distinguish the two
settings. With the old `1e-8`, both sites returned magnitudes of 0.9950
instead of 0.3015.

An independent M4 experiment switched only the channel epsilon in a
scratch build of `768bab7`. Of 74 FP32 comparisons with PyTorch 2.14.1,
42 peak errors fell, 19 rose and 13 were unchanged. Noisy seed 31 was
the only miss in both builds, moving from `1.2457e-5` to `1.1414e-5`.
That experiment included 27 cases from the gate plus 47 extra draws
and quiet or partly silent inputs. The final M4 verification below
tested the correction without the experimental switches.

On the M1 Pro, the corrected build passed all 180 local FP32 waveform
comparisons at `1e-5`. All 180 FP16-weight outputs were finite and had
the expected lengths. Both columns report peak absolute sample error
against unmodified ClearerVoice FP32 (PyTorch 2.6.0, recorded dither).
The final row compares Swift routes directly, with 36 checks per column.

| Local Debug check | FP32 weights | FP16 weights |
|---|---:|---:|
| CI speech | `1.5572e-6` | `5.1351e-4` |
| Television | `2.4289e-6` | `9.3922e-4` |
| Loud noise | `4.9844e-6` | `4.4654e-3` |
| Stream vs buffered provider | `1.1921e-7` | `1.4901e-7` |

The paired Release runs compared the full 30 s FP32 array output with
the same PyTorch draws before and after the correction. On loud seeds
21–35, 12 peak errors fell and three rose. The median fell from
`5.603e-6` to `5.461e-6`. **Seed 25 still exceeded the limit** at
zero-based sample 879,930, improving from `1.0669e-5` to `1.0282e-5`.
Both builds passed 14/15 loud draws and all three television draws
(seeds 28, 31 and 34). The local television input differs from the
M4 recording.

M1 Pro Release provider throughput with fresh dither, in multiples of
real time. Each cell is the median of six timed calls in two processes,
with one warm-up per duration per process. The second pair reversed
the build order. The changes were under 1% at all three lengths.

| Weights | Build | 4 s | 20 s | 120 s |
|---|---|---:|---:|---:|
| FP32 | `768bab7` | 30.79× | 43.93× | 23.00× |
| FP32 | Corrected epsilon | 30.85× | 44.24× | 23.07× |
| FP16 | `768bab7` | 36.35× | 44.06× | 25.67× |
| FP16 | Corrected epsilon | 36.29× | 43.85× | 25.47× |

### Independent M4 verification of `af1d2a2`

The M4 run used the model code in 0.2.3, SwiftAudio `2b2c6e6`,
mlx-swift 0.29.1 and the bundled Metal library. The CPU reference
was unmodified ClearerVoice `6b3774d` with PyTorch 2.14.1 and torchaudio
2.11.0. Both implementations used the same recorded dither draws.

All **95 FP32 comparisons** against the stored seed-11 references
passed at `1e-5`. Median peak error was `8.94e-7`. The largest was
`1.937e-6` on a 192,001-sample batch item. The noisy 30 s recording
measured `1.043e-6` through the provider, file pipeline, stream and
upstream tail policy. Eight further comparisons peaked at `5.700e-6`.
The repository's separate seed-1 loud-noise test peaked at `8.315e-6`.

With FP16 weights the five replay outputs were finite and matched the
reference lengths. Peak errors against FP32 ranged from `6.57e-4` to
`8.35e-4` on the noisy recording and reached `4.468e-3` on loud noise.

**Extra draws still include a miss.** All 15 loud-noise draws passed
(seeds 21–35, maximum `8.687e-6` at seed 25). On the noisy recording,
23 of 24 passed (seeds 21–44). Seed 31 improved from `1.246e-5` at
`768bab7` to `1.144e-5` and still exceeded the threshold. All eight
quiet or partly silent cases passed, peaking at `8.94e-7`.

### Independent verification of `97b72d1`

All 95 FP32 comparisons against unmodified ClearerVoice passed the
`1e-5` whole-waveform limit. The maximum was `2.35e-6`, including
`1.9e-6` on the previously failing 30 s recording. Eight additional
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

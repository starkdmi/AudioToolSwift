# Audio model parity in 0.2.1

The [local test instructions](../AGENTS.md#running-models-from-local-weights)
list the weights and environment variables. The tests store small samples of
reference tensors. The measurements below used the complete tensors.

## MossFormer2 SE 48K

Eight four-second clips at 48 kHz covered clean speech, a television soundtrack
and six overlapping windows of speech mixed with the soundtrack at 0 dB.
The reference was ClearerVoice-Studio `6b3774d` on CPU with torch and
torchaudio 2.6.0 and the original FP32 weights. Both sides used the same
samples, disabled normalization and set Kaldi dither to zero. The Swift FP16
column uses the published FP16 checkpoint against that same FP32 reference.

| SNR against PyTorch, dB | Swift FP32 | Swift FP16 |
|---|---:|---:|
| Filterbanks with deltas | 129.8–140.4 | 129.8–140.4 |
| Predicted mask from each implementation's own features | 101.1–114.9 | 48.0–58.7 |
| Complete waveform with upstream's original edge handling on the reference side | 7.5–38.5 | 7.5–38.5 |
| Waveform excluding the first and last 1,920 samples | 109.4–116.1 | 53.7–71.6 |
| Complete waveform with the same overlap on both sides | 109.4–116.1 | 53.7–71.6 |

Each range gives the lowest and highest per-clip ratio of reference energy to
squared error, in dB. A different overlap changes the first and last samples
enough to dominate a whole-clip comparison. The resampler comparisons in the
changelog use different inputs and allow random dither, so their SNR answers a different question.

To isolate reconstruction, first invert the reference mask and spectrum with
`torch.istft`. That reproduced upstream samples exactly on all eight clips.
For the matched comparison, keep that same PyTorch mask. Pad the input on
each side with 1,536 zeros, extend the mask by copying four frames at each
end, and close bins 0 and 1 only in the added frames. Use a symmetric Hamming
window of 1,920 samples, hop 384 and `center=False` for both transforms.
Crop the padding after inversion. These lengths apply to the hop-aligned
fixtures here.

[MossFormer2ParityTests](../Tests/AudioToolMLXIntegrationTests/MossFormer2ParityTests.swift)
uses a one-second synthetic input so no recording needs to ship with the
test. Its full-tensor FP32 scores were 135.3 dB for features, 98.8 dB for
the mask and 98.1 dB for the waveform with matching overlap. The test checks
64 positions per stage, including the endpoints. Separate tests check the
long recording joins, sample counts, final signal and hum rejection. The
final window ends at the last real sample even when upstream leaves silence.

## Kokoro and Misaki

On 30 texts in both US and UK English, MisakiSwift `1.0.5-static.2` matched
Python misaki 0.9.4 on 29 phoneme strings per dialect. In “We have read that
story before” Python stressed “that” and Swift left it unstressed. Both read
the verb in the past tense. The texts included prices, years and decimals.
This is a new evaluation set and cannot establish a before-and-after score
on the earlier corpus.

For the acoustic comparison, both implementations used the Swift phonemes,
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
is within 0.0005 of a half frame.

# Changelog

Notable changes per release. Dates are the tag date; unreleased work sits under
the top heading until it ships.

## 0.2.3 — 2026-12-15

### Changed

- MossFormer2 SE now computes Kaldi filterbanks on the GPU using SwiftAudio
  1.6.3. Each frame has its own FFT so a loud frame cannot leak roundoff
  into a quiet neighbor. This restores GPU processing for the filterbanks
  that moved to the CPU in 0.2.2.

### Fixed

- MossFormer2 SE preserves small negative SiLU outputs and uses PyTorch's
  channel normalization epsilon in both places in each gated FSMN block.
  The [parity results](Docs/audio-parity.md#independent-m4-verification-of-af1d2a2)
  cover the full waveform and additional dither draws that exceeded the
  FP32 tolerance.
- The SwiftPM Metal build script now targets macOS 13.3 explicitly for
  Xcode 27.2, handles build paths with spaces and stages shaders in test
  bundles without breaking incremental signing.

## 0.2.2 — 2026-12-13

### Fixed

- Chatterbox rejects nonempty reference clips shorter than 45 ms with
  `AudioToolError.invalidAudioFormat` after successful decoding. File
  validation runs first, including the mono or stereo requirement.
  Short clips could crash the speaker encoder or produce non-finite
  audio. A rejected clip leaves the previous voice in place.
- Chatterbox now uses the sample standard deviation in CAMPPlus speaker
  pooling, matching PyTorch and improving speaker embeddings on short clips.
- MossFormer2 SE computes Kaldi filterbanks on CPU. With mlx-swift 0.29.1,
  the GPU FFT could leak audio into the first padded frame even with
  dither enabled. A 30 s noisy recording exceeded the FP32 waveform
  limit on the earlier candidate.
- Inputs shorter than one 1,920-sample frame stay silent even when
  `maxDirectDuration` forces chunking.
- Kokoro now gives the decoder the same phase convention as PyTorch at
  DC and Nyquist. Rounding in the FFT could previously shift a phase
  feature by almost a full turn.
- Kokoro splits text on line feeds, including CRLF. Other line separators
  keep words distinct within a pass, including beside silent punctuation.
  Word ranges now select the original text across these separators in
  strings bridged from NSString, including JSON input.

### Changed

- Chatterbox reuses T3 prompt tokens across synthesis calls with the same
  reference audio. Replacing the reference or unloading the model clears them.
- MossFormer2 SE now budgets 3.55 GB for a 20 s FP32 pass after a measured
  peak of 3.41 GB. The 4 s budget remains 1.15 GB.
- The default MossFormer2 SE file loader preserves FP32 samples and input
  gain. Use `PipelineConfiguration(enableFloat16: true, normalizationMode: .automatic)`
  for the previous file behavior.
- The model-backed CI job now requires Kokoro duration and word timing
  checks plus Chatterbox conditioning, vocoder and alignment checks.
- MossFormer2 SE now uses ClearerVoice-Studio's non-centred STFT, predicted
  mask and inverse transform through both edges. Version 0.2.1 added frames
  and suppressed low frequencies there. Its matched-edge measurements used
  a modified reconstruction and overstated agreement with upstream.
- File, batch, provider, background and streaming paths share the 20 s
  threshold and the original 4 s windows on a 3 s grid. Each recording in
  a batch gets its own features and mask before output padding.
- At 22, 25, 28 s and subsequent 3 s intervals, the default decodes the
  missing half-second as if one zero sample were appended. Select
  `tailPolicy: .upstream` for the original silence. Both policies retain
  upstream's zero-fill of incomplete hops in one-pass audio.
- ScaleNorm's default epsilon now matches upstream at `1e-5`.
  [Waveform tests](Docs/audio-parity.md) compare every sample using the
  same Kaldi dither draws as PyTorch through SwiftAudio 1.6.2. CI requires
  the intermediate checks and a maximum FP32 waveform error of `1e-5`
  on its speech and loud-noise fixtures. This limit applies to the
  tested inputs and dither draws.

## 0.2.1 — 2026-12-12

### Tests

- [PyTorch parity tests](Docs/audio-parity.md) cover Kokoro's duration encoder
  and MossFormer2 SE's features, mask and waveform. The model-backed CI job
  also checks the end of long recordings through the standalone, batch and
  streaming paths with the FP32 SE checkpoint.

### Fixed

- **Kokoro English speech** now includes decimals and currency amounts such
  as `7.5`, `$45.99` and `£8.50`, and reads `2024` as “twenty twenty-four”.
  MisakiSwift `1.0.5-static.2` also uses nearby words to distinguish “I read
  it yesterday” from “I will read it”.

- **MossFormer2 SE 48K** now keeps the end of long recordings in the standalone
  and batch pipelines. A 22 s input used to end in 24,000 zeros. The last
  4 s window now ends at the last input sample and keeps its right edge.
  This avoids a step to silence inside the window and a separate pass for
  the last half second.

- **MossFormer2 SE 48K and MossFormer2 SS** rotated the wrong feature pairs in
  their rotary position embedding. The PyTorch originals use
  `rotary_embedding_torch`, which rotates adjacent pairs `(x0, x1), (x2, x3), …`;
  the ports built `RoPE` with `traditional: false`, which pairs `x[i]` with
  `x[i + d/2]`. Either layout encodes relative position, so the output stayed
  plausible, but it was not the one the checkpoints were trained with. Both
  models now pass `traditional: true`.

  Against PyTorch with the same weights and input, SE's predicted mask moves
  from 16 dB to 119 dB SNR and SS's separated output from 30 dB to 128 dB, which
  is float32 round-off. Checkpoints and API are unchanged. Output audio changes
  by roughly 30–35 dB below the signal.

- **Kokoro, TTS and the benchmark targets did not compile on a fresh resolve.**
  `MLXUtilsLibrary` was declared `from: "0.0.6"`, and 0.0.7 removed the
  `BenchmarkTimer` that `KokoroTTS` calls. `Package.resolved` kept this
  repository on 0.0.6, so nothing here noticed; a package depending on this one
  resolves for itself and got 0.0.7. The requirement is now `exact: "0.0.6"`.

- **Kokoro's learned upsampling was one frame late.** `AdainResBlk1d` doubles
  the length of its residual path with a depthwise transposed convolution that
  the reference declares with `output_padding=1`. The port ran it without the
  output padding, which stops one frame short, and made up the length with a
  zero in front. Every frame of the residual path was therefore one frame later
  than the reference's, against a shortcut that was in the right place; the
  first frame was zero and the real last frame was never computed. The block
  upsamples in the F0 and energy predictors and in the decoder, so the pitch
  contour moved with it as well as the waveform. The layer now runs with the
  output padding and no pad, and is tested against the transposed convolution
  written out as a sum.

  Against PyTorch (`kokoro` 0.9.4) on ten sentences with the same phonemes,
  voice and speed, the predicted F0 curve was off by a median 1.8 Hz and by up
  to 217 Hz; it is now within 0.007 Hz at the median and 1.0 Hz at worst. The
  log-mel distance of the audio falls from 4.4 dB to 0.7 dB, where two PyTorch
  runs with different noise are 0.4 dB apart. PyTorch with its own pools given
  the old layout reproduces the old port to the same 1 Hz, so the layout was
  the whole difference. Checkpoints and API are unchanged; synthesized audio
  changes.

- **Chatterbox trimmed less silence from the end of a reference clip than
  `librosa.effects.trim` does.** The reference voice encoder trims every clip
  before taking its mel spectrogram, and librosa ends the kept audio one hop
  past the last frame above the threshold, at `(last + 1) * 512`. The port
  ended it one frame length past that frame's start, at `last * 512 + 2048`,
  which keeps 1536 samples more: 96 ms at the encoder's 16 kHz, on every clip
  whose end is trimmed at all. The start was already the same.

  Against librosa 0.11.0 the kept range is now identical on 22 test signals, 14
  of which have an end to trim. The speaker embedding moves little: for 11 of
  those 14 it is unchanged to six decimals, because the encoder averages fixed
  windows that 96 ms rarely changes, and the cosine between old and new is
  0.9994 for a 17.5 s clip and 0.980 for a 3 s one.

- **Chatterbox's silence trim measured the two ends of a clip louder than
  librosa does.** The frames it measures are 2048 samples centred every 512, so
  the first and last reach half a frame past the clip. librosa fills that half
  with zeros. The port reflected the clip into it, which reads a frame of steady
  sound up to 3 dB louder, so a quiet start or end within 3 dB under the
  threshold was kept where librosa trims it, and the speaker embedding was
  computed from that extra audio. The port pads with zeros now.

  Tests hold the trim to what librosa 0.11.0 keeps of signals with such an edge
  at either end: with a tone 18.5 dB under the loudest frame in the first or
  last 1024 samples, the port kept the edge and everything up to it, and now
  starts or ends at the main tone as librosa does.

- **`AudioEngine.loadAudio` returned half of some files.** It read through
  SwiftAudio's `loadMonoBuffer`, which in 1.5.0 decides whether its buffer is
  already mono by comparing the sample count with `Int(duration * sampleRate)`.
  In `Double` that product lands below the count for about 8% of lengths at
  22.05, 24, 44.1 and 48 kHz and 1% at 8, 16 and 32 kHz; for those the buffer
  was taken for interleaved stereo and adjacent frames were averaged in pairs,
  so the caller got half the audio at the unchanged rate. A whole number of
  seconds never showed it. `loadAudio` now reads through `loadBuffer`, which
  returns the same single channel without that step.

- **Chatterbox's S3Gen was conditioned through two resamplers, neither of them
  the reference's.** `S3Gen.embed_ref` in PyTorch Chatterbox brings its 24 kHz
  reference clip to 16 kHz with `torchaudio.transforms.Resample` at its
  defaults, and takes both the speaker embedding and the prompt speech tokens
  from that one signal. The port's comments said the reference used scipy
  there. It resampled once with scipy's default filter for the speaker encoder
  and again with `kaiser_best` for the tokenizer, so the two were computed from
  different audio and neither from what the reference computes them from. Both
  now come from `S3Token2Mel.referenceSignals`, which resamples as torchaudio
  does, through SwiftAudio's `resampleTorchaudio`, and is tested against stored
  output of torchaudio 2.6.0.

  On five speech clips the speaker encoder's input was 36 to 52 dB from the
  signal the reference uses and the tokenizer's 26 to 44 dB. On seven clips
  brought to 24 kHz first, so that both sides start from the same samples,
  81.5% of S3Gen's prompt tokens were the ones PyTorch Chatterbox computes; now
  all 1,612 are. Checkpoints and API are unchanged.

- **Chatterbox prepared a reference clip with another resampler than the
  reference's, and in another order.** `prepare_conditionals` in PyTorch
  Chatterbox loads the clip at 24 kHz with librosa and resamples that 24 kHz
  signal to 16 kHz, again with librosa, for the voice encoder and for T3's
  prompt tokens. The port converted the file to each rate on its own, with
  `kaiser_best`. For a file above 24 kHz that mostly cost T3 its tokens. For a
  16 kHz or 8 kHz file it reached everything: the first step is then an
  upsampling, the two filters leave different audio just under the file's own
  band edge, and S3Gen reads that band.

  Both steps now go through the filter SwiftAudio designs to soxr's HQ
  specification, soxr being what librosa resamples with by default, in the
  reference's order. `conditioningSignals` is that step, and is tested against
  stored output of librosa 0.11.0.

  With this, the S3Gen resampler above and the pooling fix below, against
  PyTorch Chatterbox on seven speech clips recorded at 8 to 48 kHz, each side
  given the same file:

  | Against PyTorch Chatterbox | Before | Now |
  | --- | --- | --- |
  | S3Gen prompt tokens identical | 79.7% | 99.9%, 2 of 1,612 differ |
  | T3 prompt tokens identical | 82.4% | 98.9%, 12 of 1,050 differ |
  | S3Gen speaker embedding, cosine, worst clip | 0.954 | 0.99999 |
  | Voice encoder embedding, cosine, worst clip | 0.998 | 0.99998 |

  PyTorch's side is its own `embed_ref`, tokenizer and speaker encoders with
  the published weights, on the CPU. The tokens that still differ come from the
  filter, which follows soxr's specification and is not soxr's code. Only
  conditioning was compared: what follows it samples, and was not held to
  PyTorch. Checkpoints and API are unchanged; synthesized audio changes.

  `ChatterboxConditioningParityTests` keeps two of the repository's fixtures to
  PyTorch's values with the model loaded: a 3 s clip at 24 kHz and a 17.5 s
  clip at 16 kHz, on which no token differs and the embeddings are within
  0.99998 cosine.

- **Chatterbox's S3Gen speaker embedding was off for reference clips shorter
  than ten seconds.** The speaker encoder, CAMPPlus, adds to every frame the
  average of the 100-frame window the frame falls in. PyTorch takes that
  average with `avg_pool1d(ceil_mode=True)`, which averages the last window
  over the frames it holds. The port padded the last window with zeros and
  averaged over all 100, so the end of the clip was described by an average
  scaled down by however empty that window was: by half for a 3 s clip, and to
  an eighth for one of 6 s. A clip of ten seconds or more is cut to ten, where
  the window is one frame short of full, which is how it went unseen.

  Against PyTorch Chatterbox's embedding for the same 24 kHz audio, the cosine
  was 0.966 for a 3 s clip, 0.998 for 6.25 s and 0.996 for 8.25 s. It is 0.99999
  for all three now, and stays there for clips cut to 10 s. Checkpoints and API
  are unchanged; synthesized audio changes for the shorter clips.

- **Chatterbox's vocoder applied the wrong slope in front of its output layer.**
  The vocoder ends in a leaky ReLU and the convolution that produces magnitude
  and phase. PyTorch Chatterbox calls that last activation with its default
  slope, 0.01; the three upsampling stages before it use 0.1, and the port used
  0.1 for all four. Negative values reached the output layer ten times too
  large.

  Given PyTorch's own mel and excitation for eight utterances, the port's
  waveform was 33 to 38 dB from PyTorch's and is 53 to 60 dB from it now. That
  is what the fp16 checkpoint allows: PyTorch with its vocoder's weights
  rounded to 16 bits is 54 to 61 dB from its own output. Checkpoints and API
  are unchanged; synthesized audio changes, by about 35 dB below the signal.

  The slope is tested in closed form on a vocoder whose convolutions are
  silenced. With the model loaded, `ChatterboxVocoderParityTests` holds the
  vocoder to PyTorch's samples for a generated mel and excitation.

- **Chatterbox cut off the end of texts that take longer to say than its
  length cap allows.** T3's sampling loop ends an utterance once it has 2.5
  speech tokens for each text token, 2 outside English. That stops a model
  that has run past its text. But a count, a list or a few short sentences with
  pauses between them take longer than that, and they lost their last words:
  "First, open the box. Then, take out the manual, the charger, and the cable."
  ended before its last words on eight seeds of eight.

  The loop now reads where in the text the model is, from the three attention
  heads PyTorch Chatterbox reads for the check in its own loop
  (`AlignmentStreamAnalyzer`) and by that check's rules. If the model reached
  the end of the text early enough for its last three tokens to have had their
  share of the cap, the utterance ends at the cap as before. If not, the cap is
  held until one of those three tokens has gathered five frames' worth of
  attention since the text ended, which is where the reference calls an
  utterance over, and the utterance ends then. That is 200 ms when the
  attention is all on one token and longer when it is spread. The loop's token
  limit is unchanged and bounds an utterance whose attention never gets there.

  On 104 seeded utterances of 17 English texts, from one word to 28, transcribed
  with Whisper `small.en`:

  | | Before | Now |
  | --- | --- | --- |
  | Transcribed word for word | 80 | 98 |
  | End of the text missing | 18 | 0 |
  | A word added after the text | 1 | 1 |
  | "Hi." heard as another word | 5 | 5 |

  80 of the 104 are token for token what the loop sampled before; the cap is
  held for the other 24. Ending each utterance where PyTorch's check would end
  it, with no cap at all, was tried on the same utterances and did worse: 92 of
  104 word for word, with words added to seven.

  The reading itself is held to PyTorch's. Given the speech tokens PyTorch
  Chatterbox 0.1.7 sampled for 68 utterances, the port is on the same text
  token at 7,230 of 7,232 steps and calls the text complete at the same step
  in all 68. Its sum of the attention on the end of the text is within 0.0014
  of PyTorch's, and passes the reference's 5 at the same step in 67 of them and
  a step earlier in one, where PyTorch's stood at 4.99998. Reading costs half
  a percent: 51.7 ms for a speech token became 52.0 on an M1 Pro.

  Only English was listened to and transcribed. Spanish, German, French and
  Italian, with their cap of 2, were sampled and read but not heard. Of 32
  utterances of 16 texts the old cap would have ended 17: 16 with the attention
  still short of the end of the text, as far back as token 27 of 49, and one
  three frames after reaching it. Held, all 17 went on to the end of the text
  and stopped 14 to 65 speech tokens after the cap, none at the token limit.

  Checkpoints and API are unchanged; synthesized audio changes for the
  utterances the cap is held for. The tracker's rules are tested on the
  attention PyTorch's check kept for an utterance, the cap on utterances played
  to it, and the reading of a head against that head's own queries and keys.
  With the model loaded, `ChatterboxAlignmentParityTests` puts an utterance
  PyTorch sampled through T3 and expects PyTorch's text position at its steps,
  all but one in fifty.

- **FRCRN and MossFormer2 SE 48K could end in silence.** Both run 4 s chunks
  every 3 s and keep the middle of each, discarding 0.5 s at either edge. The
  loop that feeds them stopped once a chunk would start within 1 s of the end
  of the input, but the chunk before it stops contributing 0.5 s after that
  start. An input whose length left between 0.5 s and 1 s after the last 3 s
  stride - one length in six - therefore came back with zeros from there to
  the end, up to 0.5 s of them, from `process`, from `processWithBackground`
  and from the streamed output, which was short by as much. MossFormer2 SE is
  affected above 4 s, where it starts chunking, and FRCRN at every length; an
  FRCRN input shorter than 1 s was not processed at all, so `process` returned
  silence and the stream nothing. `MLXOverlap`'s discard-edges helpers used the
  same rule after their first chunk.

  The rule is now one function, `ChunkingConfig.discardEdgesNeedsChunk`, and
  chunks continue until the kept ranges reach the end. With the models
  themselves, 3.75 s through FRCRN and 6.75 s through MossFormer2 SE ended in
  0.25 s of zeros and now end in audio, and 0.5 s through FRCRN is no longer
  silence. Every other length gets the chunks it got before.

- **MossFormer2 SE closed its transformer blocks with a LayerNorm epsilon of
  1e-8.** ClearerVoice-Studio declares that layer as
  `nn.LayerNorm(d_model, eps=1e-6)` in both `MossFormerM` and `MossFormerM2`,
  and the port now has the same. The epsilon is added to a frame's variance
  across channels, which in practice is far larger than either value: with the
  same input and the same dither the output moves by 143 dB below the signal,
  on a noisy clip and on clean speech alike. The value was read from the
  reference's source. Against the reference's own output, from PyTorch with the
  same checkpoint and no dither on either side, the port is as far with one
  epsilon as with the other, to 0.01 dB, on ten inputs of 4 to 20 s.

- **MossFormer2 SE 48K ended a pass in zeros, and too loud just before them.**
  The model masks an STFT that is not centred and takes whole frames only. An
  input that does not end where a frame does lost what came after its last
  whole frame, up to 383 samples: 6.75 s came back with 288 zeros at its end,
  in the enhanced audio and in the background alike. And the last hop of any
  input lay under a single frame, where the inverse divides by the edge of one
  Hamming window, 0.08. On 4 s of a television soundtrack the last 8 ms of the
  output stood at -13.9 dB, 11 dB above the 8 ms before them.

  The STFT is now taken of the input with zeros after it, far enough for a
  frame to start at every hop up to the last sample, and the frames the model
  has no mask for take the mask of its last frame. The model is given the same
  input as before. Every length ends in audio, and the samples before the
  added frames are the ones there were, to 2.4e-7.
  ClearerVoice-Studio ends a pass the way the port did, so the last 32 to
  40 ms are where the two now differ. The provider's chunked path still
  discards the edges of its windows. The standalone and batch SE pipelines
  now retain the final edge as described above. The levels were measured
  without dither.

- **MossFormer2 SE 48K began its output too loud.** The first hop of an input
  lies under a single frame as the last one did, and is divided by the same
  edge of one window. On 4 s of a television soundtrack the first 8 ms of the
  output stood at -14.0 dB where it settles at -35.4 dB, and the background
  that `processWithBackground` returns began at -7.0 dB, 5 dB above the input
  itself.

  The STFT is now taken with zeros in front of the input as well, for four
  frames more, and those frames take the mask of the first frame the model
  saw. That took the first 8 ms of the clip to -24.7 dB; the next entry is
  about the rest. Only the first 32 ms change. This is the one place where
  chunked output changes too, with a 4 s limit and past 20 s, because the
  first chunk keeps its start. ClearerVoice-Studio begins a pass the way the
  port did. The levels were measured without dither.

- **MossFormer2 SE 48K let a hum through as a thump where its output begins
  and ends.** A recording with mains hum in it rarely begins or ends where the
  hum crosses zero, so against the zeros that now surround the input it begins
  and ends at a step. Where there is no speech the model leaves its two lowest
  bins open: on a soundtrack with a 50 Hz hum its mask is 0 at 50 and 75 Hz,
  and 0.92 and 0.66 at 0 and 25 Hz. A step is mostly in those two bins, and it
  came through over the first and the last 8 ms. With a voice over the same
  soundtrack the model closes those bins itself, and there is nothing to hear.

  The frames added around the input now pass nothing in their two lowest bins.
  The frames the model predicted a mask for are untouched, so the output is
  the same from 32 ms in to the last frame the model saw. On 4 s of that
  soundtrack the first 8 ms are at -47.7 dB and come up to the level the
  output settles at, -35.4 dB, over 24 ms, and the last 8 ms are at -40.2 dB.
  The peaks at the two ends fall from 0.075 and 0.055 to 0.009 and 0.021;
  ClearerVoice-Studio's output has 0.255 and 0.426 there. The background that
  `processWithBackground` returns keeps the step, as the input has it: it
  begins at -12.1 dB where the input begins at -12.2 dB. Measured without
  dither.

- **Kokoro's text encoder applied the exact GELU.** The encoder is an ALBERT
  that the reference builds from `transformers.AlbertConfig` without naming an
  activation, and that configuration's default is `gelu_new`: GELU by its tanh
  approximation. The port applied the exact function, which is up to 4.7e-4
  away from it. Twelve layers on, the encoder's output was off by up to 8.4e-3,
  and the durations, the pitch and the energy predicted from it were off with
  it. The port now applies the approximation.

  Against PyTorch (`kokoro` 0.9.4) on ten sentences with the same phonemes and
  voice, the encoder's output is within 2.0e-5 where it was 8.4e-3 away, and
  the duration encoder's within 5.5e-5 where it was 2.1e-2. A token's duration
  before rounding is within 4.4e-5 frames where it was up to 0.011 off, which
  is what now and then rounded to another frame count; on these ten sentences
  every duration was already equal. The predicted F0 is within 0.002 Hz where
  it was up to 1.0 Hz off. The log-mel distance of the audio falls from 0.68 dB
  to 0.61 dB, where two PyTorch runs with different noise are 0.41 dB apart.

  The LSTM's Metal kernel was measured on the way, since the difference first
  showed after it: with the kernel and with plain operations every stage is the
  same distance from PyTorch. Checkpoints and API are unchanged; synthesized
  audio changes slightly.

- **Kokoro's vocoder padded its last layer with a zero.** The reference
  lengthens the last upsampled layer by one frame with
  `ReflectionPad1d((1, 0))`, which puts the second frame in front of the first.
  The port's layer of that name put a zero there. It now reflects, on either
  side and by any amount a reflection allows. On ten sentences the audio moves
  by 59 to 63 dB below the signal, and its log-mel distance to PyTorch's stays
  at 0.61 dB.

- **Kokoro's harmonic source began an utterance on the wrong phase.** `SineGen`
  averages the pitch over each 300-sample frame, sums the frames into a phase
  and brings the phase back to the sample rate by linear interpolation. The
  first 150 samples lie before the centre of the first frame, and PyTorch holds
  the first value there. The port reached for the frame before the first,
  which is the last one, so for 6 ms every harmonic ran from the phase the
  utterance ends on back to the first. Those samples are multiplied by the
  voiced flag, so it took an utterance that opens voiced to hear it: ten test
  sentences, which all open unvoiced, come out the same sample for sample.
  The first value is now held, and the sines are tested against those of
  `kokoro` 0.9.4 on a rising pitch.

  The random phase each overtone starts from is drawn uniformly over a cycle,
  as the reference draws it, where it was drawn from a normal distribution.
  Neither draw reaches the output, here or in the reference: it is added to
  the first sample of the pitch, and the frame average reads samples 149 and
  150 of each frame.

- **Kokoro refused a text of more than 510 phonemes.** The model reads 510
  phonemes in one pass, some 27 s of speech, and `generateAudio` threw
  `tooManyTokens` past that. The reference pipeline speaks a text line by line,
  and a line that is too long it ends early: after the last sentence end that
  leaves what follows short enough, or failing that after the last colon or
  semicolon, or the last comma or dash. The port now cuts by the same rules and
  returns the pieces as one stretch of audio, in order, with nothing put
  between them and the tokens' timestamps counted from its start. A token's
  `tokenRange` is its range in the text that was given, in whatever line it
  is; the G2P processor counts it from the start of the line it was handed.

  The cutting is held to `KPipeline.en_tokenize` of `kokoro` 0.9.4 on six
  generated streams of up to 900 tokens, and makes the same chunks of every
  one. On a text of four paragraphs and 3,416 characters the reference
  pipeline and the port both make eight pieces, which end on the same words.
  Six have the same phonemes, and in the other two the phonemizers differ on a
  word. PyTorch, given the port's phonemes, returns audio of the same length
  for every piece: 188.7 s in all. Ten single sentences come out the same
  sample for sample as before.

  Three things follow the reference that did not. A line break starts a new
  piece at any length, where a short text of several lines used to be one.
  Whitespace between two words is one space to the model however much there
  was, and none at either end, where every space used to be a token. An empty
  text returns no audio. A piece is spoken in one pass as before, so the
  memory a long text needs is that of its longest piece: 3.9 GB here for
  pieces of 500 phonemes, where one such piece alone takes 3.6 to 3.8 GB. A
  text whose G2P processor returns no tokens to cut by is not cut, and still
  throws.

### Changed

- **MossFormer2 SE 48K enhances up to 20 s in one pass.** ClearerVoice-Studio
  decodes an input whole up to 20 s and in 4 s windows past that. The provider
  worked in 4 s chunks from 4 s, so an input between the two was not enhanced
  the way the reference enhances it. The model attends over everything it is
  given, and the two ways do not return the same samples: on clean speech they
  are 35 dB apart, and on a television soundtrack, which the model takes down
  by 20 dB, the difference is as large as the output.

  `MossFormer2SE48KProvider` and `MLXProviders.mossformer2SE48K` take the limit
  as `maxDirectDuration`, 20 s unless given. `process`,
  `processWithBackground` and `processStream` follow it alike, so a stream of
  an input up to 20 s is now one buffer. Past 20 s nothing changes.

  One pass is faster and holds more memory. On an M1 Pro with the fp32
  checkpoint a 10 s input runs at 35x realtime in 1.44 GB where chunks ran at
  19x in 0.75 GB, and a 20 s input at 45x in 2.48 GB against 21x in 0.74 GB.
  `maxDirectDuration: 4` gives the old behaviour back, with the memory of one
  chunk at every length. The provider's `estimatedMemoryBytes`, which the
  engine admits models against, follows the limit: 3.0 GB at 20 s where it is
  1.15 GB at 4 s.

  How well speech comes through was the same where it was measured. A studio
  sentence mixed with pink noise and with that soundtrack at 0 and 10 dB, 10 s
  and 20 s long, scores within 0.03 dB either way in seven of the eight
  mixtures, by scale-invariant SDR against the sentence between 100 Hz and
  8 kHz. One pass is 0.4 dB ahead in the eighth, whose last chunk is one second
  of input in front of three of padding.

  SwiftAudio 1.6.1 applies Kaldi's pre-emphasis to the first sample of every
  filterbank frame. With the same checkpoint and dither disabled on both sides,
  one pass measures 107.5 to 116.3 dB SNR against ClearerVoice-Studio on clean
  speech, a soundtrack and speech mixed with that soundtrack. This comparison
  excludes the edges where the port completes the overlap as described above.

- **Resampling is band-limited by default.** `ResamplingQuality` gains
  `.kaiserBest`, resampy's `kaiser_best` design in SwiftAudio's polyphase
  engine, and it replaces `.balanced` as the default of
  `AudioProcessor.preferredResamplingQuality` and of
  `AudioBuffer.resampled(to:)`.

  `.balanced` is Catmull-Rom interpolation, which has no filter. Converting
  48 kHz audio for a 16 kHz model was a decimation by three: everything between
  8 and 24 kHz landed in the band at the level it had. Converting a 16 kHz
  result back up rolled off the top of the band, 2.9 dB at 6.4 kHz, and left
  images above 8 kHz, 8 dB below a tone at that frequency. `.kaiserBest` removes
  what the lower of the two rates cannot hold, in either direction: aliases and
  images measure 128 dB down or more, the response is flat to 0.85 of the lower
  Nyquist frequency, and no delay is added. It takes about 20 ms for 30 s of
  audio on an M1 Pro, a tenth of what `.high` takes.

  This changes the input of every provider that declares no preference - the
  FluidAudio providers, the CoreML enhancer and Apple Speech, all at 16 kHz -
  whenever the caller's audio is at another rate, and the output of every
  engine call that returns audio at the caller's rate. A provider that declares
  a quality is unaffected, and `.balanced` is still there by name.

  Measured on the models as well, as the SNR of a model's output against its
  output for the same clip resampled by a reference resampler. MossFormerGAN on
  six clips, against soxr HQ, which is what librosa resamples with: 6-27 dB
  before, 18-36 dB now, 9 to 19 dB closer on every clip. Against torchaudio's
  default it lands between 9 dB further and 6 dB closer, and the two references
  are themselves 7-33 dB apart at the model's output. Silero VAD returns the
  same speech segments on all six clips. Parakeet's transcripts are word for
  word the same on four clips of clean speech and differ on two hard ones -
  speech over music, and two speakers at 8 kHz - where the two references
  disagree with each other as well. A 16 kHz enhancer's output returned to a
  48 kHz caller carried images above 8 kHz 34 dB below the signal; they are now
  151 dB below.

  A new case is a source break for code that switches over `ResamplingQuality`
  exhaustively.

- **`.auto` is band-limited in both directions, and `loadAudio` resamples with
  it.** `ResamplingQuality.auto` copied what SwiftAudio's `AudioLoader` did by
  default: Catmull-Rom interpolation when upsampling, AVAudioConverter's
  `Normal` algorithm when downsampling. `Normal` from 48 to 16 kHz measures
  1.4 dB down at 6.4 kHz and 6 dB down at 7.2 kHz, inside the band it is there
  to keep, and returns 8.4 kHz at 7.6 kHz only 25 dB down; Catmull-Rom is
  described above. `.auto` is now the filter of `.kaiserBest` whichever way the
  rate moves.

  Demucs declares `.auto`, so its input changes when the caller's audio is at
  another rate, and so does the audio the FluidAudio speaker-embedding and
  Sortformer identification paths resample for themselves. MossFormer2 SE 48K
  and FRCRN declared it as well and are measured with it here; an entry below
  moves them to the resampler of their own pipeline.

  Measured on the models the same way as the default. MossFormer2 SE 48K on
  four clips moves from 30-36 dB to 39-70 dB against soxr-fed output and is 5
  to 22 dB closer to torchaudio-fed output. Demucs vocals on four clips is 1 to
  12 dB closer to soxr-fed output on three and within 1.5 dB on one that was
  already at 78 dB, and 0 to 9 dB closer to torchaudio-fed output. FRCRN on six
  clips is 1 to 7 dB closer to soxr-fed output and 1 to 11 dB further from
  torchaudio-fed output: the `Normal` converter it used to be fed by rolls off
  early, as torchaudio's default does. FRCRN's own pipeline,
  ClearerVoice-Studio, resamples with librosa 0.10's default, which is soxr HQ,
  so the first figure is the one that applies to it.

  `AudioEngine.loadAudio(from:targetSampleRate:)` no longer resamples inside the
  loader. It decodes at the file's rate and converts with `.auto`, so loading a
  file at a rate gives the same samples as loading it and calling
  `resampled(to:quality: .auto)`. That also takes a defect of SwiftAudio 1.5.0's
  downsampling out of this path: its converter was handed the file again when it
  asked for look-ahead past the end, so the opening of a file leaked into its
  last samples.

  `AudioLoaderParityTests`, which held `.auto` to the loader's output, is
  removed with the reason for it. `audio-tool`, `audio-tool-bench` and the
  vendored MossFormer2 SE pipeline read files through the loader's own
  resampler, which the SwiftAudio requirement below changes in the same way.

- **SwiftAudio 1.6.1 is required**, up from 1.5.0, still as an exact version.
  `AudioBuffer.resampled(to:)` and `AudioEngine.loadAudio` now round fractional
  output frame counts up. For example, 48,001 frames at 48 kHz become 16,001
  frames at 16 kHz, one more than before. Inverse STFT now computes normalization
  from the current window and releases it after each call, so processing clips
  of different lengths no longer retains a buffer per length.

  A file with more than one channel is now mixed down to the mean of its
  channels. 1.5.0 returned the first channel and dropped the rest, so
  `AudioEngine.loadAudio`, `audio-tool` and `audio-tool-bench` read only the
  left channel of a stereo file.

  The loader's default resampler is now the `kaiser_best` filter in both
  directions, the one `.auto` uses here. It was Catmull-Rom interpolation
  upward and AVAudioConverter's `Normal` algorithm downward, with the
  converter reading the start of the file as what follows its end. That is the
  resampler behind `audio-tool`, `audio-tool-bench` and the vendored
  MossFormer2 SE pipeline when a file is not at the model's rate, so the
  command-line tools now feed a model what the engine has fed it since the
  entry above. `AudioEngine.loadAudio` does not use it.

- **MossFormer2 SE 48K, FRCRN and MossFormerGAN are fed through the resampler
  their own pipeline uses.** All three come from ClearerVoice-Studio, which
  converts every input with `librosa.resample` at its default: soxr's HQ preset
  in the librosa it pins. The table in `ResamplingQuality` gave
  `scipy.signal.resample` for MossFormer2 SE and no resampler for FRCRN; the
  released pipeline uses neither. MossFormerGAN declared nothing and took the
  default.

  `ResamplingQuality` gains `.soxrHQSpecification` for this, and the three
  providers declare it. It is a Kaiser-windowed sinc built from the passband,
  stopband and precision soxr publishes for HQ - SwiftAudio's
  `ResamplerDesign.soxrHQSpecification`, not soxr's code - so it approximates
  soxr: 54 to 89 dB from it over whole speech clips, where `.kaiserBest` is 37
  to 44 dB at the median. It is flat to 0.90 of the lower Nyquist frequency,
  where `.kaiserBest` is 2.2 dB down, and takes about 40 ms for 30 s of audio,
  twice as long.

  Measured as the SNR of a model's output against its output for the same clip
  resampled by soxr HQ itself:

  | | `.kaiserBest`, before | `.soxrHQSpecification`, now | `.high` |
  |---|---|---|---|
  | FRCRN, six clips | 16-36 dB | 50-74 dB | 13-35 dB |
  | MossFormerGAN, six clips | 18-36 dB | 50-63 dB | 9-34 dB |
  | MossFormer2 SE 48K, four clips | 39-72 dB | 61-75 dB | 41-67 dB |

  The new filter was closest in fifteen of the sixteen cases. A later check
  on 0.2.1 found that the overlapping SNR ranges in this experiment had
  obscured a difference. On two MossFormer2 SE clips, SNR against soxr HQ
  was 9.8 and 11.3 dB lower than for repeated inference on identical inputs.

  `audio-tool` follows: its `frcrn`, `frcrn-bg`, `se48k`, `se48k-bg` and
  `streaming_verify` modes read a file at its own rate and convert with the
  resampler the provider declares, as `AudioEngine` does, where they used to let
  SwiftAudio's loader convert with its default. Its other modes still read at
  the model's rate with the loader.

  Not changed: audio returned at the caller's rate still goes back through the
  default, where ClearerVoice-Studio uses librosa again. MossFormer2 SR and SS,
  from the same project, keep `.high`, and Demucs keeps `.auto`; none of those
  was measured with another resampler.

  A new case is a source break for code that switches over `ResamplingQuality`
  exhaustively.

- **`mlx-swift` is a range, not one minor.** Held to 0.29.x, this package could
  not be resolved next to anything that needs a newer MLX. It now accepts
  `0.29.1 ..< 0.32.0`, with `mlx-swift-lm` at `2.29.3 ..< 3.0.0` and
  `swift-transformers` at `1.1.6 ..< 1.3.0`. The three move together, because
  each `mlx-swift-lm` 2.x release pins a single `mlx-swift` minor. Built at
  0.29.1, 0.30.6 and 0.31.6; `Package.resolved` is unchanged, so this repository
  still builds and tests on 0.29.1.

  Resolving past 0.29 has two consequences for a consumer. `mlx-swift` 0.30 and
  later require macOS 14 and iOS 17, which this package's own floor already
  exceeds. And `mlx-swift` 0.31.6 ships a build plug-in that `xcodebuild` refuses
  to run until it is trusted. `mlx-swift` 0.32 and later need `mlx-swift-lm` 3.x,
  which `TranslateGemmaProvider` has not been ported to.

## 0.2.0 — 2026-11-19

### Added

- **Voice Isolator**, the [Inworld](https://huggingface.co/inworld/voice-isolator)
  48 kHz speech isolation model, through the
  [VoiceIsolatorMLX](https://github.com/starkdmi/VoiceIsolatorMLX) package — the
  first model here that comes from a dependency rather than from
  `Sources/Models/`. Two separately trained checkpoints, both pinned and
  hash-verified like every other repository this package fetches:
  - `VoiceIsolator48KProvider`, non-causal, 8-second context.
  - `VoiceIsolatorRealtime48KProvider`, causal, 0/20/40 ms look-ahead. Its
    `stream(_:)` is the first in this package that carries model state across
    input buffers rather than calling `process` once per chunk, and
    `latencySamples()` reports the algorithmic latency a playout buffer has to
    absorb. Each call gets a session of its own, so concurrent streams on one
    provider stay independent.
- Both providers add `isolate(_:)` beside `process(_:)`. `process` validates its
  48 kHz input as every provider does; `isolate` accepts any rate and lets the
  library resample in and out with torchaudio's `kaiser_best` filter, which is
  what the port was validated against and what avoids feeding the model the
  spectral images an interpolating upsample leaves behind.
- `AudioEngine.enhanceStream(_:model:)`, a live stream through a registered
  enhancer that holds a residency lease for its whole life, so the engine's LRU
  eviction can no longer unload a model mid-stream. The lease is released on
  every exit: the input ending, an error, cancellation, or a dropped stream.
  Buffers must arrive at the enhancer's rate; channels are adapted per buffer.
- `EnhancementModel.voiceIsolator` and `.voiceIsolatorRealtime`, so both register
  with `AudioEngine`; `MLXProviders` factory methods; `audio-tool` subcommands
  `voiceisolate`, `voiceisolate-bg` and `voiceisolate-rt`; four
  `audio-tool-bench` cases.

Both default to **fp16**, which no other model here does: it is the precision the
port computes in and was measured against the PyTorch reference at.

### Changed

- **Source-breaking:** `EnhancementModel` has two new cases. A `switch` over it
  outside this package that lists every case and has no `default` stops
  compiling. SwiftPM resolves `from: "0.1.0"` to anything below 1.0.0, so this
  reaches existing dependents on their next `swift package update` rather than
  only when they opt in.

## 0.1.0 — 2026-08-17

First public release. Everything below describes the state at the tag rather
than a diff against a predecessor, except where it names something that changed
during the release preparation and would surprise a reader of an earlier clone.

### Models

- Speech enhancement: MossFormer2 SE (16 kHz and 48 kHz) and FRCRN over MLX,
  MossFormerGAN over Core ML.
- Speaker separation: MossFormer2 SS, 2-speaker/16 kHz, 3-speaker/8 kHz and the
  WHAMR-trained 2-speaker/8 kHz.
- Super-resolution: MossFormer2 SR, 16 kHz to 48 kHz.
- Source separation: Demucs (vocals or four stems) and USS ResUNet30, the latter
  targetable at any 527-dimension AudioSet class vector.
- Text to speech: Kokoro and Chatterbox over MLX, plus AVSpeechSynthesizer.
- Transcription, VAD and diarization through FluidAudio, and Apple
  SpeechAnalyzer on 26+.
- Translation: Apple's Translation framework and TranslateGemma over MLX.

Weights are fetched from Hugging Face on first use and never committed. Every
repository this package manages is pinned to a commit and verified by SHA-256;
the FluidAudio-managed models are the documented exception.

### Packaging

- Every product is consumable as a versioned SwiftPM dependency. This did not
  hold until shortly before the tag: `-warnings-as-errors` was applied through
  `.unsafeFlags`, and two dependencies were pinned by revision. Both bar a
  package from being depended on by version, and neither shows up in this
  package's own build - only in a consumer's resolution.
  - `-warnings-as-errors` is now opt-in through `AUDIOTOOL_STRICT_WARNINGS=1`,
    which CI sets.
  - FluidAudio moved from a revision pin to upstream 0.15.5. The pin predated
    any release carrying the mel-context chunk-boundary fix; releases from 0.10
    on carry it.
  - MisakiSwift moved from a revision pin to the fork tag `1.0.5-static.1`,
    naming the same commit. The fork exists only to drop `type: .dynamic` from
    the manifest; upstream 1.0.5 and 1.0.6 both still declare it.
  - `Scripts/check-publishable.sh` fails the build if either property returns.

### CI

- A third job runs real models: the FluidAudio suites (84 tests - VAD,
  transcription including the chunk-boundary regression, diarization, Sortformer,
  streaming) against weights it downloads and caches, plus an end-to-end CLI run
  of FRCRN over a tracked fixture. Nothing before it loaded a checkpoint, and
  three `SortformerComparisonTests` were failing unnoticed as a result.
- `Scripts/smoke-cli.sh` and `Scripts/check-audio-output.py` are that CLI check:
  they assert the output is the right rate and length, is not silence, and is not
  a copy of the input - the failures that still leave a plausible WAV behind.
- Pyannote's offline diarizer throws `noSpeechDetected` on the `mix*` fixtures -
  on the current and previous FluidAudio pins alike, so it is standing upstream
  behaviour rather than a regression. Not a bandwidth problem, despite the
  fixtures' 8 kHz origin: the same speech band-limited to 4 kHz still diarizes,
  and the 16 kHz mixture throws too. What they share is being synthetic,
  continuously overlapped mixtures. The tests that hit it never used the Pyannote
  result, so they now ask only Sortformer - and assert that it found speech,
  which `segmentCount >= 0` never did.

### Platforms

- iOS 18 actually builds. It was declared in the manifest and advertised in the
  README, but `AudioToolCore` reached for `homeDirectoryForCurrentUser`, which is
  unavailable under the iOS SDK, so every backend failed to compile. Cache roots
  now resolve through `FileManager.userHomeDirectory`, which is the app container
  on iOS - where `HubApi` already puts its downloads - and the real home on macOS.
- CI builds all nine library products for `generic/platform=iOS` alongside the
  macOS test job, so the declared deployment target is checked rather than
  assumed.

### CLI

- `--weights` is honored by every model mode. `se48k-bg`, the three
  speaker-separation modes and `sr48k` parsed it and then constructed a
  downloading provider, so a local override was accepted and ignored. `sr48k`
  takes the checkpoint and reads `config.json` beside it, the layout a download
  produces, and says so if that file is missing.
- Failures print `errorDescription` rather than the interpolated error value, so
  a missing checkpoint reads as a sentence instead of `weightsNotFound("...")`.

### API notes

- `AudioToolConfiguration` carries `modelMemoryLimit` and nothing else. It
  previously advertised `precision`, `enableSTFTCache`, `modelRepository`,
  `segmentPoolSize` and `channelCapacity`; no code read any of them, so setting
  one changed nothing. Precision is a per-provider argument, repositories are
  per-model in the catalog, and chunking is a per-call parameter.
- The USS factories in `USSProviders` default to FP32, matching
  `USSMLXProvider`. They defaulted to FP16 while the provider they construct
  defaulted to FP32; FP16 there is slower, peaks higher, and costs about 68 dB
  SI-SDR, buying only download size.
- `streamSynthesis` yields incremental buffers for Apple TTS but a single
  whole-utterance buffer for Kokoro and Chatterbox. Sentence-level chunking for
  the MLX synthesizers is open work; the API shape is stable either way.
- `KokoroSwift.LSTMKernelTest` is gone from the library. It compared the fused
  LSTM Metal kernel against plain MLX ops, printed the result and returned a
  `Bool` no caller checked. The comparison now runs as `LSTMKernelTests` in the
  MLX integration suite, where a divergence fails a build.

//
//  ChatterboxConditioningParityTests.swift
//  AudioToolMLXIntegrationTests
//
//  Chatterbox's conditioning for two fixtures, against PyTorch Chatterbox's own
//

import XCTest
import AudioToolCore
import AudioToolTestSupport
@testable import AudioToolTTS
@preconcurrency import AudioUtils
@preconcurrency import MLX

/// Needs the model. Point it at a directory that holds the checkpoint, the text
/// tokenizer and the speech tokenizer's weights:
///
/// ```bash
/// AUDIOTOOL_CHATTERBOX_WEIGHTS=/path/chatterbox \
///   RUN_INTEGRATION_TESTS=1 swift test --filter ChatterboxConditioningParityTests
/// ```
///
/// `model.safetensors` and `grapheme_mtl_merged_expanded_v1.json` are the files of
/// the Chatterbox repository the provider downloads. The speech tokenizer is
/// `model.safetensors` of `mlx-community/S3TokenizerV2`, either beside them as
/// `s3tokenizer.safetensors` or in the model cache.
///
/// Conditioning is what Chatterbox computes from a reference clip before it samples
/// anything: S3Gen's prompt tokens and speaker embedding, T3's prompt tokens and the
/// voice encoder's embedding. It is deterministic, so it is the part of the model
/// that can be held to the reference value for value. The expected values are PyTorch
/// Chatterbox's own, from `S3Gen.embed_ref`, its tokenizer and its two speaker
/// encoders following `ChatterboxMultilingualTTS.prepare_conditionals`, run on the
/// CPU with the published weights on the same two files (torch 2.6.0, torchaudio
/// 2.6.0, librosa 0.11.0).
///
/// Between them the two files take every path a reference clip can. `speech_24k.wav`
/// is at S3Gen's rate and three seconds long: nothing is resampled on the way to
/// S3Gen, and the speaker encoder's last pooling window is half empty.
/// `speech_dialogue.wav` is at 16 kHz and 17.5 s long: it is resampled up before
/// anything reads it, and cut to ten seconds for S3Gen and to six for T3.
///
/// A token sequence may differ from PyTorch's in one position in fifty, and an
/// embedding must be within 0.9999 cosine of PyTorch's. The speaker embedding
/// also has SNR floors of 48 dB (short) and 44 dB (long). The short clip scored
/// 47.54 dB with biased pooling and 49.18 dB with sample deviation.
/// With the fp16 checkpoint no
/// token differs and the cosines are 0.99998 or better. The tolerance is there
/// because the resampler that stands in for librosa's is a filter to the same
/// specification and not the same code: on other clips one or two tokens in a hundred
/// come out different.
final class ChatterboxConditioningParityTests: IntegrationTestCase {

    struct Reference {
        let file: String
        let s3genPromptTokens: [Int32]
        let t3PromptTokens: [Int32]
        let s3genSpeakerEmbedding: [Float]
        let voiceEncoderEmbedding: [Float]
    }

    /// Read in place from the FluidAudio suite's fixtures, where the files are
    /// tracked with their provenance.
    private func fixture(_ name: String) -> URL {
        var url = URL(fileURLWithPath: #filePath)
        url.deleteLastPathComponent()
        url.deleteLastPathComponent()
        url.appendPathComponent("AudioToolFluidAudioTests/Fixtures/\(name)")
        return url
    }

    private func cosine(_ a: [Float], _ b: [Float]) -> Double {
        var dot = 0.0
        var normA = 0.0
        var normB = 0.0
        for (x, y) in zip(a, b) {
            dot += Double(x) * Double(y)
            normA += Double(x) * Double(x)
            normB += Double(y) * Double(y)
        }
        return dot / (normA.squareRoot() * normB.squareRoot())
    }

    private func checkTokens(
        _ values: [Float]?, against expected: [Int32], _ name: String,
        file: StaticString = #filePath, line: UInt = #line
    ) {
        guard let values else {
            return XCTFail("no \(name)", file: file, line: line)
        }
        XCTAssertEqual(values.count, expected.count, "\(name): count", file: file, line: line)
        guard values.count == expected.count else { return }
        let different = zip(values, expected).filter { Int32($0) != $1 }.count
        XCTAssertLessThanOrEqual(
            different, expected.count / 50, "\(name): positions that differ", file: file, line: line)
    }

    private func checkEmbedding(
        _ values: [Float]?, against expected: [Float], _ name: String,
        file: StaticString = #filePath, line: UInt = #line
    ) {
        guard let values else {
            return XCTFail("no \(name)", file: file, line: line)
        }
        XCTAssertEqual(values.count, expected.count, "\(name): size", file: file, line: line)
        guard values.count == expected.count else { return }
        XCTAssertGreaterThan(
            cosine(values, expected), 0.9999, "\(name): cosine", file: file, line: line)
    }

    private func check(_ reference: Reference, minimumSNR: Double) async throws {
        let directory = try await chatterboxDirectory(needsTokenizer: true)
        let provider = ChatterboxTTSProvider(modelPath: directory, language: .english)
        // Trims synthesized audio; conditioning does not involve it, and loading it
        // would fetch a second model.
        await provider.disableVadTrimmer()
        try await provider.load()
        try await provider.setReferenceAudio(from: fixture(reference.file))

        let conditioning = await provider.conditioningTensors()
        let embedding = try XCTUnwrap(conditioning["gen.embedding"]?.values)
        // Cosine alone can miss the change in scale from biased variance.
        var power = 0.0
        var squaredError = 0.0
        for (value, expected) in zip(embedding, reference.s3genSpeakerEmbedding) {
            let difference = Double(value) - Double(expected)
            power += Double(expected) * Double(expected)
            squaredError += difference * difference
        }
        let snr = 10 * log10(power / squaredError)
        print("CAMPPlus \(reference.file) SNR=\(snr) dB")
        XCTAssertGreaterThan(snr, minimumSNR)
        checkTokens(
            conditioning["gen.prompt_token"]?.values, against: reference.s3genPromptTokens,
            "S3Gen prompt tokens")
        checkTokens(
            conditioning["t3.cond_prompt_speech_tokens"]?.values, against: reference.t3PromptTokens,
            "T3 prompt tokens")
        checkEmbedding(
            embedding, against: reference.s3genSpeakerEmbedding,
            "S3Gen speaker embedding")
        checkEmbedding(
            conditioning["t3.speaker_emb"]?.values, against: reference.voiceEncoderEmbedding,
            "voice encoder embedding")
        await provider.unload()
    }

    func testAThreeSecondClipAtS3GensRate() async throws {
        try await check(speech24k, minimumSNR: 48)
    }

    func testASixteenKilohertzClipLongerThanBothWindows() async throws {
        try await check(Self.speechDialogue, minimumSNR: 44)
    }

    func testShortReferencesAreRejectedBeforeConditioning() async throws {
        let directory = try await chatterboxDirectory(needsTokenizer: true)
        let provider = ChatterboxTTSProvider(modelPath: directory, language: .english)
        await provider.disableVadTrimmer()
        try await provider.load()

        // Exactly 45 ms yields three Kaldi frames and two pooled time steps.
        let clip = try AudioLoader(config: .init(targetSampleRate: 24_000, normalizationMode: .none))
            .load(from: fixture(speech24k.file))
        let file = try outputDirectory().appendingPathComponent("reference.wav")
        try AudioSaver.saveWAV(clip[0..<1080], to: file.path, sampleRate: 24_000)
        try await provider.setReferenceAudio(from: file)
        let installed = await provider.conditioningTensors()
        let embedding = try XCTUnwrap(installed["gen.embedding"]?.values)
        XCTAssertEqual(embedding.count, 192)
        XCTAssertTrue(embedding.allSatisfy(\.isFinite))

        // The old code aborted on zero frames and produced NaN on one or two.
        for count in [480, 840, 1079] {
            try AudioSaver.saveWAV(clip[0..<count], to: file.path, sampleRate: 24_000)
            do {
                try await provider.setReferenceAudio(from: file)
                XCTFail("Accepted \(count) samples at 24 kHz")
            } catch AudioToolError.invalidAudioFormat { }
        }
        for (count, channels) in [(399, 1), (400, 1), (559, 1), (560, 1), (719, 1), (719, 2)] {
            let buffer = AudioToolCore.AudioBuffer(
                samples: Array(repeating: 0.1, count: count * channels), sampleRate: 16_000, channels: channels)
            do {
                try await provider.setReferenceAudio(buffer)
                XCTFail("Accepted \(count) frames at 16 kHz with \(channels) channels")
            } catch AudioToolError.invalidAudioFormat { }
        }
        let retained = await provider.conditioningTensors()
        XCTAssertEqual(retained.mapValues(\.values), installed.mapValues(\.values))

        let phaseStep = 2 * Double.pi * 220 / 16_000
        let samples = (0..<720).map { Float(0.1 * sin(phaseStep * Double($0))) }
        try await provider.setReferenceAudio(AudioToolCore.AudioBuffer(samples: samples, sampleRate: 16_000))
        let boundary = await provider.conditioningTensors()
        let next = try XCTUnwrap(boundary["gen.embedding"]?.values)
        XCTAssertEqual(next.count, 192)
        XCTAssertTrue(next.allSatisfy(\.isFinite))
        try await provider.configure(seed: 42)
        let output = try await provider.synthesize("Hello.", voice: "default")
        XCTAssertFalse(output.samples.isEmpty)
        XCTAssertTrue(output.samples.allSatisfy(\.isFinite))
        await provider.unload()
    }

    func testPromptTokensFollowTheInstalledReference() async throws {
        let directory = try await chatterboxDirectory(needsTokenizer: true)
        let provider = ChatterboxTTSProvider(modelPath: directory, language: .english)
        await provider.disableVadTrimmer()
        try await provider.load()
        let key = "t3.cond_prompt_speech_tokens"
        for reference in [speech24k, Self.speechDialogue] {
            try await provider.setReferenceAudio(from: fixture(reference.file))
            let first = await provider.conditioningTensors()[key]?.values
            checkTokens(first, against: reference.t3PromptTokens, "T3 \(reference.file)")
            let repeated = await provider.conditioningTensors()[key]?.values
            XCTAssertEqual(first, repeated)
        }
        await provider.unload()
        let cleared = await provider.conditioningTensors()
        XCTAssertTrue(cleared.isEmpty)
        try await provider.load()
        let restored = await provider.conditioningTensors()[key]?.values
        checkTokens(restored, against: Self.speechDialogue.t3PromptTokens, "T3 after reload")
        await provider.unload()
    }

    // MARK: - PyTorch Chatterbox's conditioning

    private let speech24k = Reference(
        file: "speech_24k.wav",
        s3genPromptTokens: [
            1490, 4218, 4218, 4218, 6405, 6405, 6405, 6405, 4308, 5066, 4949, 5089, 5638, 6390, 4447, 4594,
            2166, 3367, 1688, 4033, 6507, 596, 5081, 2087, 1977, 5319, 4590, 4104, 6553, 3637, 1221, 648,
            2763, 5083, 5101, 5090, 956, 870, 860, 998, 1970, 5936, 5410, 5373, 4415, 5330, 4339, 896,
            26, 1482, 5850, 4411, 2112, 2160, 5355, 245, 1431, 2073, 2989, 2249, 1771, 732, 1623, 789,
            138, 4520, 6255, 4069, 2921, 2204, 17, 368, 2807, 2726, 753,
        ],
        t3PromptTokens: [
            3677, 4218, 4218, 6405, 6405, 6405, 6405, 6405, 4308, 5066, 4949, 5089, 5638, 6390, 4438, 4594,
            2166, 3367, 1688, 4276, 6534, 596, 5081, 2087, 1977, 5319, 4590, 4104, 4366, 3637, 1221, 648,
            2682, 5083, 5101, 5090, 956, 870, 860, 998, 1970, 5936, 5410, 5401, 4415, 5330, 4339, 896,
            26, 3669, 5850, 4411, 2112, 2160, 5355, 245, 1431, 2100, 2989, 2249, 1771, 732, 1623, 789,
            138, 4520, 4068, 4069, 2921, 2204, 17, 368, 2807, 2726, 753,
        ],
        s3genSpeakerEmbedding: [
            -1.5517774, 0.27864221, 0.90732557, 1.3669512, 0.85150939, 0.83488446,
            0.20837986, -0.087746501, 0.45832264, 0.71033627, 0.01402989, 0.50615859,
            -0.23848146, -0.62817448, 1.4190491, -1.9602033, -0.23352103, 0.077231348,
            1.553135, 0.77128005, 0.15942422, -0.092663229, -0.015106261, -0.58286798,
            0.016895086, -0.20471263, 0.93834609, 1.6375115, 0.050602973, -0.34023279,
            -1.1485269, -0.17153336, 0.076841861, 0.46489492, 0.06671159, -1.109912,
            0.17536698, -2.0297861, -1.21718, -0.46675918, 0.941396, 0.50578034,
            -1.1610024, -0.026904553, 0.084071994, -0.81404662, 1.9828374, -0.64697164,
            -0.51519501, -1.5076073, 0.92938966, 0.76217121, -0.93695706, 1.5451812,
            -2.0100272, -0.82347643, -0.24391931, 0.20554253, -0.83706504, -0.40095997,
            -1.2903814, 1.2979212, 0.045204476, -0.74286199, 0.25610304, 1.088632,
            -1.4850928, 1.1995614, -0.065909743, 1.6738224, -0.53318202, 0.47441113,
            -1.3529128, 0.49576795, -1.4167979, -0.97753823, -1.5114686, -1.7131031,
            0.40606987, 1.3096498, 0.14913596, 0.62018186, -0.022700727, -0.56279153,
            -0.062241167, -1.5539176, 0.90566814, -0.56636763, -0.045833647, 0.16054809,
            1.5179317, 2.2875919, 0.61931527, 2.2421033, -0.18923098, -1.2606683,
            0.15698451, 0.74904472, -0.4983182, 0.15925801, 1.3245215, 1.299721,
            -0.40863413, 1.1348616, 0.28934988, 0.20562446, 0.16216421, 1.0065042,
            2.301537, -0.03439784, -1.7855653, 1.4932004, 0.59112942, -2.9207246,
            1.0174057, -1.4982693, -1.5187111, -1.5097133, -0.75216901, 0.67435616,
            0.21516633, 0.90223241, 0.77321941, -0.21946163, 0.058943301, -0.70041192,
            -0.3985734, -1.4786375, -0.99219263, -1.1295865, -1.168381, 0.48871776,
            -0.45830044, 1.2068367, 0.39110929, -0.49923843, 0.4198752, -2.4627011,
            0.65355855, -0.89499819, 1.5574369, 1.9629676, 1.2057021, 0.84966707,
            1.5428095, 1.4544711, 0.64477998, -0.36954978, -1.2591285, -0.76867181,
            -2.8788917, -0.45166889, -0.43604785, 0.17810346, -0.48799652, 0.97914642,
            -1.0822706, -0.89886427, -0.94455516, -2.5851779, -1.0181969, 0.60843825,
            -1.9666549, -1.3174795, 1.6839581, 0.61578608, -0.63227218, -1.036815,
            1.6875483, -1.4761198, 0.51435471, -1.1452036, -0.12866758, -0.79496199,
            -0.54855448, 0.22267708, -0.88451254, -0.099362165, 0.38535693, 0.9017629,
            -0.23494998, 0.2310493, -0.17752457, -1.0639092, 1.3978363, 0.98938191,
            -0.67055243, -0.14688373, 0.37951565, 0.040145993, 0.38230538, 0.50213242,
        ],
        voiceEncoderEmbedding: [
            0.091405116, 0.041451458, 0, 0.01895264, 0.038968671, 0,
            0, 0, 0, 0, 0.059416398, 0.009364686,
            0.036844432, 0, 0.024677426, 0, 0.039484158, 0.076485828,
            0, 0.051186897, 0.094338842, 0, 0, 0.067609936,
            0, 0.11557102, 0, 0, 0, 0,
            0.13046727, 0.19683771, 0.038696535, 0, 0.027048472, 0.13564339,
            0.0076949038, 0, 0, 0.035042983, 0, 0.067166939,
            0, 0.08388944, 0.02538514, 0, 0, 0.096105248,
            0.23340468, 0.039039258, 0, 0.093913861, 0, 0,
            0, 0, 0.01584615, 0, 0.037276041, 0.01087209,
            0, 0, 0.061719008, 0.040229324, 0.030943684, 0,
            0.06514392, 0.004395403, 0, 0, 0.0013846653, 0.040883955,
            0, 0.060033407, 0.029986799, 0, 0, 0,
            0.094136193, 0.099813573, 0, 0, 0.11695061, 0,
            0, 0, 0, 0.085147999, 0, 0,
            0.073345214, 0, 0, 0, 0.030639201, 0,
            0.11829973, 0, 0, 0, 0, 0,
            0.087679073, 0.085617922, 0.044056479, 0.0040769815, 0.026025239, 0.18565801,
            0, 0.07604108, 0, 0.053136878, 0, 0.12725595,
            0.072214849, 0, 0.12529179, 0.0060520219, 0, 0.020733582,
            0.046277724, 0, 0.043518055, 0, 0, 0.078920387,
            0, 0.0088928295, 0.042294249, 0, 0, 0,
            0, 0.11165448, 0.045284763, 0.013305768, 0.031952664, 0,
            0.17214912, 0, 0, 0, 0.12843509, 0.053939614,
            0.092151374, 0, 0.10498805, 0, 0.21452409, 0.086604066,
            0.12585893, 0.10970323, 0, 0, 0, 0.076014645,
            0, 0.0063161706, 0.0097117238, 0, 0.13596912, 0,
            0.0011071598, 0.01979696, 0.14569873, 0.069095999, 0, 0,
            0.028406173, 0, 0, 0, 0.010926672, 0.1982066,
            0, 0.065287292, 0.07932853, 0.0327943, 0.011872038, 0.003513786,
            0.0077616163, 0.12797257, 0, 0.11820991, 0.05158307, 0,
            0, 0.034164961, 0, 0, 0.11056215, 0.11671788,
            0, 0.19406267, 0, 0.013221241, 0, 0.032354567,
            0, 0, 0.026091048, 0.056277364, 0.01344604, 0,
            0, 0, 0, 0.025569078, 0.050437018, 0.01256023,
            0, 0, 0.047729809, 0, 0, 0,
            0, 0.041940894, 0, 0, 0.10356218, 0.061778329,
            0, 0, 0.081534997, 0, 0.098095186, 0.11964261,
            0, 0, 0, 0, 0.05038527, 0,
            0, 0.070426494, 0, 0.26108626, 0.028265176, 0.10848981,
            0.057957213, 0.073342562, 0, 0.20220864, 0.022113049, 0.12625064,
            0.033830799, 0, 0.10863277, 0.024663018, 0, 0.0167701,
            0.022259878, 0, 0, 0,
        ])

    /// Shared with `ChatterboxAlignmentParityTests`, which puts PyTorch's tokens for an
    /// utterance in this voice through T3.
    static let speechDialogue = Reference(
        file: "speech_dialogue.wav",
        s3genPromptTokens: [
            3704, 6405, 6405, 6405, 6405, 6405, 6405, 6405, 6405, 6405, 6405, 6405, 6405, 6405, 6081, 4137,
            4137, 6405, 6405, 6405, 6486, 3526, 5030, 4948, 5014, 6367, 3933, 4409, 225, 2160, 3881, 1685,
            6534, 3519, 569, 2894, 2086, 27, 5319, 5322, 4086, 6554, 1335, 573, 648, 4963, 5092, 5101,
            3632, 959, 69, 941, 1727, 3914, 5854, 6373, 2952, 4487, 4123, 6284, 818, 751, 6097, 5391,
            108, 2166, 1053, 6328, 488, 2139, 3960, 2252, 2501, 1815, 165, 2112, 2328, 127, 4492, 6258,
            1154, 2924, 17, 8, 368, 2807, 4913, 3669, 3913, 750, 1474, 1950, 4218, 4218, 6405, 6405,
            6405, 6405, 6405, 6405, 6405, 4218, 4218, 4218, 4137, 4137, 4137, 4137, 4137, 4137, 4269, 4320,
            2891, 2169, 4329, 692, 2873, 6302, 1676, 1664, 1564, 2073, 6534, 822, 227, 4071, 1553, 2924,
            4814, 5091, 3003, 6021, 2568, 3751, 3748, 830, 2876, 5102, 3377, 870, 2406, 3043, 4365, 4347,
            2786, 5003, 5018, 3475, 2252, 5853, 1563, 1275, 4429, 2193, 4966, 4849, 4859, 440, 953, 4607,
            1171, 2112, 3267, 3456, 4535, 5020, 4669, 6374, 3918, 4188, 2246, 806, 6374, 2263, 4517, 1762,
            2031, 3234, 6445, 2233, 4596, 2166, 2160, 1694, 938, 6507, 4329, 491, 2786, 4973, 1358, 2068,
            243, 4725, 6211, 4431, 1896, 3054, 2648, 683, 2674, 1164, 4512, 2511, 5050, 5081, 728, 728,
            2903, 2903, 2903, 2909, 1227, 1053, 6405, 6405, 6405, 4218, 6405, 4218, 4137, 4137, 4137, 4137,
            4137, 4137, 4137, 4137, 1791, 1613, 4531, 4672, 4914, 5500, 4204, 4680, 1289, 710, 4292, 1747,
            4535, 5344, 2166, 2169, 6545, 2162, 2172, 1440, 1379, 3971,
        ],
        t3PromptTokens: [
            3704, 4218, 6405, 6405, 6405, 6405, 6405, 6405, 6405, 6405, 6405, 6405, 6405, 4137, 3894, 4137,
            4137, 4218, 6405, 6405, 6486, 3526, 5030, 4948, 5014, 6367, 3960, 4517, 225, 2160, 3881, 1685,
            6534, 1332, 650, 2894, 2086, 27, 5319, 5322, 4113, 6554, 1335, 492, 648, 4963, 5092, 5101,
            3632, 959, 69, 941, 1727, 1727, 5854, 5644, 2943, 4514, 4123, 6284, 818, 751, 6097, 5391,
            108, 2166, 1053, 4141, 515, 2139, 3960, 2252, 2258, 1815, 165, 2112, 2328, 127, 4492, 6258,
            1154, 2924, 17, 8, 368, 2807, 2726, 3669, 3913, 750, 1474, 1950, 4218, 4218, 6405, 6405,
            6405, 6405, 6405, 6405, 4218, 4218, 4218, 4218, 4137, 4137, 4137, 4137, 4137, 4137, 4269, 3591,
            2891, 2169, 4329, 692, 2873, 6302, 3863, 1664, 1564, 2073, 6534, 819, 227, 4071, 824, 2924,
            4814, 5091, 3003, 6021, 2568, 3751, 3748, 830, 2876, 5102, 3377, 870, 2406, 5230, 4368, 4347,
            2786, 5003, 5018, 3475, 2252, 5856,
        ],
        s3genSpeakerEmbedding: [
            -1.6087887, 0.93358147, 0.81026864, 1.1879853, 1.0668104, 0.57282561,
            0.19832838, -0.27460086, 0.37972426, 0.52037787, 0.37227002, 0.73076212,
            -0.22864532, -0.2299017, 1.0892746, -1.8496236, 0.58308154, -0.37475446,
            0.93028903, 1.0204881, -0.31660491, -0.41621685, -0.26376081, -0.68149704,
            0.3395164, 0.2777496, 0.36433372, 1.5976077, 0.30137712, 0.089638233,
            -1.531895, -0.82072878, -0.28375596, 0.53735715, -0.43542933, -1.0075085,
            0.0040747821, -1.4814188, -0.48701525, -0.19853581, 0.47446632, 0.32305411,
            -1.2985384, 0.27524871, -0.32291651, -0.70462847, 1.7327682, -0.74760908,
            -0.1711542, -1.1440547, 0.87799025, -0.070972383, -0.30149689, 0.86276734,
            -1.5074344, 0.3021636, -0.34851915, 0.37312862, -0.36576945, -0.33857843,
            -1.2280062, 0.92205918, -0.5968194, -0.77114242, 0.024356902, 0.75283927,
            -0.74003386, 1.402247, 0.25827271, 0.88884676, -0.093620375, 0.8089059,
            -1.2955589, 0.25109828, -2.213064, -0.37284771, -0.82302964, -1.5140992,
            0.48555756, 1.0152462, 0.15196916, 0.24522412, -0.9076876, -0.68662822,
            0.45017117, -1.236925, 1.478351, -0.66681838, -0.0044312179, -0.048248351,
            0.84441364, 2.1644309, 0.62296152, 1.7887032, 0.14551979, -0.97716302,
            -0.32338631, 0.22433057, -0.15268624, 0.15705228, 0.44879633, 1.3431349,
            -0.78064787, 1.5440655, -0.15297085, 0.34367174, 0.024420239, 1.5598739,
            1.7609804, 0.27158502, -1.5579109, 0.67861706, -0.40114444, -2.5817616,
            0.80745727, -1.0019177, -1.0671023, -1.0702684, -0.12433636, 0.54043645,
            0.61232752, 0.59529924, 0.26158121, -0.53705877, 0.068705648, -0.88086796,
            -0.92566776, -1.0863285, -1.2976655, -1.1157875, -0.72435963, 0.19085723,
            -0.94083905, 1.2506644, 0.61480355, -0.14589566, 0.54737127, -2.2726569,
            0.54561609, -0.78583419, 1.6015853, 1.4069301, 1.101825, 0.74100971,
            0.6439606, 0.96116889, 0.13530974, 0.22286871, -0.9642272, -0.46004099,
            -2.3397896, -0.33010989, -0.17728245, 0.11426485, -0.82075697, 0.14126134,
            -0.59848475, -0.82824063, -0.89248943, -2.4713984, -0.31916511, 0.23405555,
            -1.8281025, -1.2688587, 1.5022402, 1.3110321, -0.18192717, -0.94143784,
            0.84041345, -1.3441691, 0.040843934, -0.83946431, 0.19585733, -0.33892262,
            -0.44541848, 0.31909531, -0.72182703, 0.19618006, 0.17106798, 0.52640128,
            -0.28900582, -0.41150388, 0.28076333, -0.63973689, 0.99604446, 0.21057153,
            -0.50216955, -0.20947665, 0.54834247, -0.22684836, 0.18542397, 1.703422,
        ],
        voiceEncoderEmbedding: [
            0.16223457, 0.040746573, 0.097662687, 0.062484082, 0.01405661, 0.0050863801,
            0.0055668908, 0.057085421, 0, 0.042591698, 0.091373816, 0.083554827,
            0.045678321, 0, 0.027916288, 0, 0.07110253, 0.030834485,
            0.02274462, 0.016919209, 0.19965883, 0.035695534, 0, 0.034351736,
            0, 0.13707818, 0, 0.00028473043, 0, 0,
            0.053692941, 0.079218723, 0.030442338, 0.00017685926, 0.049515806, 0.072249942,
            0.011574319, 0.037401259, 0.018096266, 0.0482875, 0, 0.020273872,
            0.010546898, 0.057404626, 0.0022121789, 0.010044662, 0.0060814954, 0.086894825,
            0.18193913, 0.081114493, 0, 0.02074725, 0, 0,
            0, 0.00083486654, 0.053538427, 0.0034498852, 0.025199277, 0.014535384,
            0.003195243, 0, 0.078691944, 0.017217126, 0.070278615, 0,
            0.10082664, 0.065986872, 0, 0.003225514, 0.0025316679, 0.042088501,
            0, 0.051421694, 0.027155856, 0.0056736497, 0, 0.016840186,
            0.10810455, 0.080663629, 0, 0.0036983988, 0.16195183, 0.066644512,
            0, 0, 0.0015620382, 0.041411847, 0, 0.082107469,
            0.1094889, 0, 0, 0, 0.027651859, 0.009201115,
            0.061905358, 0.0049491022, 0, 0, 0.00084451941, 0,
            0.11170263, 0.1334068, 0.079493918, 0.066754676, 0.015645873, 0.18062927,
            0, 0.099342674, 0, 0.042822342, 0, 0.085299574,
            0.046976503, 0, 0.049732301, 0.031400684, 0.057681564, 0.098379835,
            0.053695019, 0.015283453, 0.054502606, 0.0031822482, 0.026817879, 0.16179156,
            0.011963349, 0.050309286, 0.078661807, 0, 0.079110578, 0,
            0.087254263, 0.070757404, 0.10749967, 0.045625884, 0.075027682, 0,
            0.10086618, 0.0087897647, 0, 0, 0.080187283, 0.053449273,
            0.11207912, 0.01786796, 0.07035362, 0, 0.104229, 0.034489244,
            0.094762787, 0.071389318, 0, 0.0051863394, 0, 0.13557318,
            0, 0.0056522139, 0.032387756, 0.014551123, 0.14239897, 0,
            0.056886289, 0.017593848, 0.089129902, 0.036437768, 0.02757341, 0.023255657,
            0.032648657, 0.057867073, 0, 0.0033349381, 0.036255483, 0.099641323,
            0, 0.047369998, 0.11421391, 0.038189847, 0.0039873086, 0.020087585,
            0.087748043, 0.066765986, 0.0036461239, 0.053077441, 0.024002964, 0,
            0.0030288082, 0.034738578, 0, 0, 0.054900594, 0.078274064,
            0, 0.083531126, 0, 0.0081529375, 0.0046528098, 0.12290749,
            0.027473811, 0.053998105, 0.015105875, 0.045764975, 0.031238751, 0,
            0, 0, 0.0043280115, 0.029788265, 0.029211557, 0.10448101,
            0.016113644, 0.0037811664, 0.10810259, 0.015813394, 0, 0.013646348,
            0, 0.07688985, 0.10347741, 0, 0.060108349, 0.032655057,
            0, 0, 0.088917427, 0.030856859, 0.060715053, 0.1148376,
            0, 0, 0.012442889, 0, 0.056925282, 0,
            0, 0.047257811, 0.053424217, 0.16136797, 0.083502188, 0.07992544,
            0.10801327, 0.055295218, 0.083501086, 0.28832415, 0.022919822, 0.10437511,
            0.13902211, 0.0039997478, 0.14251609, 0.053321682, 0, 0.023509717,
            0.015395364, 0, 0.088199511, 0,
        ])
}

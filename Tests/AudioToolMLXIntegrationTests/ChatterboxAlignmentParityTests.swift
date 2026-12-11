//
//  ChatterboxAlignmentParityTests.swift
//  AudioToolMLXIntegrationTests
//
//  Where Chatterbox's model is in its text, against PyTorch Chatterbox's own reading
//

import XCTest
import AudioToolTestSupport
import MLX
import MLXNN
@testable import ChatterboxMLXSwift

/// Needs the model. Point it at a directory that holds the checkpoint:
///
/// ```bash
/// AUDIOTOOL_CHATTERBOX_WEIGHTS=/path/chatterbox \
///   RUN_INTEGRATION_TESTS=1 swift test --filter ChatterboxAlignmentParityTests
/// ```
///
/// Only `model.safetensors` is read, and of it only T3.
///
/// While T3 generates, three of its attention heads follow the text, and the length
/// cap of the sampling loop goes by what they say. PyTorch Chatterbox reads the same
/// heads for the check in its own loop. Sampling cannot be compared, since the two
/// draw different numbers, but the reading can: here the port is given the tokens
/// PyTorch Chatterbox 0.1.7 sampled for one utterance, through the code that
/// generates, and has to be where PyTorch's check was in the text, step for step,
/// within the rounding allowed for below.
///
/// The utterance is "The birch canoe slid on the smooth planks." in the voice of
/// `speech_dialogue.wav`, with PyTorch's conditioning for that clip, the one
/// `ChatterboxConditioningParityTests` holds the port's to. PyTorch's side is its
/// `AlignmentStreamAnalyzer` during `T3.inference` with the published weights at full
/// precision (torch 2.6.0, CPU, seed 1): the text position after each step, the step
/// at which it called the text complete, and the attention on the last three text
/// tokens for which it ended the utterance.
///
/// With the fp16 checkpoint the port is on PyTorch's token at all 81 steps and its
/// tail is 5.0628 where PyTorch's is 5.0634. One position in fifty may differ: a
/// position is the larger of two neighbouring attention values, and where they are
/// close, rounding can pick the other. The step at which the text is complete may
/// then be one off.
final class ChatterboxAlignmentParityTests: IntegrationTestCase {

    private func modelDirectory() throws -> URL {
        let variable = "AUDIOTOOL_CHATTERBOX_WEIGHTS"
        guard let path = ProcessInfo.processInfo.environment[variable],
              FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set \(variable) to a Chatterbox model directory to run this suite")
        }
        return URL(fileURLWithPath: path, isDirectory: true)
    }

    /// T3 as the provider builds it, with the checkpoint's weights for it.
    private func loadT3() throws -> T3 {
        let checkpoint = try modelDirectory().appendingPathComponent("model.safetensors")
        let prefix = "t3."
        let t3 = T3(.multilingual())

        var stored: [String: MLXArray] = [:]
        for (key, value) in try MLX.loadArrays(url: checkpoint) where key.hasPrefix(prefix) {
            stored[String(key.dropFirst(prefix.count))] = value
        }
        let own = Set(t3.parameters().flattened().map { $0.0 })
        let weights = t3.sanitize(weights: stored).filter { own.contains($0.key) }
        let missing = own.subtracting(weights.keys).sorted()
        XCTAssertEqual(missing, [], "parameters the checkpoint does not hold")

        try t3.update(
            parameters: NestedDictionary<String, MLXArray>.unflattened(weights),
            verify: [.shapeMismatch]
        )
        t3.train(false)
        return t3
    }

    func testFollowsPyTorchsTokensToTheSamePlaceInTheText() throws {
        let t3 = try loadT3()
        let voice = ChatterboxConditioningParityTests.speechDialogue
        var conditioning = T3Cond(
            speaker_emb: MLXArray(voice.voiceEncoderEmbedding, [1, voice.voiceEncoderEmbedding.count]),
            cond_prompt_speech_tokens: MLXArray(voice.t3PromptTokens, [1, voice.t3PromptTokens.count]),
            emotion_adv: MLX.ones([1, 1, 1]) * 0.5
        )

        // The text twice and a guidance weight of a half, as the provider samples.
        let text = MLXArray(Self.textTokens + Self.textTokens, [2, Self.textTokens.count])
        let generation = T3Generation(
            t3, cond: &conditioning, textTokens: text, cfgWeight: 0.5,
            capacity: Self.speechTokens.count
        )

        var positions = [generation.alignment.textPosition]
        var completedAtStep: Int? = generation.alignment.isComplete ? 0 : nil
        var longTailAtStep: Int? = generation.alignment.hasLongTail ? 0 : nil
        // The last token is the end of speech, which nothing follows.
        for token in Self.speechTokens.dropLast() {
            generation.append(token)
            let step = positions.count
            positions.append(generation.alignment.textPosition)
            if generation.alignment.isComplete && completedAtStep == nil { completedAtStep = step }
            if generation.alignment.hasLongTail && longTailAtStep == nil { longTailAtStep = step }
        }

        XCTAssertEqual(positions.count, Self.positions.count)
        guard positions.count == Self.positions.count else { return }
        let different: Int = zip(positions, Self.positions).filter { $0 != $1 }.count
        XCTAssertLessThanOrEqual(different, Self.positions.count / 50, "steps on another text token")

        let completed = try XCTUnwrap(completedAtStep, "the text was never complete")
        XCTAssertLessThanOrEqual(abs(completed - Self.completedAtStep), 1, "step the text is complete at")
        XCTAssertEqual(generation.alignment.tailMass, Self.tailMass, accuracy: 0.02)
        // PyTorch ended the utterance for its long tail at the last step, where its
        // tail passed 5 from 4.915. So does the port's.
        XCTAssertEqual(longTailAtStep, Self.positions.count - 1)
    }

    // MARK: - PyTorch Chatterbox's utterance

    /// "The birch canoe slid on the smooth planks." for English, between the start
    /// and stop tokens.
    private static let textTokens: [Int32] = [
        255, 708, 42, 2, 15, 98, 71, 2, 201, 28, 18, 2, 32, 75, 17, 2,
        47, 2, 42, 2, 32, 115, 28, 40, 2, 178, 43, 24, 32, 9, 0,
    ]

    /// The speech tokens PyTorch sampled, the end of speech last.
    private static let speechTokens: [Int] = [
        1741, 2016, 56, 1935, 2148, 2160, 2162, 6050, 5328, 1815, 5325, 3135, 1869, 168, 2361, 4486,
        3666, 3750, 161, 3158, 5990, 6230, 6554, 5166, 4752, 4672, 5644, 6375, 2020, 2018, 2246, 4597,
        144, 2621, 5594, 2853, 6177, 4691, 2504, 4671, 5647, 4918, 1083, 1885, 1884, 1127, 4043, 6476,
        6473, 6229, 6378, 6129, 2136, 1110, 5700, 3535, 2675, 3647, 737, 341, 2132, 1059, 81, 5402,
        5645, 5648, 5401, 756, 1950, 4218, 6405, 4137, 6324, 3894, 6081, 5838, 5835, 3648, 3891, 2031,
        6562,
    ]

    /// The text position its check held after each step.
    private static let positions: [Int] = [
        0, 1, 2, 3, 3, 4, 6, 6, 6, 6, 8, 8, 8, 8, 8, 8, 8, 9, 10, 10,
        10, 10, 10, 10, 13, 13, 13, 13, 13, 14, 14, 16, 16, 16, 18, 18, 16, 18, 18, 21,
        21, 21, 21, 21, 21, 23, 23, 23, 23, 23, 23, 25, 25, 25, 25, 25, 26, 26, 27, 29,
        29, 29, 29, 29, 29, 29, 29, 29, 29, 29, 29, 29, 29, 29, 29, 30, 29, 30, 30, 30,
        30,
    ]

    /// The step at which it called the text complete.
    private static let completedAtStep = 59

    /// The attention on the last three text tokens at which it ended the utterance.
    private static let tailMass: Float = 5.0634
}

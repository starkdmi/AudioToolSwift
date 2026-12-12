//
//  KokoroDurationParityTests.swift
//  AudioToolMLXIntegrationTests
//
//  Verify encoder durations and word timing with the Kokoro checkpoint.
//

import XCTest
import AudioToolCore
@testable import KokoroSwift
@preconcurrency import MLX
@preconcurrency import MLXRandom

final class KokoroDurationParityTests: IntegrationTestCase {
    private func weightsDirectory() async throws -> URL {
        let environment = ProcessInfo.processInfo.environment
        if let directory = environment["AUDIOTOOL_KOKORO_WEIGHTS"] {
            return URL(fileURLWithPath: directory)
        }
        guard environment["AUDIOTOOL_DOWNLOAD_KOKORO"] == "1" else {
            throw XCTSkip("Set AUDIOTOOL_KOKORO_WEIGHTS to the Kokoro MLX model directory")
        }
        return try await ModelDownloader.shared.downloadAndGetPath(
            repo: ModelRepository.kokoroBF16,
            matching: ["kokoro-v1_0.safetensors", "voices/af_heart.safetensors"])
    }

    private func modelAndVoice() async throws -> (KokoroTTS, MLXArray) {
        let root = try await weightsDirectory()
        let model = try KokoroTTS(modelPath: root.appendingPathComponent("kokoro-v1_0.safetensors"), g2p: .misaki)
        let voices = try MLX.loadArrays(url: root.appendingPathComponent("voices/af_heart.safetensors"))
        let voice = try XCTUnwrap(voices["voice"] ?? voices.values.first)
        return (model, voice)
    }

    func testInlineSeparatorsKeepAllSevenTimedWords() async throws {
        let (model, voice) = try await modelAndVoice()
        let text = "One\rtwo\u{2028}three\u{2029}four\u{85}five\u{b}six\u{c}seven"
        let (samples, result) = try model.generateAudio(voice: voice, language: .enUS, text: text)
        XCTAssertFalse(samples.isEmpty)
        XCTAssertTrue(samples.allSatisfy(\.isFinite))
        let tokens = try XCTUnwrap(result)
        XCTAssertEqual(tokens.map { String(text[$0.tokenRange]) },
                       ["One", "two", "three", "four", "five", "six", "seven"])
        var end = 0.0
        for token in tokens {
            let start = try XCTUnwrap(token.start_ts)
            XCTAssertGreaterThanOrEqual(start, end)
            end = try XCTUnwrap(token.end_ts)
            XCTAssertGreaterThan(end, start)
        }
    }

    func testSilentMarksSoundLikeOrdinarySpacing() async throws {
        let (model, voice) = try await modelAndVoice()
        for text in ["Hello\u{2028}(world).", "(Hello)\u{2028}world.", "Meet me\u{2028}@noon.",
                     "Note\u{2028}*this* now.", "Item\u{2028}#5 here."] {
            let spaced = text.replacingOccurrences(of: "\u{2028}", with: " ")
            MLXRandom.seed(42)
            let (expected, _) = try model.generateAudio(voice: voice, language: .enUS, text: spaced)
            MLXRandom.seed(42)
            let (actual, _) = try model.generateAudio(voice: voice, language: .enUS, text: text)
            XCTAssertFalse(expected.isEmpty)
            XCTAssertTrue(actual.elementsEqual(expected), text.debugDescription)
        }
    }

    func testWordRangesInJSONText() async throws {
        let (model, voice) = try await modelAndVoice()
        let data = Data(#"["First line.\u2028Second line.","Caf\u00e9.\n  First line.\u2029Second line."]"#.utf8)
        let inputs = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String])
        for text in inputs {
            let (_, result) = try model.generateAudio(voice: voice, language: .enUS, text: text)
            let tokens = try XCTUnwrap(result)
            let second = try XCTUnwrap(tokens.first { $0.text == "Second" })
            XCTAssertEqual(String(text[second.tokenRange]), "Second")
            XCTAssertEqual(tokens.map { String(text[$0.tokenRange]) }, tokens.map(\.text))
        }
    }

    func testEncoderAndRoundedDurationsAgainstPyTorch() async throws {
        let (model, voice) = try await modelAndVoice()

        // "Yesterday she read the entire book before lunch." One token is
        // within 0.0005 frames of a rounding boundary in kokoro 0.9.4.
        let phonemes = "jˈɛstədA ʃiː ɹˈɛd ði ɪntˈIə bˈʊk bɪfˈɔː lˈʌnʧ."
        let (ids, attention, lengths, mask, tokens) = try model.prepareInputTensors(phonemes)
        let (style, _) = model.extractStyleEmbeddings(from: voice, tokenCount: tokens.count)
        let features = model.encodeBERTAndDuration(
            inputIds: ids, attentionMask: attention, inputLengths: lengths, textMask: mask, style: style)
        XCTAssertEqual(features.shape, [1, 48, 640])
        let values = features.asArray(Float.self)
        XCTAssertTrue(values.allSatisfy(\.isFinite))
        // Probe a different encoder channel for each phoneme. The final 128
        // channels repeat the style vector and do not test the encoder.
        let expected: [Float] = [
            -0.196239352, -0.0330237746, 0.230991349, -0.189529538, -0.0932906866, 0.162150741,
            -0.586024582, 6.70365989e-06, -0.224057049, -0.0839968696, 0.0942754894, -0.194736779,
            -0.751250148, -0.156041354, 0.109020293, -0.00501871109, 0.41794312, -0.172960222,
            -0.327299178, -0.0246523693, 0.169314653, 0.380409658, 0.217868686, -0.218360022,
            0.342713863, 0.00701591, -0.259534121, 0.548533797, -0.869669199, -0.302049279,
            -0.275097549, 0.069059819, -0.105062261, -0.0195288286, 0.0225662459, 0.830737352,
            -0.0226548649, 0.0167168546, -0.12867409, -0.221526518, -0.340004623, 0.0104393885,
            -0.320022374, 0.0449961908, 0.431317598, 0.27469331, 0.146096915, -0.553104818
        ]
        guard values.count == expected.count * 640 else { return XCTFail("Unexpected encoder length") }
        for (i, value) in expected.enumerated() {
            XCTAssertEqual(values[i * 640 + (i * 73) % 512], value, accuracy: 0.0002, "token \(i)")
        }
        let (durations, _) = model.predictDurations(features: features, batchSize: ids.shape[1], speed: 1)
        XCTAssertEqual(durations, [
            16, 2, 2, 2, 2, 2, 2, 4, 6, 3, 1, 1, 1, 2, 1, 2,
            1, 1, 1, 1, 2, 2, 2, 4, 3, 4, 3, 2, 2, 1, 2, 2,
            2, 2, 2, 3, 2, 2, 1, 1, 2, 2, 3, 2, 4, 13, 6, 1
        ])
    }
}

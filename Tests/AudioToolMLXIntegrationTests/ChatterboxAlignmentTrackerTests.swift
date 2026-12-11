//
//  ChatterboxAlignmentTrackerTests.swift
//  AudioToolMLXIntegrationTests
//
//  The rules by which Chatterbox follows its text through an utterance
//

import XCTest
@testable import ChatterboxMLXSwift

/// Hermetic: no weights and no MLX, only the bookkeeping.
///
/// `AlignmentTracker` is given rows of attention over the text tokens and says which
/// token the model is on, whether it has reached the end of the text, and how long it
/// has stayed there. The rules are those of the check in PyTorch Chatterbox's sampling
/// loop, `AlignmentStreamAnalyzer`, and the first test holds them to it: it feeds the
/// tracker the rows that check kept while PyTorch Chatterbox 0.1.7 generated one
/// utterance, and expects what the check concluded at every step. The tests after it
/// take the rules one at a time on rows written by hand.
final class ChatterboxAlignmentTrackerTests: XCTestCase {

    /// A row with `weight` on one text token and nothing elsewhere.
    private func row(_ position: Int, of textTokens: Int, weight: Float = 1) -> [Float] {
        var row = [Float](repeating: 0, count: textTokens)
        row[position] = weight
        return row
    }

    /// A tracker that has walked the text a token at a pass up to `position` and, if
    /// `passes` is more than that took, stayed on it for the rest of them.
    private func tracker(
        on position: Int, of textTokens: Int, afterPasses passes: Int? = nil
    ) -> AlignmentTracker {
        var tracker = AlignmentTracker(textTokens: textTokens)
        tracker.step([row(0, of: textTokens), row(0, of: textTokens)])
        for pass in 1..<max(passes ?? 0, position + 1) {
            tracker.step([row(min(pass, position), of: textTokens)])
        }
        return tracker
    }

    // MARK: - Against PyTorch Chatterbox

    func testFollowsAnUtteranceAsPyTorchsCheckDid() {
        let textTokens = PyTorchUtterance.textTokens
        let values = PyTorchUtterance.attention
        XCTAssertEqual(values.count, (PyTorchUtterance.positions.count + 1) * textTokens)
        let rows: [[Float]] = stride(from: 0, to: values.count, by: textTokens).map {
            Array(values[$0..<($0 + textTokens)])
        }

        var tracker = AlignmentTracker(textTokens: textTokens)
        var positions: [Int] = []
        var completedAtPass: Int?
        var longTailAtPass: Int?
        for pass in PyTorchUtterance.positions.indices {
            // The first pass carries two rows, the start of speech twice over.
            tracker.step(pass == 0 ? [rows[0], rows[1]] : [rows[pass + 1]])
            positions.append(tracker.textPosition)
            if tracker.isComplete && completedAtPass == nil { completedAtPass = pass }
            if tracker.hasLongTail && longTailAtPass == nil { longTailAtPass = pass }
        }

        XCTAssertEqual(positions, PyTorchUtterance.positions)
        XCTAssertEqual(completedAtPass, PyTorchUtterance.completedAtPass)
        XCTAssertEqual(tracker.completedAt, PyTorchUtterance.completedAtRow)
        // PyTorch ended this utterance for its long tail, at its last step.
        XCTAssertEqual(longTailAtPass, PyTorchUtterance.positions.count - 1)
        XCTAssertEqual(tracker.tailMass, PyTorchUtterance.tailMass, accuracy: 1e-3)
    }

    // MARK: - One rule at a time

    func testAttentionAheadOfThePassIsDropped() {
        let textTokens = 8
        var tracker = AlignmentTracker(textTokens: textTokens)

        // The first pass may only be on the first token, whatever the heads say.
        tracker.step([row(5, of: textTokens), row(5, of: textTokens)])
        XCTAssertEqual(tracker.textPosition, 0)
        XCTAssertEqual(tracker.rowCount, 2)

        // The second may be on the first two: the 0.2 on token 1 wins over the 0.7
        // on token 6.
        var second = row(6, of: textTokens, weight: 0.7)
        second[1] = 0.2
        tracker.step([second])
        XCTAssertEqual(tracker.textPosition, 1)
        XCTAssertEqual(tracker.rowCount, 3)
    }

    func testAJumpIsNotProgress() {
        let textTokens = 40

        // Thirty passes in, every token below is within reach.
        // Up to six tokens forward is progress, seven is a stray frame.
        var forward = tracker(on: 10, of: textTokens, afterPasses: 30)
        forward.step([row(17, of: textTokens)])
        XCTAssertEqual(forward.textPosition, 10)
        forward.step([row(16, of: textTokens)])
        XCTAssertEqual(forward.textPosition, 16)

        // Up to three tokens back is taken, four is not.
        var back = tracker(on: 10, of: textTokens, afterPasses: 30)
        back.step([row(6, of: textTokens)])
        XCTAssertEqual(back.textPosition, 10)
        back.step([row(7, of: textTokens)])
        XCTAssertEqual(back.textPosition, 7)
    }

    func testTheTextEndsThreeTokensFromItsLast() {
        let textTokens = 10

        var tracker = tracker(on: 6, of: textTokens)
        XCTAssertFalse(tracker.isComplete)
        XCTAssertNil(tracker.framesSinceTextEnd)

        tracker.step([row(7, of: textTokens)])
        XCTAssertTrue(tracker.isComplete)
        // Two rows from the first pass and one from each of the seven after it.
        XCTAssertEqual(tracker.completedAt, 9)
        XCTAssertEqual(tracker.framesSinceTextEnd, 0)

        // Going back does not undo it.
        tracker.step([row(5, of: textTokens)])
        XCTAssertEqual(tracker.textPosition, 5)
        XCTAssertTrue(tracker.isComplete)
        XCTAssertEqual(tracker.completedAt, 9)
        XCTAssertEqual(tracker.framesSinceTextEnd, 1)
    }

    func testATextOfThreeTokensIsCompleteFromTheStart() {
        var tracker = AlignmentTracker(textTokens: 3)
        tracker.step([row(0, of: 3), row(0, of: 3)])
        XCTAssertTrue(tracker.isComplete)
        XCTAssertEqual(tracker.completedAt, 2)
    }

    func testTheTailIsWhatFollowsTheEndOnTheLastThreeTokens() {
        let textTokens = 10
        var tracker = tracker(on: 6, of: textTokens, afterPasses: 12)

        // The row that reaches the end is not part of its tail.
        tracker.step([row(9, of: textTokens, weight: 0.9)])
        XCTAssertTrue(tracker.isComplete)
        XCTAssertEqual(tracker.tailMass, 0)

        // Tokens before the last three do not count.
        tracker.step([row(6, of: textTokens)])
        XCTAssertEqual(tracker.tailMass, 0)

        // Each of the last three is summed on its own, and the largest is the tail:
        // nine rows put 4.5 on the second last token and 2.25 on the last.
        var onTheEnd = row(8, of: textTokens, weight: 0.5)
        onTheEnd[9] = 0.25
        for _ in 0..<9 { tracker.step([onTheEnd]) }
        XCTAssertEqual(tracker.tailMass, 4.5)
        XCTAssertFalse(tracker.hasLongTail)

        // The tenth makes it five, which is where the reference calls it long.
        tracker.step([onTheEnd])
        XCTAssertEqual(tracker.tailMass, 5)
        XCTAssertTrue(tracker.hasLongTail)
    }
}

/// What PyTorch Chatterbox 0.1.7's `AlignmentStreamAnalyzer` kept and concluded while
/// the model generated "Okay, thanks." (torch 2.6.0, CPU, published weights, seed 2,
/// the reference voice of `speech_dialogue.wav`).
private enum PyTorchUtterance {
    /// Start and stop tokens included.
    static let textTokens = 12

    /// The text position after each step.
    static let positions: [Int] = [
        0, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3, 8, 7, 7, 7, 10, 10, 10, 10, 10,
        10, 10, 10, 10, 10, 10, 10, 10, 8, 8, 8, 8, 8, 8, 9, 10, 10,
    ]

    /// The step at which the check first called the text complete, and the number of
    /// rows it had by then.
    static let completedAtPass = 15
    static let completedAtRow = 17

    /// The attention on the last three text tokens that made it end the utterance.
    static let tailMass: Float = 5.3026

    /// Its alignment matrix, a row of twelve to a line: the two rows of the first
    /// step, then one for each step after it. Rounded to four decimals.
    static let attention: [Float] = [
        0.0097, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0.0101, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0.0106, 0.0217, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0.0099, 0.0239, 0.3545, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0.0071, 0.0156, 0.3558, 0.3351, 0, 0, 0, 0, 0, 0, 0, 0,
        0.0074, 0.015, 0.35, 0.2671, 0.0613, 0, 0, 0, 0, 0, 0, 0,
        0.0054, 0.0091, 0.3415, 0.2378, 0.0767, 0.009, 0, 0, 0, 0, 0, 0,
        0.0071, 0.0078, 0.2131, 0.228, 0.1052, 0.0136, 0.0249, 0, 0, 0, 0, 0,
        0.0068, 0.0065, 0.0294, 0.3033, 0.1282, 0.0203, 0.0668, 0.0524, 0, 0, 0, 0,
        0.0029, 0.0056, 0.0189, 0.3066, 0.2023, 0.0389, 0.0929, 0.0889, 0.0064, 0, 0, 0,
        0.0024, 0.0051, 0.0203, 0.2771, 0.1943, 0.0586, 0.1356, 0.1468, 0.0167, 0.0039, 0, 0,
        0.0022, 0.0051, 0.0286, 0.2234, 0.1573, 0.0525, 0.1616, 0.161, 0.0695, 0.0059, 0.0074, 0,
        0.0016, 0.0024, 0.0107, 0.1183, 0.1695, 0.0195, 0.1254, 0.1849, 0.2407, 0.0265, 0.0141, 0.0017,
        0.003, 0.0041, 0.0108, 0.0103, 0.0662, 0.0372, 0.1317, 0.2195, 0.1936, 0.1162, 0.0502, 0.0045,
        0.002, 0.0025, 0.0053, 0.0035, 0.0055, 0.0115, 0.0127, 0.279, 0.1962, 0.1658, 0.2074, 0.0061,
        0.0027, 0.0022, 0.0058, 0.004, 0.0052, 0.0064, 0.0074, 0.2787, 0.1288, 0.1843, 0.2475, 0.0078,
        0.0026, 0.002, 0.0041, 0.0041, 0.0107, 0.0052, 0.0079, 0.0844, 0.2553, 0.2066, 0.2894, 0.0166,
        0.0039, 0.0033, 0.0042, 0.0047, 0.0164, 0.0091, 0.0111, 0.0233, 0.2432, 0.1956, 0.2923, 0.0159,
        0.0057, 0.0037, 0.0148, 0.0101, 0.021, 0.0129, 0.0167, 0.0132, 0.0485, 0.2245, 0.2956, 0.0474,
        0.0081, 0.0058, 0.0174, 0.0109, 0.0094, 0.0152, 0.0219, 0.0154, 0.0307, 0.1535, 0.3534, 0.0638,
        0.0075, 0.0045, 0.0096, 0.0032, 0.0058, 0.0119, 0.0231, 0.0176, 0.0263, 0.0267, 0.4832, 0.0724,
        0.0087, 0.006, 0.0099, 0.0036, 0.0064, 0.0166, 0.0201, 0.0154, 0.0336, 0.0226, 0.4398, 0.0679,
        0.0101, 0.0073, 0.0114, 0.0035, 0.0072, 0.017, 0.0157, 0.0135, 0.0333, 0.0267, 0.4243, 0.0516,
        0.0103, 0.0072, 0.021, 0.0085, 0.0079, 0.0228, 0.018, 0.0165, 0.0532, 0.0221, 0.3449, 0.0673,
        0.0141, 0.0076, 0.0194, 0.007, 0.0093, 0.0336, 0.0311, 0.0304, 0.061, 0.0273, 0.1804, 0.0671,
        0.0137, 0.0114, 0.022, 0.0111, 0.0107, 0.0412, 0.0348, 0.0317, 0.0646, 0.0304, 0.1461, 0.0526,
        0.0142, 0.0091, 0.0173, 0.0147, 0.0101, 0.0278, 0.0394, 0.0384, 0.0858, 0.0427, 0.1723, 0.0653,
        0.0121, 0.009, 0.0203, 0.0145, 0.0106, 0.0254, 0.0596, 0.0628, 0.1367, 0.0572, 0.1676, 0.0717,
        0.0145, 0.0089, 0.0268, 0.0104, 0.0076, 0.0192, 0.0578, 0.0644, 0.1322, 0.0652, 0.1681, 0.1161,
        0.0158, 0.0111, 0.0325, 0.0084, 0.0061, 0.0225, 0.0649, 0.0883, 0.1624, 0.0672, 0.1093, 0.0869,
        0.0132, 0.0093, 0.0167, 0.0054, 0.0046, 0.0106, 0.0299, 0.0782, 0.2204, 0.1154, 0.1328, 0.045,
        0.0133, 0.0095, 0.0104, 0.0051, 0.0041, 0.0063, 0.0224, 0.037, 0.2694, 0.0927, 0.1469, 0.0574,
        0.009, 0.0053, 0.0093, 0.0042, 0.0034, 0.0017, 0.0025, 0.0337, 0.2929, 0.1392, 0.1771, 0.0296,
        0.0039, 0.0022, 0.0028, 0.0026, 0.0049, 0.0019, 0.0038, 0.0148, 0.3259, 0.193, 0.2324, 0.0233,
        0.0037, 0.002, 0.0045, 0.0035, 0.0042, 0.002, 0.0048, 0.0071, 0.3244, 0.171, 0.2246, 0.0375,
        0.0075, 0.003, 0.0072, 0.0046, 0.0065, 0.0034, 0.008, 0.0085, 0.0966, 0.1844, 0.1509, 0.0558,
        0.0086, 0.0033, 0.0106, 0.0101, 0.0046, 0.0031, 0.0068, 0.0063, 0.0185, 0.1845, 0.2447, 0.068,
        0.0065, 0.0019, 0.0038, 0.002, 0.0017, 0.0018, 0.0067, 0.0074, 0.015, 0.0354, 0.4156, 0.08,
    ]
}

//
//  ChatterboxHeldLengthCapTests.swift
//  AudioToolMLXIntegrationTests
//
//  When Chatterbox's sampling loop ends an utterance for its length
//

import XCTest
@testable import ChatterboxMLXSwift

/// Hermetic: no weights and no MLX.
///
/// Each test plays an utterance to the cap as the sampling loop does, a pass through
/// the transformer for every step, with attention that is all on one text token at a
/// time. The text has twenty tokens, so it counts as finished once the attention is
/// on token 17 or later. English is allowed 2.5 frames for a text token: the cap
/// arrives at step 51, the first past fifty, and the text counts as said by then if
/// its end has had seven rows of attention.
final class ChatterboxHeldLengthCapTests: XCTestCase {

    private let textTokens = 20

    /// The step at which the cap ends an utterance whose attention at each pass is on
    /// `position(pass)`, or nil if it has not by `steps`.
    private func endingStep(
        framesPerTextToken: Float = 2.5, steps: Int = 200, position: (Int) -> Int
    ) -> Int? {
        var tracker = AlignmentTracker(textTokens: textTokens)
        var cap = HeldLengthCap(textTokens: textTokens, framesPerTextToken: framesPerTextToken)
        for step in 0..<steps {
            var row = [Float](repeating: 0, count: textTokens)
            row[position(step)] = 1
            // The first pass carries two rows.
            tracker.step(step == 0 ? [row, row] : [row])
            if cap.endsUtterance(at: step, alignment: tracker) {
                return step
            }
        }
        return nil
    }

    /// Walks the text a token at a pass, reaches its end at pass `end`, steps back off
    /// the last three tokens at once, and returns to the last token at pass 71.
    private func reachingTheEnd(at end: Int) -> (Int) -> Int {
        { pass in
            if pass < end { return min(pass, 16) }
            if pass == end { return 17 }
            return pass <= 70 ? 16 : 19
        }
    }

    func testTheAllowanceIsTheLoopsOwn() {
        let english = HeldLengthCap(textTokens: 31, framesPerTextToken: 2.5)
        XCTAssertEqual(english.frames, 77)
        XCTAssertEqual(english.settleFrames, 7)

        let other = HeldLengthCap(textTokens: 31, framesPerTextToken: 2)
        XCTAssertEqual(other.frames, 62)
        XCTAssertEqual(other.settleFrames, 6)
    }

    /// The text ended long before the cap and the model went on elsewhere: there is
    /// no long tail, and the utterance ends where it always did.
    func testATextSaidInTimeEndsAtTheCap() {
        let ended: Int? = endingStep(position: reachingTheEnd(at: 17))
        XCTAssertEqual(ended, 51)
    }

    /// From pass 19 the attention sits on the last token, which is a long tail five
    /// passes later. Under the cap that ends nothing.
    func testALongTailEndsNothingBeforeTheCap() {
        let ended: Int? = endingStep { pass in min(pass, 19) }
        XCTAssertEqual(ended, 51)
    }

    /// At the cap the model is on token 12 of 20. It reaches the last token at pass
    /// 60, and five more passes there are the tail that ends the utterance.
    func testAnUnfinishedTextHoldsTheCap() {
        let ended: Int? = endingStep { pass in pass < 60 ? min(pass / 4, 14) : 19 }
        XCTAssertEqual(ended, 65)
    }

    /// Reaching the end at pass 44 leaves it seven rows before the cap: said. At pass
    /// 45 it has six, and the cap is held. Having been held, it does not end the
    /// utterance when the seventh row comes, only on the tail, which the return to
    /// the last token at pass 71 completes at pass 75.
    func testATextThatEndedJustBeforeTheCapIsHeld() {
        let said: Int? = endingStep(position: reachingTheEnd(at: 44))
        XCTAssertEqual(said, 51)
        let held: Int? = endingStep(position: reachingTheEnd(at: 45))
        XCTAssertEqual(held, 75)
    }

    /// Two frames for a text token put the cap at step 41 and the share of the last
    /// three tokens at six rows: the end has to be reached by pass 35.
    func testOtherLanguagesAreAllowedTwoFramesForAToken() {
        let early: Int? = endingStep(framesPerTextToken: 2, position: reachingTheEnd(at: 17))
        XCTAssertEqual(early, 41)
        let said: Int? = endingStep(framesPerTextToken: 2, position: reachingTheEnd(at: 35))
        XCTAssertEqual(said, 41)
        let held: Int? = endingStep(framesPerTextToken: 2, position: reachingTheEnd(at: 36))
        XCTAssertEqual(held, 75)
    }

    /// Attention that never gets to the end of the text never ends the utterance
    /// here. The loop's token limit is what bounds it.
    func testWithoutAnEndOnlyTheTokenLimitIsLeft() {
        let ended: Int? = endingStep { _ in 0 }
        XCTAssertNil(ended)
    }
}

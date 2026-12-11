//
//  HeldLengthCap.swift
//  ChatterboxMLXSwift
//
//  When the sampling loop ends an utterance for its length
//

import Foundation

/// The sampling loop's limit on the length of an utterance, held back while the text
/// is unfinished.
///
/// The loop allows an utterance a number of frames for each text token and ends it
/// there, which stops a model that has run past its text. The allowance is an
/// average, though. A count, a list, a few short sentences with pauses between them
/// all take longer, and ended at the allowance they lose their last words.
///
/// So the cap looks at where the model is when it arrives. If the attention reached
/// the end of the text long enough ago for the last three text tokens to have had
/// their share of the allowance, the text has been said, and the utterance ends
/// there as it always did. If not, the cap waits until one of those three tokens has
/// gathered as much attention since the text ended as PyTorch Chatterbox's own check
/// allows (`AlignmentTracker.hasLongTail`), and ends the utterance then. That is a
/// sum of attention and not a time: five frames at the least, more when the
/// attention is spread. An utterance whose attention never gets that far is still
/// bounded by the loop's token limit.
struct HeldLengthCap {
    /// Speech tokens an utterance may run to before the cap applies.
    let frames: Int
    /// Rows of attention the end of the text must have had by then for the text to
    /// count as said.
    let settleFrames: Int

    /// Decided once, when the cap arrives.
    private var textWasSaid: Bool?

    init(textTokens: Int, framesPerTextToken: Float) {
        frames = Int(framesPerTextToken * Float(textTokens))
        settleFrames = Int(framesPerTextToken * 3)
    }

    /// Whether the utterance ends at `step`, the number of speech tokens generated
    /// before it. Asked once for each step, in order.
    mutating func endsUtterance(at step: Int, alignment: AlignmentTracker) -> Bool {
        guard step > frames else { return false }
        if textWasSaid == nil {
            textWasSaid = (alignment.framesSinceTextEnd ?? -1) >= settleFrames
        }
        return textWasSaid == true || alignment.hasLongTail
    }
}

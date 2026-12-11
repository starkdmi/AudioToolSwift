//
//  AlignmentTracker.swift
//  ChatterboxMLXSwift
//
//  Where in the text the model is while it generates speech tokens
//

import Foundation

/// Follows the text through an utterance as T3 generates it.
///
/// Three of the transformer's attention heads look, from each speech frame, at the
/// text token being spoken. Averaged, their attention over the text is an alignment
/// of speech to text with one row per frame. PyTorch Chatterbox reads it to check its
/// own sampling loop (`AlignmentStreamAnalyzer` in
/// `models/t3/inference/alignment_stream_analyzer.py`, MIT, Resemble AI). The heads
/// and the rules here are that file's, so that both follow a text to the same place.
struct AlignmentTracker {
    /// The (layer, head) pairs whose attention follows the text.
    static let heads: [(layer: Int, head: Int)] = [(12, 15), (13, 11), (9, 2)]

    /// Attention on one of the last three text tokens, summed over the frames since
    /// the text ended, that the reference takes for an utterance that is over: five
    /// frames' worth. That is 200 ms when a frame's attention is all on that token,
    /// and longer when it is spread.
    static let longTailMass: Float = 5

    /// Text tokens, the start and stop tokens among them.
    let textTokens: Int

    /// Rows of attention taken so far: two from the first pass through the
    /// transformer, one from each pass after it.
    private(set) var rowCount = 0
    /// The text token the model is on.
    private(set) var textPosition = 0
    /// `rowCount` when the position first reached the last three text tokens.
    private(set) var completedAt: Int?

    /// Attention of the rows since then on each of the last three text tokens.
    private var tail: [Float]
    private var passes = 0

    init(textTokens: Int) {
        self.textTokens = textTokens
        self.tail = [Float](repeating: 0, count: min(3, textTokens))
    }

    /// Whether the model has reached the end of the text.
    var isComplete: Bool { completedAt != nil }

    /// Rows taken since the model reached the end of the text.
    var framesSinceTextEnd: Int? { completedAt.map { rowCount - $0 } }

    /// What the rows since the end of the text have put on the one of the last three
    /// text tokens that got the most.
    var tailMass: Float { tail.max() ?? 0 }

    /// Whether one of the last three text tokens has gathered `longTailMass` since
    /// the text ended, which is where the reference ends the utterance itself.
    var hasLongTail: Bool { tailMass >= Self.longTailMass }

    /// Takes the rows of one pass through the transformer: what its newest positions
    /// attend to among the text tokens, averaged over `heads`.
    mutating func step(_ rows: [[Float]]) {
        precondition(rows.allSatisfy { $0.count == textTokens }, "one value per text token")
        guard let newest = rows.last else { return }
        let wasComplete = isComplete

        // Pass `n` is taken to be no further into the text than token `n`. What the
        // heads put beyond it is dropped, as the reference drops it.
        let reachable = min(textTokens, passes + 1)
        rowCount += rows.count

        var position = 0
        for column in 0..<reachable where newest[column] > newest[position] {
            position = column
        }
        // A jump further than this is a stray frame, not progress through the text.
        let moved = position - textPosition
        if moved > -4 && moved < 7 {
            textPosition = position
        }

        if completedAt == nil && textPosition >= textTokens - 3 {
            completedAt = rowCount
        }

        // Only rows after the one that reached the end count towards its tail.
        if wasComplete {
            let firstTail = textTokens - tail.count
            for row in rows {
                for column in firstTail..<max(firstTail, reachable) {
                    tail[column - firstTail] += row[column]
                }
            }
        }
        passes += 1
    }
}

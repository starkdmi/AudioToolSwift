//
//  KokoroSwift
//
import Foundation
import MLXUtilsLibrary

/// Cuts a text into pieces the model can read, where the reference pipeline cuts it.
///
/// Kokoro reads at most 510 phonemes in one pass. `KPipeline` of `kokoro` 0.9.4
/// (Apache-2.0) takes a text line by line. A line with more phonemes than that it
/// ends early: after the last sentence end that leaves what follows short enough,
/// or failing that after the last colon or semicolon, or the last comma or dash, and
/// only if there is none of those wherever the limit falls. The rules here are that
/// pipeline's `en_tokenize` and `waterfall_last`, except that a carried separator
/// still counts toward the limit so the next chunk never loses its last phoneme.
///
/// Lengths are counted as Python counts them, in Unicode scalars.
enum PhonemeChunker {

  /// The most phonemes one pass reads: the model's context of 512 positions less
  /// the padding at either end.
  static let phonemeLimit = 510

  /// A piece of a line: its phonemes as the model reads them, and the tokens they
  /// came from.
  struct Chunk {
    let phonemes: String
    let tokens: [MToken]
  }

  /// Where a chunk may end, best first: the end of a sentence, a colon or
  /// semicolon, a comma or dash.
  private static let breaks: [Set<String>] = [["!", ".", "?", "…"], [":", ";"], [",", "—"]]

  /// Closing marks that stay with the punctuation in front of them.
  private static let closers: Set<String> = [")", "”"]

  /// The lines of a text that have anything in them, without the whitespace
  /// around them. Each is spoken on its own.
  ///
  /// A line is a part of `text` and keeps its place in it, which
  /// ``moveRanges(of:in:to:of:)`` needs. The whitespace is what a G2P processor
  /// trims from its input before it counts anything, so a line starts where the
  /// processor's count starts.
  static func lines(of text: String) -> [Substring] {
    let blank = CharacterSet.whitespacesAndNewlines
    // KPipeline splits on \n+. Swift treats CRLF as one Character.
    return text.split(whereSeparator: { $0 == "\n" || $0 == "\r\n" }).compactMap { line in
      let scalars = line.unicodeScalars
      guard let first = scalars.firstIndex(where: { !blank.contains($0) }),
            let last = scalars.lastIndex(where: { !blank.contains($0) })
      else { return nil }
      return line[first...last]
    }
  }

  /// Moves the ranges of a line's tokens from the line to the text it is part of.
  ///
  /// A G2P processor is given one line and counts each token's range from the
  /// start of that. Whoever asked for the text to be spoken holds all of it, and
  /// a range that is not moved selects from its first line whatever line the
  /// token is in.
  ///
  /// The range is moved by as many UTF-8 code units as the line starts into the
  /// text. A processor that rewrites its input, as Misaki does with
  /// `[text](/phonemes/)`, counts in what it rewrote it to: those ranges are as
  /// far out within the line as they were, and held inside it.
  ///
  /// - Parameters:
  ///   - tokens: The tokens of one line, changed in place.
  ///   - line: The line as the processor was given it.
  ///   - start: Where that line starts in `text`.
  ///   - text: The text the line is part of.
  static func moveRanges(of tokens: [MToken], in line: String, to start: String.Index, of text: String) {
    let units = text.utf8
    func moved(_ index: String.Index) -> String.Index {
      let held = min(max(index, line.startIndex), line.endIndex)
      let offset = line.utf8.distance(from: line.startIndex, to: held)
      return units.index(start, offsetBy: offset, limitedBy: units.endIndex) ?? units.endIndex
    }
    for token in tokens {
      let lower = moved(token.tokenRange.lowerBound)
      let upper = moved(token.tokenRange.upperBound)
      token.tokenRange = lower..<max(lower, upper)
    }
  }

  /// The phonemes of some tokens as the model reads them: every token's own, one
  /// space after each token that had whitespace after it, and none at either end.
  static func phonemes<Tokens: Sequence>(of tokens: Tokens) -> String where Tokens.Element == MToken {
    joinedPhonemes(of: tokens).trimmingCharacters(in: .whitespacesAndNewlines)
  }

  private static func joinedPhonemes<Tokens: Sequence>(of tokens: Tokens) -> String where Tokens.Element == MToken {
    var joined = ""
    for token in tokens {
      joined += token.phonemes ?? ""
      if !token.whitespace.isEmpty { joined += " " }
    }
    return joined
  }

  /// How many of `tokens` a chunk ends with, when the token after them would take
  /// the count of phonemes to `nextCount`.
  static func lastBreak(in tokens: [MToken], nextCount: Int) -> Int {
    for marks in breaks {
      guard let mark = tokens.lastIndex(where: { marks.contains($0.phonemes ?? "") }) else { continue }
      var end = mark + 1
      if end < tokens.count, closers.contains(tokens[end].phonemes ?? "") {
        end += 1
      }
      // What is left after the break has to fit with the next token.
      if nextCount - length(phonemes(of: tokens[..<end])) <= phonemeLimit {
        return end
      }
    }
    return tokens.count
  }

  /// The chunks of one line's tokens, in order. Every token is in exactly one.
  ///
  /// A chunk without phonemes, such as one of whitespace alone, has nothing to
  /// speak. A single token with more phonemes than the limit is a chunk of its
  /// own and over the limit: see ``truncated(_:)``.
  static func chunks(of tokens: [MToken]) -> [Chunk] {
    var chunks: [Chunk] = []
    var pending: [MToken] = []
    var count = 0

    for token in tokens {
      var next = (token.phonemes ?? "") + (token.whitespace.isEmpty ? "" : " ")
      let nextCount = count + length(trimmingEnd(next))
      if nextCount > phonemeLimit {
        let end = lastBreak(in: pending, nextCount: nextCount)
        let head = Array(pending[..<end])
        if !head.isEmpty {
          chunks.append(Chunk(phonemes: phonemes(of: head), tokens: head))
        }
        pending = Array(pending[end...])
        // A separator at the end of the carried tokens becomes an interior
        // space as soon as we append the next word.
        count = length(trimmingStart(joinedPhonemes(of: pending)))
        if pending.isEmpty {
          next = trimmingStart(next)
        }
      }
      pending.append(token)
      count += length(next)
    }

    if !pending.isEmpty {
      chunks.append(Chunk(phonemes: phonemes(of: pending), tokens: pending))
    }
    return chunks
  }

  /// The first 510 phonemes of a chunk, which is all the model reads of one. The
  /// reference cuts a longer chunk off there as well.
  static func truncated(_ phonemes: String) -> String {
    guard length(phonemes) > phonemeLimit else { return phonemes }
    return String(String.UnicodeScalarView(phonemes.unicodeScalars.prefix(phonemeLimit)))
  }

  static func length(_ text: String) -> Int {
    text.unicodeScalars.count
  }

  private static func trimmingEnd(_ text: String) -> String {
    var scalars = Substring.UnicodeScalarView(text.unicodeScalars)
    while let last = scalars.last, last.properties.isWhitespace {
      scalars.removeLast()
    }
    return String(scalars)
  }

  private static func trimmingStart(_ text: String) -> String {
    var scalars = Substring.UnicodeScalarView(text.unicodeScalars)
    while let first = scalars.first, first.properties.isWhitespace {
      scalars.removeFirst()
    }
    return String(scalars)
  }
}

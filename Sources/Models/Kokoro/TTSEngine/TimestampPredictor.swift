//
//  TimestampPredictor.swift
//  KokoroSwift
//
//  Align tokens to the phoneme durations of one synthesized chunk.
//

import Foundation
import MLXUtilsLibrary

enum TimestampPredictor {
  static func predictTimestamps(tokens: [MToken], durations: [Int32]) {
    guard durations.count >= 3 else { return } // BOS, at least one phoneme, EOS

    // A duration frame is 600 samples at 24 kHz. Count half-frames to split
    // each spoken space between its neighbours.
    let halfFramesPerSecond = 80.0
    var right = 2 * max(0, Int(durations[0]) - 3)
    var left = right

    // Only interior spaces survive trimming. The original tokens still
    // carry their whitespace, but BOS and EOS are never space durations.
    let spoken = durations.dropFirst().dropLast()
    var i = spoken.startIndex
    for token in tokens {
      guard i < spoken.endIndex else { break }
      let j = i + (token.phonemes?.count ?? 0)
      guard j <= spoken.endIndex else { break }

      let hasSpace = !token.whitespace.isEmpty && j > spoken.startIndex && j < spoken.endIndex
      let space = hasSpace ? Int(spoken[j]) : 0
      let duration = spoken[i..<j].reduce(0) { $0 + Int($1) }
      let end = right + 2 * duration + space
      if token.phonemes != nil {
        token.start_ts = Double(left) / halfFramesPerSecond
        token.end_ts = Double(end) / halfFramesPerSecond
      }
      left = end
      right = end + space
      i = j + (hasSpace ? 1 : 0)
    }
  }
}

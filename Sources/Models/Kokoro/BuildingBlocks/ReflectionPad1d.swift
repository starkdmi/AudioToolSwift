//
//  Kokoro-tts-lib
//
import Foundation
import MLX
import MLXNN

/// Pads the last axis by reflection, as `torch.nn.ReflectionPad1d` does: what lies
/// next to an edge is repeated beyond it in reverse order, without the edge sample
/// itself. `[1, 2, 3, 4]` padded by `(2, 1)` is `[3, 2, 1, 2, 3, 4, 3]`.
class ReflectionPad1d: Module {
  let left: Int
  let right: Int

  init(padding: (Int, Int)) {
    precondition(padding.0 >= 0 && padding.1 >= 0, "padding must not be negative")
    left = padding.0
    right = padding.1
  }

  func callAsFunction(_ x: MLXArray) -> MLXArray {
    let length = x.dim(-1)
    // A reflection has only the samples behind the edge to draw on.
    precondition(max(left, right) < length, "padding must be smaller than the padded axis")

    var parts: [MLXArray] = []
    if left > 0 {
      let indices = stride(from: left, to: 0, by: -1).map { Int32($0) }
      parts.append(x.take(MLXArray(indices), axis: -1))
    }
    parts.append(x)
    if right > 0 {
      let indices = (0 ..< right).map { Int32(length - 2 - $0) }
      parts.append(x.take(MLXArray(indices), axis: -1))
    }
    return parts.count == 1 ? x : MLX.concatenated(parts, axis: -1)
  }
}

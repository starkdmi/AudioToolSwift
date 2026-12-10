//
//  Kokoro-tts-lib
//
import Foundation
import MLX
import MLXNN

class AdainResBlk1d: Module {
  let actv: LeakyReLU
  let dimIn: Int
  let upsampleType: String
  @ModuleInfo var upsample: UpSample1d
  let learned_sc: Bool
  @ModuleInfo var pool: Module

  @ModuleInfo var conv1: ConvWeighted
  @ModuleInfo var conv2: ConvWeighted
  @ModuleInfo var norm1: AdaIN1d
  @ModuleInfo var norm2: AdaIN1d
  @ModuleInfo var conv1x1: ConvWeighted?

  init(
    weights: [String: MLXArray],
    weightKeyPrefix: String,
    dimIn: Int,
    dimOut: Int,
    styleDim: Int = 64,
    actv: LeakyReLU = LeakyReLU(negativeSlope: 0.2),
    upsample: String = "none"
  ) throws {
    self.actv = actv
    self.dimIn = dimIn
    upsampleType = upsample
    self._upsample.wrappedValue = UpSample1d(layerType: upsample)
    learned_sc = dimIn != dimOut

    if upsample == "none" {
      self._pool.wrappedValue = Identity()
    } else {
      // The reference layer is `ConvTranspose1d(dimIn, dimIn, kernel_size: 3, stride: 2,
      // groups: dimIn, padding: 1, output_padding: 1)`, which turns L frames into 2L.
      // Without the output padding the transposed convolution stops at 2L - 1, and
      // the frame it leaves out is the last one: frame 2L - 1 is the last input frame
      // under the kernel's last tap, plus the bias.
      self._pool.wrappedValue = ConvWeighted(
        weightG: try KokoroWeights.require(weights, weightKeyPrefix + ".pool.weight_g"),
        weightV: try KokoroWeights.require(weights, weightKeyPrefix + ".pool.weight_v"),
        bias: try KokoroWeights.require(weights, weightKeyPrefix + ".pool.bias"),
        stride: 2,
        padding: 1,
        outputPadding: 1,
        groups: dimIn
      )
    }

    // Initialize all conv/norm layers inline (not in separate method)
    self._conv1.wrappedValue = ConvWeighted(
      weightG: try KokoroWeights.require(weights, weightKeyPrefix + ".conv1.weight_g"),
      weightV: try KokoroWeights.require(weights, weightKeyPrefix + ".conv1.weight_v"),
      bias: try KokoroWeights.require(weights, weightKeyPrefix + ".conv1.bias"),
      stride: 1,
      padding: 1
    )

    self._conv2.wrappedValue = ConvWeighted(
      weightG: try KokoroWeights.require(weights, weightKeyPrefix + ".conv2.weight_g"),
      weightV: try KokoroWeights.require(weights, weightKeyPrefix + ".conv2.weight_v"),
      bias: try KokoroWeights.require(weights, weightKeyPrefix + ".conv2.bias"),
      stride: 1,
      padding: 1
    )

    self._norm1.wrappedValue = AdaIN1d(
      styleDim: styleDim,
      numFeatures: dimIn,
      fcWeight: try KokoroWeights.require(weights, weightKeyPrefix + ".norm1.fc.weight"),
      fcBias: try KokoroWeights.require(weights, weightKeyPrefix + ".norm1.fc.bias")
    )

    self._norm2.wrappedValue = AdaIN1d(
      styleDim: styleDim,
      numFeatures: dimIn,
      fcWeight: try KokoroWeights.require(weights, weightKeyPrefix + ".norm2.fc.weight"),
      fcBias: try KokoroWeights.require(weights, weightKeyPrefix + ".norm2.fc.bias")
    )

    if learned_sc {
      self._conv1x1.wrappedValue = ConvWeighted(
        weightG: try KokoroWeights.require(weights, weightKeyPrefix + ".conv1x1.weight_g"),
        weightV: try KokoroWeights.require(weights, weightKeyPrefix + ".conv1x1.weight_v"),
        bias: nil,
        stride: 1,
        padding: 0
      )
    } else {
      self._conv1x1.wrappedValue = nil
    }
  }

  func shortcut(_ x: MLXArray) -> MLXArray {
    var x = MLX.swappedAxes(x, 2, 1)
    x = upsample(x)
    x = MLX.swappedAxes(x, 2, 1)

    if let conv1x1 = conv1x1 {
      x = MLX.swappedAxes(x, 2, 1)
      x = conv1x1(x, conv: MLX.conv1d)
      x = MLX.swappedAxes(x, 2, 1)
    }

    return x
  }

  /// The reference's `pool`, on `[N, C, L]`: nothing in a block that keeps its length,
  /// and in a block that upsamples, the depthwise transposed convolution that returns
  /// `[N, C, 2L]`.
  ///
  /// Frame `n` of its output is the sum, over input frames `i` and kernel taps `k`
  /// with `2 * i - 1 + k == n`, of `x[i] * weight[k]`, plus the bias. The result is
  /// used as it comes. It used to be computed one frame short and padded back to 2L
  /// with a zero in front, which delayed every frame of the residual path by one
  /// against the shortcut it is added to, and replaced its last frame with nothing.
  func pooled(_ x: MLXArray) -> MLXArray {
    guard let pool = pool as? ConvWeighted else { return x }
    return MLX.swappedAxes(pool(MLX.swappedAxes(x, 2, 1), conv: MLX.convTransposed1d), 2, 1)
  }

  func residual(_ x: MLXArray, _ s: MLXArray) -> MLXArray {
    var x = norm1(x, s: s)
    x = actv(x)

    x = pooled(x)

    x = MLX.swappedAxes(x, 2, 1)
    x = conv1(x, conv: MLX.conv1d)
    x = MLX.swappedAxes(x, 2, 1)

    x = norm2(x, s: s)
    x = actv(x)

    x = MLX.swappedAxes(x, 2, 1)
    x = conv2(x, conv: MLX.conv1d)
    x = MLX.swappedAxes(x, 2, 1)

    return x
  }

  func callAsFunction(x: MLXArray, s: MLXArray) -> MLXArray {
    let out = residual(x, s)
    let result = (out + shortcut(x)) / sqrt(2.0)
    return result
  }
}

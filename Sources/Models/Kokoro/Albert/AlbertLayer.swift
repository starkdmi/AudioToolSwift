//
//  Kokoro-tts-lib
//
import Foundation
import MLX
import MLXNN

/// The activation of ALBERT's feed-forward layers.
///
/// Kokoro builds its text encoder from `transformers.AlbertConfig` without naming an
/// activation, and that configuration's default is `gelu_new`: GELU by its tanh
/// approximation, `0.5 * x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x^3)))`. The
/// exact GELU is up to 4.7e-4 away from it, at -2.7, and the weights were trained
/// with the approximation.
func albertActivation(_ x: MLXArray) -> MLXArray {
  MLXNN.geluApproximate(x)
}

class AlbertLayer: Module {
  @ModuleInfo var attention: AlbertSelfAttention
  @ModuleInfo var fullLayerLayerNorm: LayerNormInference
  @ModuleInfo var ffn: Linear
  @ModuleInfo var ffnOutput: Linear

  init(weights: [String: MLXArray], config: AlbertModelArgs, layerNum: Int, innerGroupNum: Int) throws {
    self._attention.wrappedValue = try AlbertSelfAttention(weights: weights, config: config, layerNum: layerNum, innerGroupNum: innerGroupNum)
    self._ffn.wrappedValue = Linear(weight: try KokoroWeights.require(weights, "bert.encoder.albert_layer_groups.\(layerNum).albert_layers.\(innerGroupNum).ffn.weight"),
                 bias: try KokoroWeights.require(weights, "bert.encoder.albert_layer_groups.\(layerNum).albert_layers.\(innerGroupNum).ffn.bias"))
    self._ffnOutput.wrappedValue = Linear(weight: try KokoroWeights.require(weights, "bert.encoder.albert_layer_groups.\(layerNum).albert_layers.\(innerGroupNum).ffn_output.weight"),
                       bias: try KokoroWeights.require(weights, "bert.encoder.albert_layer_groups.\(layerNum).albert_layers.\(innerGroupNum).ffn_output.bias"))

    let fullLayerLayerNormWeights = try KokoroWeights.require(weights, "bert.encoder.albert_layer_groups.\(layerNum).albert_layers.\(innerGroupNum).full_layer_layer_norm.weight")
    let fullLayerLayerNormBiases = try KokoroWeights.require(weights, "bert.encoder.albert_layer_groups.\(layerNum).albert_layers.\(innerGroupNum).full_layer_layer_norm.bias")

    guard fullLayerLayerNormWeights.count == config.hiddenSize, fullLayerLayerNormBiases.count == config.hiddenSize else {
      fatalError("Wrong shape for AlbertLayer FullLayerLayerNorm bias or weights!")
    }

    // Use LayerNormInference which accepts weights directly in init
    self._fullLayerLayerNorm.wrappedValue = LayerNormInference(weight: fullLayerLayerNormWeights, bias: fullLayerLayerNormBiases, eps: config.layerNormEps)
  }

  func ffChunk(_ attentionOutput: MLXArray) -> MLXArray {
    var ffnOutputArray = ffn(attentionOutput)
    ffnOutputArray = albertActivation(ffnOutputArray)
    ffnOutputArray = ffnOutput(ffnOutputArray)
    return ffnOutputArray
  }

  func callAsFunction(
    _ hiddenStates: MLXArray,
    attentionMask: MLXArray? = nil
  ) -> MLXArray {
    let attentionOutput = attention(hiddenStates, attentionMask: attentionMask)
    let ffnOutput = ffChunk(attentionOutput)
    let output = fullLayerLayerNorm(ffnOutput + attentionOutput)
    return output
  }
}

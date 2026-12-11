import Foundation
import MLX
import MLXFast
import MLXNN

public protocol RoPELayer: AnyObject {
    func callAsFunction(_ x: MLXArray, offset: Int) -> MLXArray
}

public final class StandardRoPE: Module, RoPELayer {
    private let dims: Int
    private let traditional: Bool
    private let base: Float
    private let scale: Float

    public init(dims: Int, traditional: Bool, base: Float, scale: Float = 1.0) {
        self.dims = dims
        self.traditional = traditional
        self.base = base
        self.scale = scale
        super.init()
    }

    public func callAsFunction(_ x: MLXArray, offset: Int = 0) -> MLXArray {
        MLXFast.RoPE(
            x,
            dimensions: dims,
            traditional: traditional,
            base: base,
            scale: scale,
            offset: offset
        )
    }
}

/// One attention head to read while the model runs.
///
/// The model takes its attention in a fused kernel, which does not return the
/// weights. A probe has them computed a second time for one head and for the newest
/// positions of a call only. That is what it takes to tell where in its input the
/// model is looking, and it leaves the model's own computation as it was.
public final class AttentionProbe {
    public let layer: Int
    public let head: Int
    /// How many of the newest positions of a call to keep.
    public let newestRows: Int
    /// What those positions attend to, in the first sequence of the batch:
    /// `[rows, positions so far]`, every row summing to one. Each call the probe is
    /// passed to replaces it.
    public internal(set) var weights: MLXArray?

    public init(layer: Int, head: Int, newestRows: Int = 1) {
        self.layer = layer
        self.head = head
        self.newestRows = newestRows
    }
}

private final class Attention: Module {
    let args: LlamaConfig
    let scale: Float

    @ModuleInfo(key: "q_proj") var wq: Linear
    @ModuleInfo(key: "k_proj") var wk: Linear
    @ModuleInfo(key: "v_proj") var wv: Linear
    @ModuleInfo(key: "o_proj") var wo: Linear

    var rope: RoPELayer

    init(_ args: LlamaConfig) {
        self.args = args

        let dim = args.hidden_size
        let heads = args.num_attention_heads
        let kvHeads = args.num_key_value_heads
        let headDim = args.head_dim

        self.scale = pow(Float(headDim), -0.5)

        self._wq.wrappedValue = Linear(dim, heads * headDim, bias: args.attention_bias)
        self._wk.wrappedValue = Linear(dim, kvHeads * headDim, bias: args.attention_bias)
        self._wv.wrappedValue = Linear(dim, kvHeads * headDim, bias: args.attention_bias)
        self._wo.wrappedValue = Linear(heads * headDim, dim, bias: args.attention_bias)

        self.rope = StandardRoPE(
            dims: headDim,
            traditional: args.rope_traditional,
            base: args.rope_theta
        )

        super.init()
    }

    func callAsFunction(
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: KVCache?,
        probes: [AttentionProbe] = []
    ) -> MLXArray {
        let B = x.dim(0)
        let L = x.dim(1)

        var queries = wq(x)
        var keys = wk(x)
        var values = wv(x)

        let heads = args.num_attention_heads
        let kvHeads = args.num_key_value_heads

        queries = queries.reshaped(B, L, heads, -1).transposed(0, 2, 1, 3)
        keys = keys.reshaped(B, L, kvHeads, -1).transposed(0, 2, 1, 3)
        values = values.reshaped(B, L, kvHeads, -1).transposed(0, 2, 1, 3)

        if let cache = cache {
            queries = rope.callAsFunction(queries, offset: cache.offset)
            keys = rope.callAsFunction(keys, offset: cache.offset)
        } else {
            queries = rope.callAsFunction(queries, offset: 0)
            keys = rope.callAsFunction(keys, offset: 0)
        }

        if let cache = cache {
            // Every position so far, the ones of this call included.
            (keys, values) = cache.update(keys: keys, values: values)
        }
        let output = MLXFast.scaledDotProductAttention(
            queries: queries,
            keys: keys,
            values: values,
            scale: scale,
            mask: mask
        )
        for probe in probes {
            probe.weights = weights(of: probe, queries: queries, keys: keys, mask: mask)
        }

        let merged = output.transposed(0, 2, 1, 3).reshaped(B, L, -1)
        return wo(merged)
    }

    /// The attention of one head for the newest rows of a call: the softmax of the
    /// scaled products of those queries with every key, taken in single precision
    /// whatever the weights are stored in, under the mask of the call as the kernel
    /// applies it.
    private func weights(
        of probe: AttentionProbe,
        queries: MLXArray,
        keys: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode
    ) -> MLXArray {
        let positions = keys.dim(2)
        let length = queries.dim(2)
        let rows = min(length, probe.newestRows)
        let firstRow = length - rows
        let keyHead = probe.head * args.num_key_value_heads / args.num_attention_heads

        let q = queries[0..<1, probe.head..<(probe.head + 1), firstRow..., 0...].asType(.float32)
        let k = keys[0..<1, keyHead..<(keyHead + 1), 0..., 0...].asType(.float32)
        var scores = MLX.matmul(q * scale, k.transposed(0, 1, 3, 2)).reshaped(rows, positions)

        if let given = mask.masks?.first {
            // An array is broadcast over [batch, heads, rows, positions]. A boolean one
            // is true where a row may attend, and any other is added to the scores.
            let whole = broadcast(given, to: [queries.dim(0), queries.dim(1), length, positions])
            let own = whole[0, probe.head, firstRow..., 0...]
            if given.dtype == .bool {
                scores = MLX.where(own, scores, MLXArray(-Float.infinity))
            } else {
                scores = scores + own.asType(.float32)
            }
        } else if case .causal = mask {
            // The last row of a call sits at the last position, and a row sees its own
            // position and the ones before it.
            let column = MLXArray(Int32(0)..<Int32(positions)).reshaped(1, positions)
            let own = MLXArray(Int32(positions - rows)..<Int32(positions)).reshaped(rows, 1)
            scores = MLX.where(column .> own, MLXArray(-Float.infinity), scores)
        }
        return softmax(scores, axis: -1)
    }
}

private final class MLP: Module {
    let args: LlamaConfig

    @ModuleInfo(key: "gate_proj") var gate_proj: Linear
    @ModuleInfo(key: "down_proj") var down_proj: Linear
    @ModuleInfo(key: "up_proj") var up_proj: Linear

    init(_ args: LlamaConfig) {
        self.args = args
        let dim = args.hidden_size
        let hiddenDim = args.intermediate_size

        self._gate_proj.wrappedValue = Linear(dim, hiddenDim, bias: args.mlp_bias)
        self._down_proj.wrappedValue = Linear(hiddenDim, dim, bias: args.mlp_bias)
        self._up_proj.wrappedValue = Linear(dim, hiddenDim, bias: args.mlp_bias)

        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        down_proj(MLXNN.silu(gate_proj(x)) * up_proj(x))
    }
}

private final class TransformerBlock: Module {
    @ModuleInfo(key: "self_attn") var attention: Attention
    @ModuleInfo(key: "mlp") var mlp: MLP
    @ModuleInfo(key: "input_layernorm") var input_layernorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var post_attention_layernorm: RMSNorm

    init(_ args: LlamaConfig) {
        self._attention.wrappedValue = Attention(args)
        self._mlp.wrappedValue = MLP(args)
        self._input_layernorm.wrappedValue = RMSNorm(
            dimensions: args.hidden_size,
            eps: args.rms_norm_eps
        )
        self._post_attention_layernorm.wrappedValue = RMSNorm(
            dimensions: args.hidden_size,
            eps: args.rms_norm_eps
        )
        super.init()
    }

    func callAsFunction(
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: KVCache?,
        probes: [AttentionProbe] = []
    ) -> MLXArray {
        var r = attention(input_layernorm(x), mask: mask, cache: cache, probes: probes)
        let h = x + r
        r = mlp(post_attention_layernorm(h))
        return h + r
    }
}

final class LlamaModelInner: Module {
    @ModuleInfo(key: "embed_tokens") var embed_tokens: Embedding

    private let layers: [TransformerBlock]
    let norm: RMSNorm

    init(_ args: LlamaConfig) {
        self._embed_tokens.wrappedValue = Embedding(
            embeddingCount: args.vocab_size,
            dimensions: args.hidden_size
        )
        self.layers = (0 ..< args.num_hidden_layers).map { _ in TransformerBlock(args) }
        self.norm = RMSNorm(dimensions: args.hidden_size, eps: args.rms_norm_eps)
        super.init()
    }

    func callAsFunction(
        inputs: MLXArray?,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: [KVCache]?,
        input_embeddings: MLXArray?,
        attention probes: [AttentionProbe] = []
    ) -> MLXArray {
        let h: MLXArray
        if let input_embeddings = input_embeddings {
            h = input_embeddings
        } else if let inputs = inputs {
            h = embed_tokens(inputs)
        } else {
            fatalError("Either inputs or input_embeddings must be provided")
        }

        var hidden = h
        for (i, layer) in layers.enumerated() {
            let own: [AttentionProbe] = probes.isEmpty ? [] : probes.filter { $0.layer == i }
            hidden = layer(hidden, mask: mask, cache: cache?[i], probes: own)
        }
        return norm(hidden)
    }

    func replaceRoPE(_ rope: RoPELayer) {
        for layer in layers {
            layer.attention.rope = rope
        }
    }

    func debugLayer0(
        input_embeddings: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode
    ) -> [String: MLXArray] {
        let layer = layers[0]
        let normed = layer.input_layernorm(input_embeddings)
        let B = input_embeddings.dim(0)
        let L = input_embeddings.dim(1)
        let heads = layer.attention.args.num_attention_heads
        let kvHeads = layer.attention.args.num_key_value_heads

        let qProj = layer.attention.wq(normed)
        let kProj = layer.attention.wk(normed)
        let vProj = layer.attention.wv(normed)

        let q = qProj.reshaped(B, L, heads, -1).transposed(0, 2, 1, 3)
        let k = kProj.reshaped(B, L, kvHeads, -1).transposed(0, 2, 1, 3)
        let v = vProj.reshaped(B, L, kvHeads, -1).transposed(0, 2, 1, 3)

        let qRope = layer.attention.rope.callAsFunction(q, offset: 0)
        let kRope = layer.attention.rope.callAsFunction(k, offset: 0)

        let ropeTestOffset = 3
        let ropeTestInput = MLXArray(
            stride(from: 0, to: layer.attention.args.head_dim * 2, by: 1)
        ).asType(.float32).reshaped([1, 1, 2, layer.attention.args.head_dim])
        let ropeTestOutput = layer.attention.rope.callAsFunction(
            ropeTestInput,
            offset: ropeTestOffset
        )

        let attn = layer.attention(normed, mask: mask, cache: nil)
        let resid = input_embeddings + attn
        let mlpOut = layer.mlp(layer.post_attention_layernorm(resid))
        let out = resid + mlpOut
        return [
            "llama_layer0_input": input_embeddings,
            "llama_layer0_norm": normed,
            "llama_layer0_q_proj": qProj,
            "llama_layer0_k_proj": kProj,
            "llama_layer0_v_proj": vProj,
            "llama_layer0_q": q,
            "llama_layer0_k": k,
            "llama_layer0_v": v,
            "llama_layer0_q_rope": qRope,
            "llama_layer0_k_rope": kRope,
            "llama_rope_test_input": ropeTestInput,
            "llama_rope_test_output": ropeTestOutput,
            "llama_rope_test_offset": MLXArray([Int32(ropeTestOffset)]),
            "llama_layer0_attn": attn,
            "llama_layer0_resid": resid,
            "llama_layer0_mlp": mlpOut,
            "llama_layer0_out": out,
        ]
    }
}

public final class LlamaModel: Module {
    @ModuleInfo(key: "model") var model: LlamaModelInner

    public init(_ args: LlamaConfig) {
        self._model.wrappedValue = LlamaModelInner(args)
        super.init()
    }

    /// - Parameter attention: heads whose attention to read from this call. Each
    ///   probe's `weights` is replaced; the output is the same with or without them.
    public func callAsFunction(
        inputs: MLXArray?,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: [KVCache]?,
        input_embeddings: MLXArray?,
        attention: [AttentionProbe] = []
    ) -> MLXArray {
        model(
            inputs: inputs, mask: mask, cache: cache, input_embeddings: input_embeddings,
            attention: attention
        )
    }

    public func replaceRoPE(_ rope: RoPELayer) {
        model.replaceRoPE(rope)
    }

    public func debugLayer0(
        input_embeddings: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode
    ) -> [String: MLXArray] {
        model.debugLayer0(input_embeddings: input_embeddings, mask: mask)
    }
}

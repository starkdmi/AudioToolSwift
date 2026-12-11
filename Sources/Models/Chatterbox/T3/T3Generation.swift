//
//  T3Generation.swift
//  ChatterboxMLXSwift
//
//  One utterance as T3 generates it, a speech token at a time
//

import Foundation
import MLX
import MLXFast
import MLXNN

/// One utterance in the making: the transformer's cache and the logits for the next
/// speech token.
///
/// It runs the transformer. Which token comes next is the caller's choice:
/// `T3.inference` samples one from `logits` and appends it.
final class T3Generation {
    private let t3: T3
    private let cfgWeight: Float
    private let cache: [KVCache]
    private var hidden: MLXArray

    /// Speech tokens appended so far.
    private(set) var count = 0

    /// Runs the transformer over the conditioning, the text and the start of speech.
    ///
    /// - Parameters:
    ///   - textTokens: `[batch, tokens]`. With `cfgWeight` above zero the batch is the
    ///     same text twice: the first row is what is generated from, and the second,
    ///     its text silenced, guides it.
    ///   - capacity: the most speech tokens that will be appended.
    init(_ t3: T3, cond: inout T3Cond, textTokens: MLXArray, cfgWeight: Float, capacity: Int) {
        self.t3 = t3
        self.cfgWeight = cfgWeight

        let bosToken = MLXArray([t3.hp.start_speech_token], [1, 1])
        let (embeds, _) = t3.prepare_input_embeds(
            t3_cond: &cond,
            text_tokens: textTokens,
            speech_tokens: bosToken,
            cfg_weight: cfgWeight
        )
        var bosEmbed = t3.speech_emb(bosToken)
        if let pos = t3.speech_pos_emb {
            bosEmbed = bosEmbed + pos.getFixedEmbedding(0)
        }
        if cfgWeight > 0.0 {
            bosEmbed = MLX.concatenated([bosEmbed, bosEmbed], axis: 0)
        }
        let inputEmbeddings = MLX.concatenated([embeds, bosEmbed], axis: 1)

        // Pre-allocate KV cache to avoid dynamic growth during generation
        let maxCacheSize = inputEmbeddings.dim(1) + capacity + 16  // buffer for safety
        cache = (0..<t3.cfg.num_hidden_layers).map { _ in KVCacheSimple(maxSize: maxCacheSize) as KVCache }

        hidden = t3.tfmr(
            inputs: nil,
            mask: .causal,
            cache: cache,
            input_embeddings: inputEmbeddings
        )
    }

    /// Logits for the next speech token, `[1, vocabulary]`: under guidance, the two
    /// rows combined.
    var logits: MLXArray {
        let lastIndex = hidden.dim(1) - 1
        let logits = t3.speech_head(hidden[0..., lastIndex..<lastIndex + 1, 0...]).squeezed(axis: 1)

        if cfgWeight > 0.0 && logits.dim(0) > 1 {
            let condLogits = logits[0..<1, 0...]
            let uncondLogits = logits[1..<2, 0...]
            return condLogits + cfgWeight * (condLogits - uncondLogits)
        }
        return logits[0..<1, 0...]
    }

    /// Takes `token` as the next speech token and runs the transformer over it.
    func append(_ token: Int) {
        count += 1
        var embed = t3.speech_emb(MLXArray([token], [1, 1]))
        if let pos = t3.speech_pos_emb {
            embed = embed + pos.getFixedEmbedding(count)
        }
        if cfgWeight > 0.0 {
            embed = MLX.concatenated([embed, embed], axis: 0)
        }

        hidden = t3.tfmr(
            inputs: nil,
            mask: .none,
            cache: cache,
            input_embeddings: embed
        )
    }
}

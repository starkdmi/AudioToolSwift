//
//  ChatterboxAttentionProbeTests.swift
//  AudioToolMLXIntegrationTests
//
//  Reading one attention head of Chatterbox's transformer while it runs
//

import XCTest
import AudioToolTestSupport
import MLX
import MLXNN
import MLXRandom
@testable import ChatterboxMLXSwift

/// Hermetic: a transformer of two small layers with the weights it is created with.
///
/// The transformer takes its attention in a fused kernel that returns no weights, so
/// an `AttentionProbe` has them computed again for one head. These tests hold that
/// second computation to the head's own queries and keys, check that a pass at a time
/// through a cache reads what one pass over everything reads, and that reading
/// changes nothing.
final class ChatterboxAttentionProbeTests: MLXTestCase {

    private static let hiddenSize = 16
    private static let headSize = 4
    private static let length = 10

    private func transformer() -> LlamaModel {
        MLXRandom.seed(20)
        let model = LlamaModel(LlamaConfig(
            model_type: "llama",
            vocab_size: 8,
            hidden_size: Self.hiddenSize,
            num_hidden_layers: 2,
            intermediate_size: 32,
            num_attention_heads: 4,
            num_key_value_heads: 4,
            head_dim: Self.headSize,
            max_position_embeddings: 64,
            rms_norm_eps: 1e-5,
            rope_theta: 10000,
            rope_traditional: true,
            attention_bias: false,
            mlp_bias: false,
            tie_word_embeddings: false
        ))
        model.train(false)
        return model
    }

    /// Two sequences of ten positions that have nothing in common.
    private func embeddings() -> MLXArray {
        let count = 2 * Self.length * Self.hiddenSize
        let values = (0..<count).map { index -> Float in
            let sequence = Double(index / (Self.length * Self.hiddenSize))
            let angle: Double = 0.37 * Double(index) + 1.9 * sequence
            return Float(2 * sin(angle))
        }
        return MLXArray(values, [2, Self.length, Self.hiddenSize])
    }

    /// A probe's weights as rows of plain numbers.
    private func rows(of probe: AttentionProbe) throws -> [[Float]] {
        let weights = try XCTUnwrap(probe.weights)
        let width = weights.dim(1)
        let values = weights.asArray(Float.self)
        return stride(from: 0, to: values.count, by: width).map { Array(values[$0..<($0 + width)]) }
    }

    private func assertEqual(
        _ row: [Float], _ expected: [Float], accuracy: Float, _ what: String,
        file: StaticString = #filePath, line: UInt = #line
    ) {
        XCTAssertEqual(row.count, expected.count, what, file: file, line: line)
        guard row.count == expected.count else { return }
        for (index, value) in row.enumerated() {
            XCTAssertEqual(
                value, expected[index], accuracy: accuracy, "\(what), position \(index)",
                file: file, line: line)
        }
    }

    // MARK: - What a probe holds

    /// Layer 0's queries and keys are what `debugLayer0` returns, so the attention of
    /// one of its heads can be written out: the softmax, over the positions up to a
    /// row's own, of the products of its query with their keys, scaled by one over
    /// the root of the head size.
    func testARowIsTheSoftmaxOfItsHeadsScores() throws {
        let model = transformer()
        let input = embeddings()
        let head = 1
        let kept = 3

        let probe = AttentionProbe(layer: 0, head: head, newestRows: kept)
        _ = model(inputs: nil, mask: .causal, cache: nil, input_embeddings: input, attention: [probe])
        let read = try rows(of: probe)
        XCTAssertEqual(read.count, kept)
        guard read.count == kept else { return }

        let layer = model.debugLayer0(input_embeddings: input, mask: .causal)
        let queries = try XCTUnwrap(layer["llama_layer0_q_rope"])[0, head].asArray(Float.self)
        let keys = try XCTUnwrap(layer["llama_layer0_k_rope"])[0, head].asArray(Float.self)
        let scale = 1 / Double(Self.headSize).squareRoot()

        for row in 0..<kept {
            let own = Self.length - kept + row
            var scores = [Double](repeating: 0, count: own + 1)
            for position in 0...own {
                var product = 0.0
                for component in 0..<Self.headSize {
                    let query = Double(queries[own * Self.headSize + component])
                    let key = Double(keys[position * Self.headSize + component])
                    product += query * key
                }
                scores[position] = scale * product
            }
            let highest: Double = scores.max() ?? 0
            let weights: [Double] = scores.map { exp($0 - highest) }
            let total: Double = weights.reduce(0, +)
            var expected = [Float](repeating: 0, count: Self.length)
            for position in 0...own {
                expected[position] = Float(weights[position] / total)
            }
            assertEqual(read[row], expected, accuracy: 1e-5, "row \(row)")
            // Nothing after a row's own position, exactly.
            XCTAssertEqual(Array(read[row][(own + 1)...]), Array(expected[(own + 1)...]))
        }
    }

    /// The first seven positions in one pass and three more one at a time, as the
    /// sampling loop runs, against all ten in one pass without a cache. The stepped
    /// run is a batch of two and the other is the first sequence alone, so this also
    /// holds a probe to reading the first sequence of a batch and nothing of the
    /// second.
    func testSteppingThroughACacheReadsWhatOnePassReads() throws {
        let model = transformer()
        let input = embeddings()
        let prefix = 7
        let heads = [(layer: 0, head: 1), (layer: 1, head: 3)]

        // Rows for positions 5 to 9.
        let whole = heads.map { AttentionProbe(layer: $0.layer, head: $0.head, newestRows: 5) }
        _ = model(
            inputs: nil, mask: .causal, cache: nil,
            input_embeddings: input[0..<1, 0..., 0...], attention: whole)
        let expected = try whole.map { try rows(of: $0) }

        let stepped = heads.map { AttentionProbe(layer: $0.layer, head: $0.head, newestRows: 2) }
        let cache = (0..<2).map { _ in KVCacheSimple() as KVCache }
        _ = model(
            inputs: nil, mask: .causal, cache: cache,
            input_embeddings: input[0..., 0..<prefix, 0...], attention: stepped)
        for (index, probe) in stepped.enumerated() {
            let read = try rows(of: probe)
            XCTAssertEqual(read.count, 2)
            guard read.count == 2 else { return }
            // Positions 5 and 6, which in the whole pass see nothing from 7 on.
            for row in 0..<2 {
                assertEqual(
                    read[row], Array(expected[index][row][..<prefix]), accuracy: 1e-5,
                    "first pass, head \(index), row \(row)")
                let total: Float = read[row].reduce(0, +)
                XCTAssertEqual(total, 1, accuracy: 1e-5)
            }
        }

        for position in prefix..<Self.length {
            _ = model(
                inputs: nil, mask: .none, cache: cache,
                input_embeddings: input[0..., position..<(position + 1), 0...], attention: stepped)
            for (index, probe) in stepped.enumerated() {
                let read = try rows(of: probe)
                XCTAssertEqual(read.count, 1)
                guard read.count == 1 else { return }
                assertEqual(
                    read[0], Array(expected[index][position - 5][...position]), accuracy: 1e-5,
                    "position \(position), head \(index)")
                let total: Float = read[0].reduce(0, +)
                XCTAssertEqual(total, 1, accuracy: 1e-5)
            }
        }
    }

    // MARK: - What a probe leaves alone

    func testReadingAttentionLeavesTheOutputAsItWas() {
        let model = transformer()
        let input = embeddings()
        let probes = [
            AttentionProbe(layer: 0, head: 1, newestRows: 2),
            AttentionProbe(layer: 1, head: 3, newestRows: 2),
        ]

        let plain = model(inputs: nil, mask: .causal, cache: nil, input_embeddings: input)
        let read = model(
            inputs: nil, mask: .causal, cache: nil, input_embeddings: input, attention: probes)
        XCTAssertEqual(read.asArray(Float.self), plain.asArray(Float.self))

        let plainCache = (0..<2).map { _ in KVCacheSimple() as KVCache }
        let readCache = (0..<2).map { _ in KVCacheSimple() as KVCache }
        let cached = model(inputs: nil, mask: .causal, cache: plainCache, input_embeddings: input)
        let cachedRead = model(
            inputs: nil, mask: .causal, cache: readCache, input_embeddings: input, attention: probes)
        XCTAssertEqual(cachedRead.asArray(Float.self), cached.asArray(Float.self))
    }
}

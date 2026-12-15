//
//  MossFormer2SENormTests.swift
//  AudioToolMLXIntegrationTests
//
//  Channel and closing layer normalization in MossFormer2 SE
//

import XCTest
import AudioToolTestSupport
@preconcurrency import MLX
@preconcurrency import MLXNN
@testable import Mossformer2MLXSwift

/// Both tests use low-variance frames to expose differences in epsilon
/// without loading a checkpoint.
final class MossFormer2SENormTests: MLXTestCase {

    func testGatedFSMNChannelNormsUsePyTorchLayerNormEpsilon() {
        // Zero mean and variance 1e-6 make the upstream epsilon visible.
        let block = GatedFSMNBlock(dim: 4, innerChannels: 4)
        let values: [Float] = [-0.001, 0.001, -0.001, 0.001]
        let input = MLXArray(values).reshaped(1, 1, 4)
        let denominator = Float(1e-6 + 1e-5).squareRoot()
        for (name, norm) in [("norm1", block.norm1), ("norm2", block.norm2)] {
            let output = norm(input).asArray(Float.self)
            XCTAssertEqual(output.count, values.count, name)
            for (actual, value) in zip(output, values) {
                XCTAssertEqual(actual, value / denominator, accuracy: 1e-6, name)
            }
        }
    }

    // The reference closes both transformer variants with nn.LayerNorm(d_model, eps=1e-6).
    func testClosingLayerNormUsesTheReferenceEpsilon() {
        let dimensions = 8
        // k - 3.5 for k in 0..<8 has a mean of zero and a variance of 5.25.
        let step = (1e-6 / 5.25).squareRoot()
        let values: [Float] = (0..<dimensions).map { Float((Double($0) - 3.5) * step) }
        let scale = 1 / (2e-6).squareRoot()
        let expected: [Float] = values.map { Float(Double($0) * scale) }
        let input = MLXArray(values).reshaped(1, 1, dimensions)

        let closing: [(String, LayerNorm)] = [
            ("MossFormerM", MossFormerM(numBlocks: 1, dModel: dimensions).norm),
            ("MossFormerM2", MossFormerM2(numBlocks: 1, dModel: dimensions).norm),
        ]
        for (name, norm) in closing {
            XCTAssertEqual(norm.eps, 1e-6, name)
            let output = norm(input).asArray(Float.self)
            XCTAssertEqual(output.count, expected.count, name)
            for (value, wanted) in zip(output, expected) {
                XCTAssertEqual(value, wanted, accuracy: 1e-3, name)
            }
        }
    }
}

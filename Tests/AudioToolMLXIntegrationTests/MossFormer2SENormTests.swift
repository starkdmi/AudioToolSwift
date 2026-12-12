//
//  MossFormer2SENormTests.swift
//  AudioToolMLXIntegrationTests
//
//  The normalization that closes MossFormer2 SE's transformer blocks
//

import XCTest
import AudioToolTestSupport
import MLX
import MLXNN
@testable import Mossformer2MLXSwift

/// Hermetic: no checkpoint, no network.
///
/// `MossFormerM` and `MossFormerM2` end in the layer the reference declares as
/// `nn.LayerNorm(d_model, eps=1e-6)`. The epsilon is added to a frame's variance
/// across channels before the square root, so it shows where that variance is about
/// as small as the epsilon. The input here has a variance of exactly 1e-6: the layer
/// divides by the square root of 2e-6, and would divide by that of 1.01e-6, and
/// return values 1.4 times larger, with the 1e-8 these blocks used to carry.
final class MossFormer2SENormTests: MLXTestCase {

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

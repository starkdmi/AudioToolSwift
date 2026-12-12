//
//  MossFormer2SEDirectDurationTests.swift
//  AudioToolMLXIntegrationTests
//
//  How long an input MossFormer2 SE takes in one pass. No weights needed.
//

import XCTest
import AudioToolCore
@testable import AudioToolMLX

/// ``MossFormer2SE48KProvider/maxDirectDuration`` as a provider is built with it.
///
/// ClearerVoice-Studio decodes up to 20 s in one pass (`one_time_decode_length`) and
/// works in 4 s windows past that. The provider used to work in windows from 4 s, so
/// an input between the two was not enhanced the way the reference enhances it.
///
/// Not an `IntegrationTestCase`: constructing a provider does not load weights. What
/// the limit does to the audio is in `MossFormer2DirectDurationIntegrationTests`,
/// which needs the model.
final class MossFormer2SEDirectDurationTests: XCTestCase {

    func testDefaultIsTheReferencesOnePassLength() {
        XCTAssertEqual(MossFormer2SE48KProvider.referenceDirectDuration, 20)
        XCTAssertEqual(MossFormer2SE48KProvider(precision: .fp16).maxDirectDuration, 20)
        XCTAssertEqual(MossFormer2SE48KProvider(weightsPath: "/nonexistent").maxDirectDuration, 20)
        XCTAssertEqual(MLXProviders.mossformer2SE48K().maxDirectDuration, 20)
        XCTAssertEqual(MLXProviders.mossformer2SE48K(weightsPath: "/nonexistent").maxDirectDuration, 20)
    }

    /// The initializers and factory functions that take no limit are still there by
    /// their own names, for code that refers to them without calling them.
    func testEntryPointsWithoutALimitKeepTheirNames() {
        let byPrecision: (ModelPrecision) -> MossFormer2SE48KProvider = MossFormer2SE48KProvider.init(precision:)
        let byPath: (String) -> MossFormer2SE48KProvider = MossFormer2SE48KProvider.init(weightsPath:)
        let factoryByPrecision: (ModelPrecision) -> MossFormer2SE48KProvider = MLXProviders.mossformer2SE48K(precision:)
        let factoryByPath: (String) -> MossFormer2SE48KProvider = MLXProviders.mossformer2SE48K(weightsPath:)
        XCTAssertEqual(byPrecision(.fp16).maxDirectDuration, 20)
        XCTAssertEqual(byPath("/nonexistent").maxDirectDuration, 20)
        XCTAssertEqual(factoryByPrecision(.fp32).maxDirectDuration, 20)
        XCTAssertEqual(factoryByPath("/nonexistent").maxDirectDuration, 20)
    }

    func testCompletionIsTheDefaultAndUpstreamIsSelectable() {
        XCTAssertEqual(MLXProviders.mossformer2SE48K().tailPolicy, .complete)
        XCTAssertEqual(MossFormer2SE48KProvider(weightsPath: "/nonexistent").tailPolicy, .complete)
        XCTAssertEqual(MLXProviders.mossformer2SE48K(tailPolicy: .upstream).tailPolicy, .upstream)
        let exact = MLXProviders.mossformer2SE48K(weightsPath: "/nonexistent", tailPolicy: .upstream)
        XCTAssertEqual(exact.tailPolicy, .upstream)
        XCTAssertEqual(exact.maxDirectDuration, 20)
    }

    func testAShorterLimitIsKept() {
        XCTAssertEqual(MossFormer2SE48KProvider(maxDirectDuration: 4).maxDirectDuration, 4)
        XCTAssertEqual(
            MossFormer2SE48KProvider(weightsPath: "/nonexistent", maxDirectDuration: 7.5).maxDirectDuration, 7.5)
        XCTAssertEqual(MLXProviders.mossformer2SE48K(maxDirectDuration: 4).maxDirectDuration, 4)
        XCTAssertEqual(
            MLXProviders.mossformer2SE48K(weightsPath: "/nonexistent", maxDirectDuration: 4).maxDirectDuration, 4)
        // Nothing in one pass: every input is chunked.
        XCTAssertEqual(MossFormer2SE48KProvider(maxDirectDuration: 0).maxDirectDuration, 0)
    }

    /// Past 20 s the model's own pipeline works in windows too, so a longer limit
    /// would hand the chunking to it. The provider keeps it.
    func testLimitStaysWithinTheReferences() {
        XCTAssertEqual(MossFormer2SE48KProvider(maxDirectDuration: 60).maxDirectDuration, 20)
        XCTAssertEqual(MossFormer2SE48KProvider(maxDirectDuration: .infinity).maxDirectDuration, 20)
        XCTAssertEqual(MossFormer2SE48KProvider(maxDirectDuration: -1).maxDirectDuration, 0)
        XCTAssertEqual(MossFormer2SE48KProvider(maxDirectDuration: -.infinity).maxDirectDuration, 0)
        XCTAssertEqual(MossFormer2SE48KProvider(maxDirectDuration: .nan).maxDirectDuration, 20)
    }

    /// One pass holds more the longer its input, and the residency manager admits a
    /// model against what it may hold: the estimate for chunks, and 135 MB more for
    /// every second of one pass past the 4 s of a chunk.
    func testMemoryEstimateFollowsTheLimit() {
        let chunkedSingle = MossFormer2SE48KProvider(precision: .fp32, maxDirectDuration: 4)
        let chunkedHalf = MossFormer2SE48KProvider(precision: .fp16, maxDirectDuration: 4)
        XCTAssertEqual(chunkedSingle.estimatedMemoryBytes, 1_150_000_000)
        XCTAssertEqual(chunkedHalf.estimatedMemoryBytes, 1_000_000_000)
        // A limit under the length of a chunk still holds a chunk.
        XCTAssertEqual(MossFormer2SE48KProvider(maxDirectDuration: 0).estimatedMemoryBytes, 1_150_000_000)

        XCTAssertEqual(MossFormer2SE48KProvider(maxDirectDuration: 10).estimatedMemoryBytes, 1_960_000_000)
        XCTAssertEqual(MossFormer2SE48KProvider().estimatedMemoryBytes, 3_310_000_000)
        XCTAssertEqual(MossFormer2SE48KProvider(precision: .fp16).estimatedMemoryBytes, 3_160_000_000)
    }
}

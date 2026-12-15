//
//  MossFormer2ParityTests.swift
//  AudioToolMLXIntegrationTests
//
//  Activation precision and a single FP32 pass with Kaldi dither disabled.
//

import XCTest
import AudioToolTestSupport
@preconcurrency import MLX
@testable import Mossformer2MLXSwift

final class MossFormer2SEActivationTests: MLXTestCase {
    func testSiLUPreservesSmallNegativeOutputs() {
        // Feed known logits through the real block. Its zero-initialized
        // depthwise kernel leaves the SiLU output on the residual path.
        let logits: [Float] = [-20, -16, -12, -8, -6, -4, 0, 4]
        let block = FFConvM(dimIn: 8, dimOut: logits.count)
        block.linear.update(parameters: .unflattened([
            "weight": MLXArray.zeros([logits.count, 8]),
            "bias": MLXArray(logits),
        ]))
        let actual = block(MLXArray.ones([1, 1, 8])).asArray(Float.self)
        XCTAssertEqual(actual.count, logits.count)
        for (x, y) in zip(logits, actual) {
            let expected = Float(Double(x) / (1 + exp(-Double(x))))
            XCTAssertEqual(y, expected, accuracy: abs(expected) * 1e-6, "SiLU at \(x)")
        }
    }
}

extension MossFormer2LongAudioModelTests {
    func testSEStagesAgainstPyTorch() async throws {
        let pipeline = try await loadPipeline()
        let args = pipeline.configuration.args
        var state: UInt32 = 42
        let samples: [Float] = (0..<48_000).map { i in
            state = 1_664_525 &* state &+ 1_013_904_223
            let noise = (Double(state >> 16) - 32_768) / 1_048_576
            let phase = 2 * Double.pi * Double(i) / 48_000
            return Float(noise + 0.2 * sin(220 * phase) + 0.08 * sin(441 * phase))
        }
        let scaled = MLXArray(samples) * MossFormer2Pipeline.MAX_WAV_VALUE
        let banks = try MossFormer2Pipeline.filterbanks(
            scaled, args: args.fbankArgs, ditherSamples: MLXArray.zeros([121, args.winLen]))
        let features = try MossFormer2Pipeline.features(from: banks)
        XCTAssertEqual(features.shape, [1, 121, 180])
        checkSNR(features, against: Self.referenceFeatures, minimum: 110, stage: "features")

        let mask = try XCTUnwrap(pipeline.model(features).last)
        XCTAssertEqual(mask.shape, [1, 121, 961])
        checkSNR(mask, against: Self.referenceMask, minimum: 80, stage: "mask")

        let wave = pipeline.synthesize(scaledAudio: scaled, mask: mask, args: args).enhanced
        XCTAssertEqual(wave.shape, [samples.count])
        checkSNR(wave, against: Self.referenceWave, minimum: 80, stage: "waveform")
    }

    private func checkSNR(_ array: MLXArray, against reference: [Double], minimum: Double, stage: String) {
        let values = array.asArray(Float.self)
        XCTAssertTrue(values.allSatisfy(\.isFinite), stage)
        guard !values.isEmpty else { return XCTFail("Empty \(stage)") }
        var power = 0.0
        var error = 0.0
        for (i, expected) in reference.enumerated() {
            let index = i * (values.count - 1) / (reference.count - 1)
            let delta = Double(values[index]) - expected
            power += expected * expected
            error += delta * delta
        }
        let snr = 10 * log10(power / max(error, 1e-30))
        print("SE \(stage) sampled SNR \(snr) dB")
        XCTAssertGreaterThan(snr, minimum, stage)
    }

    // ClearerVoice-Studio 6b3774d, torch and torchaudio 2.6.0, CPU. Every array
    // samples 64 positions evenly across the flattened tensor, including both ends.
    // This diagnostic disables dither. The full waveform test uses upstream defaults.
    private static let referenceFeatures: [Double] = [
        13.7910013, 0.0456581116, 0.0111949537, -0.0273205582, -0.000801734976,
        0.0367065445, 0.152917102, -0.145036697, -0.226880074, 23.7846909,
        21.5237656, 18.893034, 19.7549171, 0.0176683422, -0.00207443396,
        0.00563240191, 0.0273573156, -0.0366970077, -0.0302478783, -0.00532608014,
        -0.46426487, 24.6825676, 23.1550922, 20.4786854, 17.8048496,
        19.675396, -0.024691809, -0.0639598817, -0.0558567457, -0.025823731,
        -0.2102108, -0.075554274, -0.0139984135, 0.00838355999, 24.0375347,
        21.830349, 18.940958, 16.293314, -0.0282019787, -0.0389923863,
        -0.0929871351, -0.0704210922, 0.13976936, -0.0287673958, 0.0465812683,
        0.0741317719, -0.000101089478, 23.4777679, 21.0707378, 17.0764828,
        22.6627884, -0.0133052068, -0.0370607004, 0.0179574583, -0.00288837426,
        0.0370037071, -0.0456165299, 0.132979959, -0.098780632, 24.5312805,
        22.0846729, 19.4642391, 16.3712616, 0.00536506623
    ]
    private static let referenceMask: [Double] = [
        0.93184936, 0.153414294, 0.430477828, 0.547058821, 0.580347538,
        0.446442336, 0.393919021, 0.389023989, 0.32425639, 0.357098281,
        0.351869911, 0.396391511, 0.371177256, 0.194063649, 0.141333312,
        0.441269785, 0.383863628, 0.396784842, 0.30511272, 0.302155942,
        0.293711871, 0.27980274, 0.337830573, 0.308532953, 0.277950525,
        0.30045101, 0.174830914, 0.320636004, 0.383818656, 0.382764429,
        0.33699894, 0.284901798, 0.295413166, 0.256831735, 0.26809144,
        0.318430752, 0.337603927, 0.352081865, 0.202354148, 0.189561248,
        0.393593013, 0.366282821, 0.348400712, 0.29291153, 0.281420231,
        0.265735418, 0.232356772, 0.273695707, 0.293755174, 0.368082881,
        0.286986023, 0.180162504, 0.313585639, 0.577848434, 0.484568685,
        0.464570284, 0.394491285, 0.385277689, 0.346930891, 0.356284469,
        0.416693211, 0.350126922, 0.287869751, 0.154819131
    ]
    private static let referenceWave: [Double] = [
        0.0492805354, 0.000571888289, -0.00841622986, -0.00104586128, -0.00575976446,
        0.0099170357, 0.00577424141, -0.000357128272, -0.010336346, 0.00615542708,
        -0.00323300972, -0.00367416069, -0.0159633644, 0.0170126371, -0.00660699885,
        0.00961827673, -0.00674755219, 0.00854921807, -0.00576553261, 0.00936496258,
        -0.020807704, 0.023124503, -0.0181651507, 0.0102981124, -0.0252571106,
        0.0198534355, -0.0280764028, 0.0186404884, -0.0234295279, 0.017165415,
        -0.0204799157, 0.00444251671, -0.0133033469, 0.00790978875, -0.00752071198,
        0.018743692, -0.00662655709, 0.00661734305, -0.00640908722, 0.00664712628,
        -0.0190840159, 0.0115728332, -0.0176159684, 0.0114857731, -0.00845293514,
        0.0154408729, -0.00264372677, 0.0140753593, 0.00121586269, -0.00140658428,
        -0.0123465694, -0.00393065717, 0.00127060362, -0.00388247287, -0.00855195895,
        -0.00637758709, -0.000366600667, 0.000353066367, 0.00124038849, 0.00738568651,
        -0.0144040175, 0.00914952345, -0.00545229809, -0.0425472148
    ]
}

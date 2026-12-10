//
//  AudioChunkingTests.swift
//  AudioToolTests
//
//  Unit tests for AudioChunking
//

import Testing
import Foundation
@testable import AudioToolCore

@Suite("Audio Chunking")
struct AudioChunkingTests {
    
    // MARK: - Split Tests
    
    @Test("Split creates correct number of chunks")
    func testSplitChunkCount() {
        let config = ChunkingConfig(chunkDuration: 1.0, overlapRatio: 0.25, blendingStrategy: .triangular, sampleRate: 16000)
        let chunker = AudioChunker(config: config)
        
        // 4s audio, 1s chunks, 0.25 overlap = stride of 0.75s = ~6 chunks
        let samples = [Float](repeating: 1.0, count: 64000) // 4s
        let chunks = chunker.split(samples)
        
        #expect(chunks.count >= 5)
        #expect(chunks.first?.isFirst == true)
        #expect(chunks.last?.isLast == true)
    }
    
    @Test("Split handles audio shorter than chunk size")
    func testSplitShortAudio() {
        let config = ChunkingConfig(chunkDuration: 2.0, overlapRatio: 0.25, blendingStrategy: .triangular, sampleRate: 16000)
        let chunker = AudioChunker(config: config)
        
        let samples = [Float](repeating: 1.0, count: 16000) // 1s < 2s chunk
        let chunks = chunker.split(samples)
        
        #expect(chunks.count == 1)
        #expect(chunks[0].isFirst == true)
        #expect(chunks[0].isLast == true)
    }
    
    // MARK: - Reassemble Tests
    
    @Test("No overlap reassembly preserves length")
    func testNoOverlapReassembly() {
        let config = ChunkingConfig(chunkDuration: 1.0, overlapRatio: 0.0, blendingStrategy: .none, sampleRate: 16000)
        let chunker = AudioChunker(config: config)
        
        let samples = [Float](repeating: 1.0, count: 48000) // 3s
        let chunks = chunker.split(samples)
        let reassembled = chunker.reassemble(chunks, originalLength: samples.count)
        
        #expect(reassembled.count == samples.count)
    }
    
    @Test("Discard edges reassembly preserves length")
    func testDiscardEdgesReassembly() {
        let config = ChunkingConfig(chunkDuration: 1.0, overlapRatio: 0.25, blendingStrategy: .discardEdges, sampleRate: 16000)
        let chunker = AudioChunker(config: config)
        
        let samples = [Float](repeating: 1.0, count: 48000) // 3s
        let chunks = chunker.split(samples)
        let reassembled = chunker.reassemble(chunks, originalLength: samples.count)
        
        #expect(reassembled.count == samples.count)
    }
    
    @Test("Triangular reassembly preserves length")
    func testTriangularReassembly() {
        let config = ChunkingConfig(chunkDuration: 1.0, overlapRatio: 0.25, blendingStrategy: .triangular, sampleRate: 16000)
        let chunker = AudioChunker(config: config)
        
        let samples = [Float](repeating: 1.0, count: 48000) // 3s
        let chunks = chunker.split(samples)
        let reassembled = chunker.reassemble(chunks, originalLength: samples.count)
        
        #expect(reassembled.count == samples.count)
    }
    
    @Test("Hann window reassembly preserves length")
    func testHannReassembly() {
        let config = ChunkingConfig(chunkDuration: 1.0, overlapRatio: 0.5, blendingStrategy: .hann, sampleRate: 16000)
        let chunker = AudioChunker(config: config)
        
        let samples = [Float](repeating: 1.0, count: 48000) // 3s
        let chunks = chunker.split(samples)
        let reassembled = chunker.reassemble(chunks, originalLength: samples.count)
        
        #expect(reassembled.count == samples.count)
    }
    
    // MARK: - Roundtrip Tests
    
    @Test("Identity roundtrip with no processing")
    func testIdentityRoundtrip() {
        let config = ChunkingConfig(chunkDuration: 1.0, overlapRatio: 0.0, blendingStrategy: .none, sampleRate: 16000)
        let chunker = AudioChunker(config: config)
        
        // Create sine wave
        let samples: [Float] = (0..<32000).map { i in
            sin(Float(i) * 0.1)
        }
        
        let chunks = chunker.split(samples)
        let reassembled = chunker.reassemble(chunks, originalLength: samples.count)
        
        // Should be identical for no overlap
        var maxError: Float = 0
        for i in 0..<samples.count {
            maxError = max(maxError, abs(samples[i] - reassembled[i]))
        }
        
        #expect(maxError < 1e-6, "Perfect reconstruction expected for no overlap")
    }

    @Test("Every blending strategy identity-reassembles a constant tail")
    func testEveryStrategyIdentityRoundtrip() {
        let strategies: [ChunkBlendingStrategy] = [.none, .hann, .triangular, .discardEdges]
        let samples = [Float](repeating: 0.5, count: 2_350)

        for strategy in strategies {
            let overlap: Float = strategy == .none ? 0 : 0.5
            let config = ChunkingConfig(
                chunkDuration: 1,
                overlapRatio: overlap,
                blendingStrategy: strategy,
                sampleRate: 1_000
            )
            let chunker = AudioChunker(config: config)
            let chunks = chunker.split(samples)
            let output = chunker.reassemble(chunks, originalLength: samples.count)

            #expect(output == samples, "\(strategy) did not reconstruct its own chunks")
            #expect(chunks.last?.startIndex == 2_000,
                    "tail metadata should identify the first sample stored in the chunk")
        }
    }
    
    // MARK: - Discard-edges chunk loop

    /// The loop the MLX enhancers run: chunks every `stride` samples for as long as
    /// ``ChunkingConfig/discardEdgesNeedsChunk(at:totalLength:chunkSamples:strideSamples:)``
    /// asks for one, each keeping its middle. Returns how many chunks wrote each
    /// output sample, and the chunk starts.
    private func discardEdgesCoverage(
        length: Int, chunk: Int, stride: Int
    ) -> (writes: [Int], starts: [Int]) {
        let giveUp = (chunk - stride) / 2
        var writes = [Int](repeating: 0, count: length)
        var starts: [Int] = []
        var start = 0
        while ChunkingConfig.discardEdgesNeedsChunk(
            at: start, totalLength: length, chunkSamples: chunk, strideSamples: stride
        ) {
            let from = start == 0 ? 0 : start + giveUp
            let to = min(start + chunk - giveUp, length)
            for index in from..<max(from, to) { writes[index] += 1 }
            starts.append(start)
            start += stride
        }
        return (writes, starts)
    }

    /// Chunk and stride pairs: the enhancers' 4 s at 25% scaled down, an odd overlap,
    /// a 50% overlap and none.
    private static let chunkLayouts = [(400, 300), (401, 300), (400, 200), (300, 300)]

    @Test("Every sample of every length is written by the discard-edges loop")
    func discardEdgesLoopCoversEveryLength() {
        for (chunk, stride) in Self.chunkLayouts {
            for length in 1...(4 * chunk) {
                let coverage = discardEdgesCoverage(length: length, chunk: chunk, stride: stride)
                let unwritten = coverage.writes.firstIndex(of: 0)
                #expect(unwritten == nil,
                        "\(chunk)/\(stride): sample \(unwritten ?? -1) of \(length) is never written")
            }
        }
    }

    /// The rule asks for the chunks that are needed and no others: the last one
    /// requested still has a sample of its own to contribute.
    @Test("The discard-edges loop stops at the first chunk with nothing to add")
    func discardEdgesLoopRequestsNoIdleChunk() {
        for (chunk, stride) in Self.chunkLayouts {
            let giveUp = (chunk - stride) / 2
            for length in 1...(4 * chunk) {
                let starts = discardEdgesCoverage(length: length, chunk: chunk, stride: stride).starts
                let last = starts[starts.count - 1]
                #expect(last == 0 || last + giveUp < length,
                        "\(chunk)/\(stride): the chunk at \(last) adds nothing to \(length) samples")
                if starts.count > 1 {
                    let previousEnd = last - stride + chunk - giveUp
                    #expect(previousEnd < length,
                            "\(chunk)/\(stride): \(length) samples were complete before the chunk at \(last)")
                }
            }
        }
    }

    /// The lengths the old condition, `start + overlap <= length`, cut short: those
    /// leaving between half an overlap and a whole one after the last stride.
    @Test("Lengths that used to end in zeros get their last chunk")
    func discardEdgesLoopReachesTheEnd() {
        // 4 s chunks at 25%, 48 kHz: 9.9 s is three strides and 0.9 s.
        let chunk = 192_000
        let stride = 144_000
        let length = 475_200
        var starts: [Int] = []
        var start = 0
        while ChunkingConfig.discardEdgesNeedsChunk(
            at: start, totalLength: length, chunkSamples: chunk, strideSamples: stride
        ) {
            starts.append(start)
            start += stride
        }
        #expect(starts == [0, 144_000, 288_000, 432_000])
        // Without the fourth, the third's kept range ends 19,200 samples early.
        #expect(288_000 + chunk - 24_000 == length - 19_200)
    }

    @Test("Audio shorter than the overlap is still processed, and no audio is not")
    func discardEdgesLoopAtTheLimits() {
        #expect(ChunkingConfig.discardEdgesNeedsChunk(
            at: 0, totalLength: 1, chunkSamples: 64_000, strideSamples: 48_000))
        #expect(!ChunkingConfig.discardEdgesNeedsChunk(
            at: 0, totalLength: 0, chunkSamples: 64_000, strideSamples: 48_000))
        #expect(!ChunkingConfig.discardEdgesNeedsChunk(
            at: 48_000, totalLength: 8_000, chunkSamples: 64_000, strideSamples: 48_000))
    }

    // MARK: - Preset Config Tests

    @Test("Preset configs have correct parameters")
    func testPresetConfigs() {
        let demucs = ChunkingConfig.demucs()
        #expect(demucs.chunkDuration == 7.8)
        #expect(demucs.overlapRatio == 0.25)
        
        let frcrn = ChunkingConfig.frcrnSE16K()
        #expect(frcrn.chunkDuration == 4.0)
        #expect(frcrn.overlapRatio == 0.25)
        
        let ganSE = ChunkingConfig.ganSECoreML()
        #expect(ganSE.chunkDuration == 1.594)
        #expect(ganSE.overlapRatio == 0.0)
        
        // 25%, not 50%: `generate.py` advances by `int(window * 0.75)`. The 0.75
        // is the stride, so the overlap is the remaining quarter. This asserted
        // 0.5 while the reference said 0.25, which is how the divergence survived.
        let sr48k = ChunkingConfig.mossformer2SR48K()
        #expect(sr48k.chunkDuration == 4.0)
        #expect(sr48k.overlapRatio == 0.25)
        #expect(sr48k.blendingStrategy == .discardEdges)
    }
}

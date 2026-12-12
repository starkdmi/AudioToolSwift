import Foundation
import AudioUtils
import MLX

// MARK: - Batch Processing Extension for MossFormer2Pipeline

extension MossFormer2Pipeline {

    /// Enhance multiple audio files in a batch
    /// - Parameters:
    ///   - audioPaths: Array of paths to input audio files
    ///   - outputPaths: Array of paths for output audio files (optional)
    /// - Returns: Batch of enhanced audio as MLXArray
    public func enhanceAudioBatch(from audioPaths: [String], outputPaths: [String]? = nil) async throws -> MLXArray {
        
        print("=== Batch Audio Enhancement ===")
        print("Processing \(audioPaths.count) audio files")
        
        // Load all audio files
        let loadStart = Date()
        let audioArrays = try await withThrowingTaskGroup(of: (Int, MLXArray).self) { group in
            for (index, path) in audioPaths.enumerated() {
                group.addTask {
                    let audio = try self.audioLoader.load(from: path)
                    return (index, audio)
                }
            }
            
            var results: [(Int, MLXArray)] = []
            for try await result in group {
                results.append(result)
            }
            return results.sorted { $0.0 < $1.0 }.map { $0.1 }
        }
        let loadTime = Date().timeIntervalSince(loadStart)
        print("Batch loading time: \(String(format: "%.3f", loadTime))s")
        
        let outputs = try enhanceAudioArrayBatch(audioArrays)
        if let outputPaths {
            for (audio, path) in zip(outputs, outputPaths) {
                try audioSaver.save(audio, to: path)
            }
        }
        // Only the rectangular return value needs padding. Padding before
        // inference changes the frame count, context and even the decode mode.
        guard let longest = outputs.map({ $0.size }).max() else { return MLXArray.zeros([0, 0]) }
        let rows = outputs.map { row in
            row.size == longest ? row : MLX.concatenated([row, MLXArray.zeros([longest - row.size])], axis: 0)
        }
        return MLX.stacked(rows, axis: 0)
    }

    /// Kaldi filterbanks consume one recording at a time. Each row needs its
    /// own features and mask, even when the recordings have identical lengths.
    public func enhanceAudioArrayBatch(_ audioArrays: [MLXArray]) throws -> [MLXArray] {
        try audioArrays.map { try decode($0).enhanced }
    }
}

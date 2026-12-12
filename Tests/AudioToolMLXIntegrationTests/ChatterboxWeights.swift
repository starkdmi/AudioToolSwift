//
//  ChatterboxWeights.swift
//  AudioToolMLXIntegrationTests
//
//  Local overrides and pinned CI checkpoints for Chatterbox parity.
//

import XCTest
import AudioToolCore
import AudioToolTTS

extension IntegrationTestCase {
    func chatterboxDirectory(needsTokenizer: Bool = false) async throws -> URL {
        let env = ProcessInfo.processInfo.environment
        if let path = env["AUDIOTOOL_CHATTERBOX_WEIGHTS"] {
            try XCTSkipUnless(FileManager.default.isReadableFile(atPath: path), "Unreadable Chatterbox directory")
            return URL(fileURLWithPath: path, isDirectory: true)
        }
        guard env["AUDIOTOOL_DOWNLOAD_CHATTERBOX"] == "1" else {
            throw XCTSkip("Set AUDIOTOOL_CHATTERBOX_WEIGHTS to a local checkpoint directory")
        }
        let downloader = ModelDownloader.shared
        let tokenizer = ModelRepository.s3Tokenizer
        let tokenizerFiles = ["model.safetensors"]
        if needsTokenizer, downloader.localPath(for: tokenizer, matching: tokenizerFiles) == nil {
            _ = try await downloader.downloadAndGetPath(
                repo: tokenizer, matching: tokenizerFiles)
        }
        let repo = ChatterboxTTSProvider.repository(for: .fp16)
        if let cached = downloader.localPath(for: repo, matching: ModelFiles.chatterbox) {
            return cached
        }
        return try await downloader.downloadAndGetPath(repo: repo, matching: ModelFiles.chatterbox)
    }
}

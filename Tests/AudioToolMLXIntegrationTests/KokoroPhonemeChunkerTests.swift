//
//  KokoroPhonemeChunkerTests.swift
//  AudioToolMLXIntegrationTests
//
//  Where a text too long for Kokoro is cut, against where the reference cuts it
//

import XCTest
import MLXUtilsLibrary
@testable import KokoroSwift

/// Compares `PhonemeChunker` to `KPipeline.en_tokenize` of `kokoro` 0.9.4.
///
/// The token streams come from a linear congruential generator, so both sides have
/// the same tokens without a file: words of one to nine phonemes, the punctuation a
/// chunk may end at, closing marks, tokens without phonemes, and whitespace after
/// most of them. One letter is two Unicode scalars, which is how the reference
/// counts it. For each stream the reference's chunks are stored as their number of
/// tokens and of phonemes.
///
/// Needs neither MLX nor a checkpoint.
final class KokoroPhonemeChunkerTests: XCTestCase {

    // MARK: - Token streams

    private let letters = [
        "a", "b", "d", "e", "\u{0251}", "\u{025b}", "\u{026a}", "\u{028a}",
        "\u{0259}", "\u{02c8}", "\u{02cc}", "\u{02d0}", "a\u{0303}",
    ]
    private let ends = ["!", ".", "?", "\u{2026}"]
    private let middles = [":", ";"]
    private let soft = [",", "\u{2014}"]
    private let closers = [")", "\u{201d}"]

    private struct Stream {
        let seed: UInt32
        let count: Int
        /// Shares in percent of sentence ends, colons and semicolons, commas and
        /// dashes, closing marks, tokens with empty phonemes and tokens with none.
        let shares: [Int]
        let longest: Int
        var giantAt: Int?
        /// Expected tokens and phonemes per chunk.
        let expected: [(tokens: Int, phonemes: Int)]
    }

    private func token(_ index: Int, phonemes: String?, spaced: Bool) -> MToken {
        let text = "w\(index)"
        return MToken(
            text: text, tokenRange: text.startIndex..<text.endIndex,
            whitespace: spaced ? " " : "", phonemes: phonemes)
    }

    private func tokens(_ stream: Stream) -> [MToken] {
        var state = stream.seed
        func next() -> Int {
            state = state &* 1_664_525 &+ 1_013_904_223
            return Int(state >> 16)
        }
        var limits: [Int] = []
        var limit = 0
        for share in stream.shares {
            limit += share
            limits.append(limit)
        }

        var result: [MToken] = []
        for index in 0..<stream.count {
            let kind = next() % 100
            let pick = next()
            let spaced = next() % 100 < 88
            let phonemes: String?
            if index == stream.giantAt {
                phonemes = (0..<600).map { letters[(pick + $0) % letters.count] }.joined()
            } else if kind < limits[0] {
                phonemes = ends[pick % ends.count]
            } else if kind < limits[1] {
                phonemes = middles[pick % middles.count]
            } else if kind < limits[2] {
                phonemes = soft[pick % soft.count]
            } else if kind < limits[3] {
                phonemes = closers[pick % closers.count]
            } else if kind < limits[4] {
                phonemes = ""
            } else if kind < limits[5] {
                phonemes = nil
            } else {
                let length = 1 + pick % stream.longest
                let step = 1 + pick % 5
                phonemes = (0..<length).map { letters[(pick / 7 + $0 * step) % letters.count] }.joined()
            }
            result.append(token(index, phonemes: phonemes, spaced: spaced))
        }
        return result
    }

    private var streams: [String: Stream] {
        [
            "prose": Stream(
                seed: 11, count: 900, shares: [6, 3, 8, 2, 3, 1], longest: 9,
                expected: [
                    (98, 502), (22, 124), (85, 482), (58, 327), (60, 306), (93, 489),
                    (91, 486), (101, 502), (67, 359), (84, 435), (102, 494), (39, 210),
                ]),
            "commas only": Stream(
                seed: 12, count: 700, shares: [0, 0, 7, 2, 2, 1], longest: 9,
                expected: [
                    (86, 502), (98, 508), (83, 494), (86, 487), (81, 435), (89, 508),
                    (54, 330), (63, 347), (60, 358),
                ]),
            "no punctuation": Stream(
                seed: 13, count: 500, shares: [0, 0, 0, 0, 2, 1], longest: 9,
                expected: [(87, 505), (85, 509), (90, 507), (82, 509), (86, 507), (70, 403)]),
            "long words": Stream(
                seed: 14, count: 300, shares: [4, 2, 5, 3, 2, 1], longest: 60,
                expected: [
                    (4, 55), (14, 402), (11, 274), (16, 362), (13, 466), (17, 498),
                    (9, 351), (15, 509), (15, 497), (16, 488), (19, 453), (16, 411),
                    (22, 489), (6, 128), (14, 482), (10, 241), (7, 117), (17, 435),
                    (11, 224), (20, 388), (11, 267), (17, 430),
                ]),
            "one giant word": Stream(
                seed: 15, count: 200, shares: [5, 2, 6, 2, 2, 1], longest: 9, giantAt: 90,
                expected: [(73, 446), (17, 116), (1, 646), (79, 439), (30, 149)]),
            "dense punctuation": Stream(
                seed: 16, count: 900, shares: [20, 10, 20, 12, 5, 3], longest: 4,
                // The reference puts 229 tokens (511 phonemes) in the second chunk,
                // then truncates it. Move its last token into the third chunk intact.
                expected: [(219, 505), (228, 509), (217, 505), (212, 500), (24, 62)]),
        ]
    }

    // MARK: - Against the reference

    /// The generator makes what the reference's script made: the same count of
    /// Unicode scalars in each stream's phonemes.
    func testStreamsAreTheReferenceScriptsStreams() {
        let scalars: [String: Int] = [
            "prose": 3940, "commas only": 3365, "no punctuation": 2509,
            "long words": 7723, "one giant word": 1622, "dense punctuation": 1315,
        ]
        for (name, stream) in streams {
            var count = 0
            for token in tokens(stream) {
                count += (token.phonemes ?? "").unicodeScalars.count
            }
            XCTAssertEqual(count, scalars[name], name)
        }
    }

    func testReferenceBreaksWithinThePhonemeLimit() {
        for (name, stream) in streams {
            let all = tokens(stream)
            let chunks = PhonemeChunker.chunks(of: all)
            let sizes: [Int] = chunks.map { $0.tokens.count }
            let lengths: [Int] = chunks.map { PhonemeChunker.length($0.phonemes) }
            let expectedSizes: [Int] = stream.expected.map { $0.tokens }
            let expectedLengths: [Int] = stream.expected.map { $0.phonemes }
            XCTAssertEqual(sizes, expectedSizes, name)
            XCTAssertEqual(lengths, expectedLengths, name)
            for chunk in chunks where chunk.tokens.count > 1 {
                XCTAssertLessThanOrEqual(PhonemeChunker.length(chunk.phonemes), PhonemeChunker.phonemeLimit, name)
            }

            // Every token is in one chunk, in its place.
            let texts: [String] = chunks.flatMap { chunk in chunk.tokens.map { $0.text } }
            let allTexts: [String] = all.map { $0.text }
            XCTAssertEqual(texts, allTexts, name)
        }
    }

    /// Only a single oversized word needs truncation.
    func testChunkOverTheLimitIsCutToIt() {
        let giant = PhonemeChunker.chunks(of: tokens(streams["one giant word"]!))[2].phonemes
        XCTAssertEqual(PhonemeChunker.length(giant), 646)
        let cut = PhonemeChunker.truncated(giant)
        XCTAssertEqual(PhonemeChunker.length(cut), 510)
        XCTAssertTrue(giant.unicodeScalars.starts(with: cut.unicodeScalars))

        let within = String(repeating: "a", count: 510)
        XCTAssertEqual(PhonemeChunker.truncated(within), within)
        XCTAssertEqual(PhonemeChunker.length(PhonemeChunker.truncated(within + "b")), 510)
    }

    // MARK: - Phonemes of a chunk

    func testPhonemesJoinTokensAsTheModelReadsThem() {
        let line = [
            token(0, phonemes: "h\u{0259}l\u{02c8}O", spaced: true),
            token(1, phonemes: nil, spaced: true),
            token(2, phonemes: "w\u{02c8}\u{025c}\u{0279}ld", spaced: false),
            token(3, phonemes: ".", spaced: true),
        ]
        // One space after a token that had whitespace, nothing for a token without
        // phonemes but its space, and no space at the end.
        XCTAssertEqual(PhonemeChunker.phonemes(of: line), "h\u{0259}l\u{02c8}O  w\u{02c8}\u{025c}\u{0279}ld.")

        let chunks = PhonemeChunker.chunks(of: line)
        XCTAssertEqual(chunks.count, 1)
        XCTAssertEqual(chunks[0].phonemes, PhonemeChunker.phonemes(of: line))
        XCTAssertEqual(chunks[0].tokens.count, 4)
        XCTAssertTrue(PhonemeChunker.chunks(of: []).isEmpty)
    }

    /// Whitespace after a token is one space however much there was.
    func testAnyWhitespaceIsOneSpace() {
        let first = "a"
        let wide = MToken(
            text: first, tokenRange: first.startIndex..<first.endIndex, whitespace: " \t\n ", phonemes: "a")
        XCTAssertEqual(PhonemeChunker.phonemes(of: [wide, token(1, phonemes: "b", spaced: false)]), "a b")
    }

    // MARK: - Where a chunk ends

    private func words(_ count: Int, from index: Int = 0) -> [MToken] {
        (0..<count).map { token(index + $0, phonemes: "abcd", spaced: true) }
    }

    func testCarriedWordsKeepTheirSeparatorAndFinalPhoneme() {
        var line = [token(0, phonemes: "abcd", spaced: false), token(1, phonemes: ".", spaced: true)]
        line += words(100, from: 2)
        line.append(token(102, phonemes: "abcdef", spaced: true))
        line.append(token(103, phonemes: "abcd", spaced: false))

        let chunks = PhonemeChunker.chunks(of: line)
        XCTAssertEqual(chunks.map { PhonemeChunker.length($0.phonemes) }, [5, 506, 4])
        let spoken = chunks.map { PhonemeChunker.truncated($0.phonemes) }
        XCTAssertEqual(spoken.joined(separator: " "), PhonemeChunker.phonemes(of: line))
        for (chunk, text) in zip(chunks, spoken) {
            let durations = [Int32](repeating: 1, count: text.count + 2)
            TimestampPredictor.predictTimestamps(tokens: chunk.tokens, durations: durations)
        }
        XCTAssertTrue(line.allSatisfy { $0.end_ts != nil })
    }

    func testTimestampsSplitInternalSpaceAndIgnoreEOSAfterPunctuation() {
        let line = [
            token(0, phonemes: "a", spaced: true),
            token(1, phonemes: "b", spaced: false),
            token(2, phonemes: ".", spaced: true),
        ]
        // BOS, a, space, b, full stop, EOS. No space follows the full stop in the audio.
        TimestampPredictor.predictTimestamps(tokens: line, durations: [3, 2, 4, 3, 1, 40])
        XCTAssertEqual(line[0].end_ts, 0.1)
        XCTAssertEqual(line[1].start_ts, 0.1)
        XCTAssertEqual(line[2].start_ts, 0.225)
        XCTAssertEqual(line[2].end_ts, 0.25)
        XCTAssertEqual(line[2].whitespace, " ")
    }

    func testUnspokenTokensConsumeOnlyInteriorSpaces() {
        let line = [
            token(0, phonemes: nil, spaced: true),
            token(1, phonemes: "a", spaced: false),
            token(2, phonemes: nil, spaced: true),
            token(3, phonemes: "b", spaced: true),
        ]
        XCTAssertEqual(PhonemeChunker.phonemes(of: line), "a b")
        TimestampPredictor.predictTimestamps(tokens: line, durations: [3, 2, 4, 3, 40])
        XCTAssertNil(line[0].end_ts)
        XCTAssertEqual(line[1].end_ts, 0.05)
        XCTAssertNil(line[2].end_ts)
        XCTAssertEqual(line[3].start_ts, 0.1)
        XCTAssertEqual(line[3].end_ts, 0.225)
    }

    /// The last sentence end is preferred to a comma after it, and a closing mark
    /// goes with the sentence end in front of it.
    func testBreakIsTheLastSentenceEndWithItsClosingMark() {
        var line = words(40)
        line.append(token(40, phonemes: ".", spaced: false))
        line.append(token(41, phonemes: "\u{201d}", spaced: true))
        line += words(30, from: 42)
        line.append(token(72, phonemes: ",", spaced: true))
        line += words(40, from: 73)
        // 113 tokens and 554 phonemes: too many for one chunk.
        let chunks = PhonemeChunker.chunks(of: line)
        let sizes: [Int] = chunks.map { $0.tokens.count }
        XCTAssertEqual(sizes, [42, 71])
        XCTAssertTrue(chunks[0].phonemes.hasSuffix(".\u{201d}"))
    }

    /// A sentence end that would leave more than fits after it is passed over for
    /// the comma. That takes a sentence end at the very start: wherever else it is,
    /// what comes after it is no more than a chunk.
    func testBreakFallsToTheCommaWhenTheSentenceEndLeavesTooMuch() {
        var line = [token(0, phonemes: ".", spaced: true)]
        line += words(70, from: 1)
        line.append(token(71, phonemes: ",", spaced: true))
        line += words(60, from: 72)
        // The limit is passed 31 words after the comma, at 513 phonemes. Ending at
        // the full stop would leave 512 of them, and ending at the comma 160.
        let chunks = PhonemeChunker.chunks(of: line)
        let sizes: [Int] = chunks.map { $0.tokens.count }
        XCTAssertEqual(sizes, [72, 60])
        XCTAssertTrue(chunks[0].phonemes.hasSuffix(","))
    }

    /// With a sentence end anywhere else, the chunk ends there, comma or not.
    func testSentenceEndIsPreferredToALaterComma() {
        var line = words(2)
        line.append(token(2, phonemes: ".", spaced: true))
        line += words(60, from: 3)
        line.append(token(63, phonemes: ",", spaced: true))
        line += words(60, from: 64)
        let chunks = PhonemeChunker.chunks(of: line)
        let sizes: [Int] = chunks.map { $0.tokens.count }
        XCTAssertEqual(sizes, [3, 61, 60])
        XCTAssertTrue(chunks[0].phonemes.hasSuffix("."))
        XCTAssertTrue(chunks[1].phonemes.hasSuffix(","))
    }

    // MARK: - Lines

    func testLinesAreSpokenOneByOne() {
        XCTAssertEqual(PhonemeChunker.lines(of: "One.\nTwo."), ["One.", "Two."])
        XCTAssertEqual(PhonemeChunker.lines(of: "\n\nOne.\n\n\n  \nTwo.\r\nThree.\n"), ["One.", "Two.", "Three."])
        XCTAssertEqual(PhonemeChunker.lines(of: "No break here."), ["No break here."])
        XCTAssertEqual(PhonemeChunker.lines(of: ""), [])
        XCTAssertEqual(PhonemeChunker.lines(of: " \n\t\n"), [])
    }

    func testInlineSeparatorsPreserveWordsAndSourceRanges() throws {
        let processor = try G2PFactory.createG2PProcessor(engine: .misaki)
        try processor.setLanguage(.enUS)
        let reference = try processor.process(input: "One two three.")
        let expected = try XCTUnwrap(reference.1)
        XCTAssertEqual(expected.map(\.text), ["One", "two", "three", "."])
        for separator in ["\r", "\u{2028}", "\u{2029}", "\u{85}", "\u{b}", "\u{c}", "\u{2028}\r\u{85}"] {
            let text = "Café.\r\n  One\(separator)two three."
            let lines = PhonemeChunker.lines(of: text)
            XCTAssertEqual(lines.count, 2)
            let line = try XCTUnwrap(lines.last)
            let input = String(line)
            let result = try processor.process(input: input)
            let tokens = try XCTUnwrap(result.1)
            let label = separator.debugDescription
            XCTAssertEqual(tokens.map(\.text), expected.map(\.text), label)
            XCTAssertEqual(PhonemeChunker.phonemes(of: tokens), PhonemeChunker.phonemes(of: expected), label)
            PhonemeChunker.moveRanges(of: tokens, in: input, to: line.startIndex, of: text)
            XCTAssertEqual(tokens.map { String(text[$0.tokenRange]) }, expected.map(\.text), label)
        }
    }

    func testInlineSeparatorsBesidePunctuationMatchMisaki() throws {
        let processor = try G2PFactory.createG2PProcessor(engine: .misaki)
        try processor.setLanguage(.enUS)
        // Kokoro 0.9.4 with misaki 0.9.4, US English and EspeakFallback.
        let cases = [
            ("First line.\u{2028}Second line.", "fˈɜɹst lˈIn.sˈɛkənd lˈIn."),
            ("First line. Second line.", "fˈɜɹst lˈIn. sˈɛkənd lˈIn."),
            ("Wait\u{2028}. Then go.", "wˈAt. ðˈɛn ɡˌO."),
            ("One\u{2028}two three.", "wˈʌn tˈu θɹˈi."),
        ]
        for (text, expected) in cases {
            let (phonemes, result) = try processor.process(input: text)
            XCTAssertEqual(phonemes, expected)
            let tokens = try XCTUnwrap(result)
            XCTAssertEqual(PhonemeChunker.phonemes(of: tokens), expected)
            XCTAssertEqual(tokens.map { String(text[$0.tokenRange]) }, tokens.map(\.text))
        }
    }

    func testInlineSeparatorsAroundSilentMarksKeepWordsApart() throws {
        let processor = try G2PFactory.createG2PProcessor(engine: .misaki)
        try processor.setLanguage(.enUS)
        let cases = [
            ("Hello\u{2028}(world).", "həlˈO wˈɜɹld."),
            ("(Hello)\u{2028}world.", "həlˈO wˈɜɹld."),
            ("Hello\u{85}(world).", "həlˈO wˈɜɹld."),
            ("Hello\u{2028}[world].", "həlˈO wˈɜɹld."),
            ("Hello\u{2028}{world}.", "həlˈO wˈɜɹld."),
            ("Meet me\u{2028}@noon.", "mˈit mˌi nˈun."),
            ("Note\u{2028}*this* now.", "nˈOt ðɪs nˈW."),
            ("Note\u{2028}this now.", "nˈOt ðɪs nˈW."),
            ("Item\u{2028}#5 here.", "ˈITəm fˈIv hˈɪɹ."),
        ]
        for (text, expected) in cases {
            let (phonemes, result) = try processor.process(input: text)
            XCTAssertEqual(phonemes, expected, text.debugDescription)
            let tokens = try XCTUnwrap(result)
            XCTAssertEqual(PhonemeChunker.phonemes(of: tokens), expected, text.debugDescription)
        }
    }

    func testInlineSeparatorsBeforeCombiningMarksKeepSourceRanges() throws {
        let processor = try G2PFactory.createG2PProcessor(engine: .misaki)
        try processor.setLanguage(.enUS)
        let cases = [
            ("Cafe\u{2028}\u{301} open.", "Cafe"),
            ("Cafe\u{2028}\u{FE0F} open.", "Cafe"),
            ("Cafe\u{2028}\u{200D} open.", "Cafe"),
            ("Cafe\u{2028}\u{1F3FD} open.", "Cafe"),
            ("Cafe\u{2028}\u{093E} open.", "Cafe"),
            ("Cafe\u{2028} \u{301}open.", "Cafe"),
            ("Cafe\u{301}\u{2028}open.", "Café"),
        ]
        for (text, first) in cases {
            let tokens = try XCTUnwrap(processor.process(input: text).1)
            XCTAssertEqual(tokens.map { String(text[$0.tokenRange]) }, tokens.map(\.text), text.debugDescription)
            XCTAssertEqual(tokens.map(\.text), [first, "open", "."], text.debugDescription)
        }

        let gaps = [
            "\u{3000}\u{301}", "\u{2009}\u{301}", "\u{00AD}\u{301}", "\u{FEFF}\u{301}",
            "\u{1680}\u{301}", "\u{2000}\u{301}", "\u{2001}\u{301}", "\u{2002}\u{301}",
            "\u{2003}\u{301}", "\u{2004}\u{301}", "\u{2005}\u{301}", "\u{2006}\u{301}",
            "\u{2008}\u{301}", "\u{200A}\u{301}", "\u{205F}\u{301}",
            "\u{3000}\u{200D}", "\u{2009}\u{FE0F}",
        ]
        for gap in gaps {
            let text = "Word\u{2028}\(gap) next."
            let tokens = try XCTUnwrap(processor.process(input: text).1)
            let label = gap.unicodeScalars.map { String($0.value, radix: 16) }.joined(separator: " ")
            XCTAssertEqual(tokens.map(\.text), ["Word", "next", "."], label)
            XCTAssertEqual(tokens.map { String(text[$0.tokenRange]) }, tokens.map(\.text), label)
        }
    }

    func testWhitespaceAndInvisibleScalarsAfterInlineSeparatorsPreservePronunciation() throws {
        let processor = try G2PFactory.createG2PProcessor(engine: .misaki)
        try processor.setLanguage(.enUS)
        for (left, right) in [("First line.", "Second line."), ("Hello", "there.")] {
            let (expected, result) = try processor.process(input: left + "\u{2028}" + right)
            let words = try XCTUnwrap(result).map(\.text)
            for gap in ["\t", "\u{00A0}", "\u{2007}", "\u{202F}", "\u{200B}"] {
                let text = left + "\u{2028}" + gap + right
                let (phonemes, result) = try processor.process(input: text)
                let tokens = try XCTUnwrap(result)
                let label = gap.unicodeScalars.debugDescription
                XCTAssertEqual(phonemes, expected, label)
                XCTAssertEqual(tokens.map(\.text), words, label)
                XCTAssertEqual(tokens.map { String(text[$0.tokenRange]) }, words, label)
            }
        }
    }

    func testOnlyLineFeedsStartAnotherPass() {
        for separator in ["\r", "\u{2028}", "\u{2029}", "\u{85}", "\u{b}", "\u{c}"] {
            let phrase = "One.\(separator)Two."
            let text = "  \(phrase)\r\n\nThree."
            let lines = PhonemeChunker.lines(of: text)
            XCTAssertEqual(lines.map(String.init), [phrase, "Three."])
            XCTAssertEqual(lines.last?.startIndex, text.range(of: "Three.")?.lowerBound)
        }
    }

    /// A line comes without the whitespace around it, which a G2P processor trims
    /// before it counts, and it is still a part of the text.
    func testLineKeepsItsPlaceInTheText() {
        let text = "  One. \n\tTwo.\u{a0}"
        let lines = PhonemeChunker.lines(of: text)
        XCTAssertEqual(lines, ["One.", "Two."])
        let starts: [Int] = lines.map { text.utf8.distance(from: text.startIndex, to: $0.startIndex) }
        XCTAssertEqual(starts, [2, 9])
    }

    // MARK: - Ranges

    /// Words and single marks of a line with their ranges in it, as a G2P
    /// processor returns them.
    private func words(of line: String) -> [MToken] {
        var tokens: [MToken] = []
        var index = line.startIndex
        while index < line.endIndex {
            guard !line[index].isWhitespace else {
                index = line.index(after: index)
                continue
            }
            var end = line.index(after: index)
            if line[index].isLetter {
                while end < line.endIndex, line[end].isLetter { end = line.index(after: end) }
            }
            tokens.append(MToken(text: String(line[index..<end]), tokenRange: index..<end, whitespace: ""))
            index = end
        }
        return tokens
    }

    /// The tokens of every line of `text`, their ranges moved as `generateAudio`
    /// moves them.
    private func tokensWithRangesInTheText(_ text: String) -> [MToken] {
        var tokens: [MToken] = []
        for line in PhonemeChunker.lines(of: text) {
            let lineText = String(line)
            let lineTokens = words(of: lineText)
            PhonemeChunker.moveRanges(of: lineTokens, in: lineText, to: line.startIndex, of: text)
            tokens += lineTokens
        }
        return tokens
    }

    /// A token's range selects the token from the text, in whatever line it is.
    /// Left as the processor counted it, the range of "Two" selects "One".
    func testRangeSelectsTheTokenFromTheText() {
        let text = "One.\nTwo."
        let tokens = tokensWithRangesInTheText(text)
        let selected: [String] = tokens.map { String(text[$0.tokenRange]) }
        XCTAssertEqual(selected, ["One", ".", "Two", "."])
    }

    /// Lines of more than one byte to a character, indented, with blank lines and
    /// a carriage return between them.
    func testRangesCountPastEveryKindOfLine() {
        let text = "\n  Caf\u{e9} cr\u{e8}me, s'il vous pla\u{ee}t.\r\n\n\t\u{4e00}\u{4e8c} three\u{2026}\n \u{1f600} four"
        let tokens = tokensWithRangesInTheText(text)
        let selected: [String] = tokens.map { String(text[$0.tokenRange]) }
        let texts: [String] = tokens.map(\.text)
        XCTAssertEqual(selected, texts)
        XCTAssertEqual(texts.count, 14)
        XCTAssertEqual(texts.last, "four")
    }

    /// A text of one line that starts at its first character has the ranges the
    /// processor gave.
    func testRangesOfASingleLineAreUnchanged() {
        let text = "Only one line here."
        let before: [Range<String.Index>] = words(of: text).map(\.tokenRange)
        let after: [Range<String.Index>] = tokensWithRangesInTheText(text).map(\.tokenRange)
        XCTAssertEqual(after, before)
    }

    /// A processor that rewrote its line into something longer can return a range
    /// past the end of the line. It stays inside the line it came from.
    func testRangePastTheLineStaysInsideIt() {
        let text = "ab\ncd"
        let longer = "cd and more"
        let token = MToken(
            text: "more", tokenRange: longer.index(longer.startIndex, offsetBy: 7)..<longer.endIndex, whitespace: "")
        let line = PhonemeChunker.lines(of: text)[1]
        PhonemeChunker.moveRanges(of: [token], in: String(line), to: line.startIndex, of: text)
        XCTAssertEqual(token.tokenRange, text.endIndex..<text.endIndex)
        XCTAssertEqual(String(text[token.tokenRange]), "")
    }
}

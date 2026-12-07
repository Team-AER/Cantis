import AVFAudio
import CoreMedia
import Foundation
import Observation
import Speech

/// The words sung in a clip, so a reimagined take sings them instead of inventing syllables.
///
/// ACE-Step's cover hints carry the source's melody and phrasing, vocals included, but its words come only from the
/// lyrics. Upstream leaves lyrics to the musician, so a clip with singing and an empty lyric sheet comes back mumbled.
/// Where the Mac's instrument separation model is installed the vocals are separated first. Apple's on-device
/// SpeechAnalyzer then transcribes them, and the words break into lines where the singer pauses.
enum ClipLyrics {
    enum Failure: LocalizedError, Equatable {
        case unsupportedLanguage, noWords

        var errorDescription: String? {
            switch self {
            case .unsupportedLanguage: "This device can’t transcribe songs in your language."
            case .noWords: "No sung words were found in this clip."
            }
        }
    }

    enum Stage: Equatable, Sendable {
        case separating, preparingSpeech, listening

        var words: String {
            switch self {
            case .separating: "Separating the vocals…"
            case .preparingSpeech: "Getting speech recognition ready…"
            case .listening: "Listening for the words…"
            }
        }
    }

    struct Word: Equatable, Sendable {
        let text: String
        let start: Double
        let end: Double
    }

    /// A pause this long between words starts a new line.
    static let linePause = 0.45
    /// A line runs to at most this many words even without a pause.
    static let lineWords = 10

    /// Sung words as lyric lines: a new line after a pause, or once a line is full.
    static func lines(from words: [Word]) -> String {
        var lines: [[String]] = []
        var lastEnd: Double?
        for word in words {
            let text = word.text.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !text.isEmpty else { continue }
            if let lastEnd, word.start - lastEnd < linePause, let count = lines.last?.count, count < lineWords {
                lines[lines.count - 1].append(text)
            } else {
                lines.append([text])
            }
            lastEnd = word.end
        }
        // Transcription punctuates sentences; a lyric line ends without a full stop.
        return lines.map { line in
            var text = line.joined(separator: " ")
            while text.hasSuffix(".") { text.removeLast() }
            return text
        }.joined(separator: "\n")
    }

    @available(macOS 26.0, iOS 26.0, *)
    static func transcribe(_ url: URL, locale: Locale = .current, in scratch: URL,
                           stage: @escaping @Sendable (Stage) -> Void) async throws -> String {
        let scoped = url.startAccessingSecurityScopedResource()
        defer { if scoped { url.stopAccessingSecurityScopedResource() } }
        let audio = try await vocals(of: url, in: scratch, stage: stage)
        try Task.checkCancellation()

        stage(.preparingSpeech)
        guard let language = await SpeechTranscriber.supportedLocale(equivalentTo: locale) else {
            throw Failure.unsupportedLanguage
        }
        let transcriber = SpeechTranscriber(locale: language, transcriptionOptions: [], reportingOptions: [],
                                            attributeOptions: [.audioTimeRange])
        if let request = try await AssetInventory.assetInstallationRequest(supporting: [transcriber]) {
            try await request.downloadAndInstall()
        }
        try Task.checkCancellation()

        stage(.listening)
        let file = try AVAudioFile(forReading: audio)
        let analyzer = SpeechAnalyzer(modules: [transcriber])
        let collected = Task {
            var words: [Word] = []
            for try await result in transcriber.results {
                for run in result.text.runs {
                    guard let range = run.audioTimeRange else { continue }
                    let text = String(result.text[run.range].characters)
                    words.append(Word(text: text, start: range.start.seconds, end: range.end.seconds))
                }
            }
            return words
        }
        do {
            if let end = try await analyzer.analyzeSequence(from: file) {
                try await analyzer.finalizeAndFinish(through: end)
            } else {
                await analyzer.cancelAndFinishNow()
            }
        } catch {
            await analyzer.cancelAndFinishNow()
            collected.cancel()
            throw error
        }
        let text = lines(from: try await collected.value)
        guard !text.isEmpty else { throw Failure.noWords }
        return text
    }

    /// The separated vocals where the Mac's instrument model is installed, otherwise the clip itself.
    /// Never downloads the separation model: that stays the musician's choice in Mix.
    private static func vocals(of url: URL, in scratch: URL, stage: @Sendable (Stage) -> Void) async throws -> URL {
        guard MusicStemSeparator.canExtractInstruments else { return url }
        stage(.separating)
        let stems = try await MusicStemSeparator.separate(url, method: .instruments, into: scratch)
        return stems.first { $0.deletingPathExtension().lastPathComponent == "Vocals" } ?? url
    }
}

/// Runs one clip transcription at a time for a lyric sheet, and says how it is going.
@MainActor @Observable
final class ClipLyricsListener {
    enum State: Equatable {
        case idle
        case working(ClipLyrics.Stage)
        case failed(String)
    }

    private(set) var state: State = .idle
    @ObservationIgnored private var task: Task<Void, Never>?
    /// Counts runs, so a stopped run that finishes late can't overwrite a newer one's state.
    @ObservationIgnored private var run = 0

    var isWorking: Bool { if case .working = state { true } else { false } }

    /// Transcribes `url` and hands the lyrics to `apply` unless stopped first.
    func listen(to url: URL, apply: @escaping @MainActor (String) -> Void) {
        guard #available(macOS 26.0, iOS 26.0, *), !isWorking else { return }
        run += 1
        let current = run
        state = .working(.preparingSpeech)
        task = Task { [weak self] in
            let scratch: URL
            do { scratch = try TemporaryWork.folder("clip-lyrics", in: FileManager.default.temporaryDirectory) } catch {
                self?.settle(.failed(error.localizedDescription), run: current)
                return
            }
            defer { try? FileManager.default.removeItem(at: scratch) }
            do {
                let lyrics = try await ClipLyrics.transcribe(url, in: scratch) { stage in
                    Task { @MainActor in self?.report(stage, run: current) }
                }
                try Task.checkCancellation()
                guard self?.run == current else { return }
                apply(lyrics)
                self?.settle(.idle, run: current)
            } catch {
                self?.settle(Task.isCancelled || error is CancellationError ? .idle : .failed(error.localizedDescription), run: current)
            }
        }
    }

    /// A run's outcome, unless a newer run has started since.
    private func settle(_ state: State, run current: Int) {
        if run == current { self.state = state }
    }

    private func report(_ stage: ClipLyrics.Stage, run current: Int) {
        if run == current, isWorking { state = .working(stage) }
    }

    func stop() {
        run += 1
        task?.cancel()
        task = nil
        state = .idle
    }

    func dismiss() {
        if case .failed = state { state = .idle }
    }
}

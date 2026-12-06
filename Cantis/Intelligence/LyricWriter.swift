import Foundation
import Observation
#if canImport(FoundationModels)
import FoundationModels
#endif

/// Writes song lyrics with Apple's on-device language model (Foundation Models), streamed line by line.
///
/// Shared by the Mac and iPhone/iPad apps. Give it a `LyricBrief` (the musician's description, style tags, the take's
/// length, an optional language and the draft's lyrics) and call `write(_:)` for fresh lyrics or
/// `refine(_:_:)` to rework the draft's. While it writes, `sheet` grows one settled line at a time, which is what
/// `LyricInk` reveals; `rendered` is the bracketed text for the draft once `state` is `.finished`. `cancel()` stops at
/// once and keeps the lines written so far in `sheet`.
///
/// Structure follows the length (`LyricPlan`): a hook for about 15 seconds, verse and chorus for 30, a fuller song
/// from a minute. A brief tagged instrumental is declined politely with `IntelligenceIssue.Kind.instrumental`, and
/// unavailability, guardrails and over-long input arrive as `.failed(IntelligenceIssue)` with words for the musician.
/// Check `availability` before offering the action. Under the Debug launch argument `--ui-demo-intelligence` the
/// writer streams canned lyrics at a realistic pace instead (`IntelligenceDemo`).
@MainActor @Observable
final class LyricWriter {
    enum State: Equatable {
        case idle
        case writing
        case finished
        /// The musician stopped it. `sheet` keeps what was written.
        case cancelled
        case failed(IntelligenceIssue)
    }

    enum Action: Equatable {
        case write
        case refine(LyricRefinement)
    }

    private(set) var state = State.idle
    /// Settled lines: while writing it grows a line at a time (a line settles once the next begins); once finished
    /// it is the whole, cleaned sheet.
    private(set) var sheet = LyricSheet()
    /// What the latest request asked for.
    private(set) var action: Action?

    @ObservationIgnored private let engine: LyricEngine
    @ObservationIgnored private var task: Task<Void, Never>?
    @ObservationIgnored private var generation = 0

    init(engine: LyricEngine = .automatic) {
        self.engine = engine
    }

    isolated deinit { task?.cancel() }

    var isWriting: Bool { state == .writing }
    /// The bracketed lyrics for the draft.
    var rendered: String { sheet.rendered }
    var issue: IntelligenceIssue? {
        if case .failed(let issue) = state { issue } else { nil }
    }

    /// Whether lyrics can be written on this device now.
    var availability: IntelligenceAvailability { engine.availability() }

    /// Writes fresh lyrics for the brief, replacing any request in flight.
    func write(_ brief: LyricBrief) {
        start(.write, brief: brief, prompt: LyricPrompt.write(brief))
    }

    /// Reworks the brief's existing lyrics. With none, writes fresh ones. Lyrics longer than the model can read in
    /// one go are declined rather than cut short, since the result replaces the whole sheet.
    func refine(_ brief: LyricBrief, _ refinement: LyricRefinement) {
        let existing = brief.existingLyrics.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !existing.isEmpty else { return write(brief) }
        guard existing.count <= LyricPrompt.refineCharacterLimit else {
            generation &+= 1
            task?.cancel()
            task = nil
            action = .refine(refinement)
            sheet = LyricSheet()
            state = .failed(IntelligenceIssue(.tooLong))
            return
        }
        start(.refine(refinement), brief: brief, prompt: LyricPrompt.refine(brief, refinement))
    }

    /// Readies the engine for the next request, as when the musician reaches for the pen.
    func prewarm() {
        guard state != .writing else { return }
        engine.prewarm()
    }

    func cancel() {
        guard state == .writing else { return }
        generation &+= 1
        task?.cancel()
        task = nil
        state = .cancelled
    }

    /// Back to idle with an empty sheet, for example when the musician dismisses the result.
    func reset() {
        generation &+= 1
        task?.cancel()
        task = nil
        sheet = LyricSheet()
        action = nil
        state = .idle
    }

    private func start(_ action: Action, brief: LyricBrief, prompt: String) {
        generation &+= 1
        let run = generation
        task?.cancel()
        self.action = action
        sheet = LyricSheet()
        if brief.isInstrumental {
            task = nil
            state = .failed(IntelligenceIssue(.instrumental))
            return
        }
        if case .unavailable(let issue) = engine.availability() {
            task = nil
            state = .failed(issue)
            return
        }
        state = .writing
        let stream = engine.stream(prompt, brief)
        task = Task { [weak self] in
            var latest = LyricSheet()
            do {
                for try await snapshot in stream {
                    try Task.checkCancellation()
                    latest = snapshot
                    let settled = Self.settled(snapshot, finished: false)
                    guard let self, self.generation == run else { return }
                    if settled != self.sheet { self.sheet = settled }
                }
                try Task.checkCancellation()
                guard let self, self.generation == run else { return }
                let final = Self.finalized(latest)
                guard !final.isEmpty else {
                    self.state = .failed(IntelligenceIssue(.failed, message: "Apple Intelligence returned no lyrics."))
                    return
                }
                self.sheet = final
                self.state = .finished
            } catch {
                guard let self, self.generation == run else { return }
                if let issue = Self.issue(for: error) {
                    self.state = .failed(issue)
                } else {
                    self.state = .cancelled
                }
            }
        }
    }

    nonisolated static func issue(for error: any Error) -> IntelligenceIssue? {
        if error is CancellationError { return nil }
        if let issue = error as? IntelligenceIssue { return issue }
        #if canImport(FoundationModels)
        if #available(macOS 26.0, iOS 26.0, *) { return IntelligenceIssue.from(languageModelError: error) }
        #endif
        return IntelligenceIssue(.failed, message: error.localizedDescription)
    }

    /// The lines that are safe to show while the model is still writing. The last line of the last section may
    /// still be growing token by token, so it waits until the next line starts or the stream ends. Sections keep
    /// their place as soon as their kind is known, so a label can ink in before its first line.
    nonisolated static func settled(_ raw: LyricSheet, finished: Bool) -> LyricSheet {
        var sections = raw.sections.map { LyricSheet.Section(kind: $0.kind, lines: $0.lines.map(LyricSheet.clean)) }
        if !finished, let last = sections.indices.last, !sections[last].lines.isEmpty {
            sections[last].lines.removeLast()
        }
        for index in sections.indices { sections[index].lines.removeAll(where: \.isEmpty) }
        return LyricSheet(sections: sections)
    }

    /// The finished sheet: cleaned lines, no empty sections.
    nonisolated static func finalized(_ raw: LyricSheet) -> LyricSheet {
        let settled = settled(raw, finished: true)
        return LyricSheet(sections: settled.sections.filter { !$0.lines.isEmpty })
    }
}

/// Where `LyricWriter` gets its lyrics: Apple's model, the Debug stand-in, or a test double.
struct LyricEngine: Sendable {
    /// Whether this engine can write now.
    var availability: @Sendable () -> IntelligenceAvailability
    /// Streams snapshots of the sheet as it is written. The last line may be partial until the stream ends.
    var stream: @Sendable (_ prompt: String, _ brief: LyricBrief) -> AsyncThrowingStream<LyricSheet, Error>
    /// Readies the model for the next request. Nothing for engines with nothing to load.
    var prewarm: @Sendable () -> Void = {}

    /// Apple's model, or the stand-in under `--ui-demo-intelligence` in Debug builds. In Debug builds
    /// `--ui-demo-intelligence-issue` reports that issue instead, with or without the stand-in.
    static var automatic: LyricEngine {
        #if DEBUG
        var engine = IntelligenceDemo.isEnabled ? IntelligenceDemo.lyricEngine : foundationModels
        if let issue = IntelligenceDemo.forcedIssue,
           ![.imagesNotSupported, .imagesUnavailable, .imagesNeedPerson].contains(issue.kind) {
            engine.availability = { .unavailable(issue) }
        }
        return engine
        #else
        return foundationModels
        #endif
    }

    static var foundationModels: LyricEngine {
        #if canImport(FoundationModels)
        if #available(macOS 26.0, iOS 26.0, *) {
            return LyricEngine(availability: { FoundationLyrics.availability() },
                               stream: { prompt, brief in FoundationLyrics.stream(prompt: prompt, brief: brief) },
                               prewarm: { FoundationLyrics.prewarm() })
        }
        #endif
        return LyricEngine(availability: { .unavailable(IntelligenceIssue(.deviceNotEligible)) },
                           stream: { _, _ in AsyncThrowingStream { $0.finish(throwing: IntelligenceIssue(.deviceNotEligible)) } })
    }
}

#if canImport(FoundationModels)
/// The structured output Cantis asks Apple's model for. Properties stream in declaration order, so a section's kind
/// arrives before its lines.
@available(macOS 26.0, iOS 26.0, *)
@Generable(description: "Song lyrics divided into sections")
struct GeneratedLyrics {
    @Guide(description: "The song's sections, in the order they are sung")
    var sections: [GeneratedLyricSection]
}

@available(macOS 26.0, iOS 26.0, *)
@Generable(description: "One section of a song")
struct GeneratedLyricSection {
    @Guide(description: "The section's name", .anyOf(LyricSheet.Kind.allCases.map(\.rawValue)))
    var kind: String
    @Guide(description: "The sung lines, one phrase of 3 to 9 words each, with no labels", .count(1...8))
    var lines: [String]
}

/// One readied language-model session, waiting for the next lyric request. A session is used once, then dropped.
private final class WarmLyricSession: @unchecked Sendable {
    static let shared = WarmLyricSession()
    private let lock = NSLock()
    private var session: AnyObject?

    var isWarm: Bool { lock.withLock { session != nil } }
    func store(_ session: AnyObject) { lock.withLock { self.session = session } }
    func take() -> AnyObject? {
        lock.withLock {
            defer { session = nil }
            return session
        }
    }
}

@available(macOS 26.0, iOS 26.0, *)
enum FoundationLyrics {
    /// Loads the model into a session with the lyric instructions, kept for the next request.
    static func prewarm() {
        guard !WarmLyricSession.shared.isWarm, case .available = availability() else { return }
        let session = LanguageModelSession(instructions: LyricPrompt.instructions)
        session.prewarm()
        WarmLyricSession.shared.store(session)
    }

    static func availability() -> IntelligenceAvailability {
        IntelligenceAvailability.languageModel()
    }

    /// The model's supported languages include the requested one, or none was requested.
    static func supports(language code: String?) -> Bool {
        guard let code = code?.trimmingCharacters(in: .whitespaces).lowercased(), !code.isEmpty, code != "unknown" else {
            return true
        }
        let wanted = Locale.Language(identifier: code).languageCode
        return SystemLanguageModel.default.supportedLanguages.contains { $0.languageCode == wanted }
    }

    static func stream(prompt: String, brief: LyricBrief) -> AsyncThrowingStream<LyricSheet, Error> {
        let (stream, continuation) = AsyncThrowingStream<LyricSheet, Error>.makeStream()
        let task = Task {
            do {
                guard supports(language: brief.language) else { throw IntelligenceIssue(.unsupportedLanguage) }
                let session = WarmLyricSession.shared.take() as? LanguageModelSession
                    ?? LanguageModelSession(instructions: LyricPrompt.instructions)
                let response = session.streamResponse(to: prompt, generating: GeneratedLyrics.self,
                                                      options: GenerationOptions(temperature: 0.85))
                for try await snapshot in response {
                    continuation.yield(sheet(from: snapshot.content))
                }
                continuation.finish()
            } catch {
                continuation.finish(throwing: error)
            }
        }
        continuation.onTermination = { _ in task.cancel() }
        return stream
    }

    static func sheet(from partial: GeneratedLyrics.PartiallyGenerated) -> LyricSheet {
        // A section's kind is complete once its lines have begun; until then it may be a fragment such as "pre-ch".
        LyricSheet(sections: (partial.sections ?? []).compactMap { section in
            guard let kind = section.kind, let lines = section.lines else { return nil }
            return LyricSheet.Section(kind: LyricSheet.Kind(label: kind) ?? .verse, lines: lines)
        })
    }
}
#endif

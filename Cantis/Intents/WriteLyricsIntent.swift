import AppIntents
import Foundation

/// Writes song lyrics with Apple Intelligence for Shortcuts and Siri, without opening the studio. It returns the
/// lyrics in the bracketed form Cantis's music model reads (`[verse]`, `[chorus]`…), shaped by the length as Compose
/// shapes them, so a shortcut can pass them on or paste them into a draft.
struct WriteLyricsIntent: AppIntent {
    static let title: LocalizedStringResource = "Write Lyrics"
    static let description = IntentDescription("Writes original song lyrics on this Mac with Apple Intelligence, shaped to the song’s length.",
                                               categoryName: "Lyrics")

    @Parameter(title: "Description", description: "What the song is about and how it should feel.",
               requestValueDialog: "What’s the song about?")
    var brief: String

    @Parameter(title: "Length", description: "The song’s length in seconds.", default: 30, inclusiveRange: (10, 600))
    var seconds: Int

    static var parameterSummary: some ParameterSummary {
        Summary("Write lyrics for \(\.$brief)") {
            \.$seconds
        }
    }

    func perform() async throws -> some IntentResult & ReturnsValue<String> & ProvidesDialog {
        let lyrics = try await IntentLyrics.write(LyricBrief(description: brief, seconds: Double(seconds)))
        return .result(value: lyrics, dialog: IntentDialog(stringLiteral: lyrics))
    }
}

/// Lyrics for an intent: the same writer engine and finishing as Compose, with issues worded for Shortcuts.
enum IntentLyrics {
    struct Failure: Error, CustomLocalizedStringResourceConvertible {
        let issue: IntelligenceIssue
        var localizedStringResource: LocalizedStringResource {
            "\(issue.title). \(issue.recovery ?? issue.message)"
        }
    }

    static func write(_ brief: LyricBrief, engine: LyricEngine = .automatic) async throws -> String {
        if brief.isInstrumental { throw Failure(issue: IntelligenceIssue(.instrumental)) }
        if case .unavailable(let issue) = engine.availability() { throw Failure(issue: issue) }
        var latest = LyricSheet()
        do {
            for try await snapshot in engine.stream(LyricPrompt.write(brief), brief) { latest = snapshot }
        } catch {
            throw Failure(issue: LyricWriter.issue(for: error) ?? IntelligenceIssue(.failed))
        }
        let sheet = LyricWriter.finalized(latest)
        guard !sheet.isEmpty else { throw Failure(issue: IntelligenceIssue(.failed, message: "Apple Intelligence returned no lyrics.")) }
        return sheet.rendered
    }
}

/// Offers Write Lyrics to Siri, Spotlight and Shortcuts.
struct CantisShortcuts: AppShortcutsProvider {
    static var appShortcuts: [AppShortcut] {
        AppShortcut(intent: WriteLyricsIntent(),
                    phrases: ["Write lyrics with \(.applicationName)", "Write a song with \(.applicationName)"],
                    shortTitle: "Write Lyrics",
                    systemImageName: "music.quarternote.3")
    }
}

import Foundation
#if canImport(FoundationModels)
import FoundationModels
#endif

/// Why Apple Intelligence can't write lyrics or make a cover right now, worded for the musician.
///
/// Every failure `LyricWriter` and `CoverArtist` report is one of these: `title` is a short heading, `message` says
/// what happened and `recovery`, when there is one, what the musician can do. `isRefusal` marks a polite decline
/// (an instrumental brief, a guardrail) rather than a fault, so the UI can set it in a calmer voice.
struct IntelligenceIssue: Error, Equatable, Sendable, Identifiable {
    enum Kind: String, Equatable, Sendable {
        /// Apple Intelligence is turned off in Settings.
        case appleIntelligenceOff
        /// This device can't run Apple Intelligence.
        case deviceNotEligible
        /// The on-device model is still downloading or preparing.
        case modelNotReady
        /// The brief asks for an instrumental, which has no words to write.
        case instrumental
        /// Apple's safety guardrails declined the brief or the lyrics.
        case guardrail
        /// The model declined to answer.
        case refusal
        /// The brief and lyrics are longer than the model can read at once.
        case tooLong
        /// The requested lyric language isn't supported by the on-device model.
        case unsupportedLanguage
        /// Too many requests in a short time.
        case busy
        /// Image Playground can't make images in this app on this device.
        case imagesNotSupported
        /// Image Playground is unavailable right now.
        case imagesUnavailable
        /// The concept would show a person, which Image Playground only draws from a chosen identity.
        case imagesNeedPerson
        /// Something else failed.
        case failed
    }

    let kind: Kind
    let title: String
    let message: String
    let recovery: String?

    var id: String { kind.rawValue + message }
    var isRefusal: Bool { [.instrumental, .guardrail, .refusal, .imagesNeedPerson].contains(kind) }
    /// Whether trying the same thing again could work without the musician changing anything.
    var isTransient: Bool { [.modelNotReady, .busy, .failed].contains(kind) }

    init(_ kind: Kind, title: String? = nil, message: String? = nil, recovery: String? = nil) {
        self.kind = kind
        let words = Self.words(for: kind)
        self.title = title ?? words.title
        self.message = message ?? words.message
        self.recovery = recovery ?? words.recovery
    }

    private static var settingsPath: String {
        #if os(macOS)
        "System Settings › Apple Intelligence & Siri"
        #else
        "Settings › Apple Intelligence & Siri"
        #endif
    }

    /// Where the musician can fix this in Settings, when Apple offers an address for it: Apple Intelligence & Siri in
    /// the Mac's System Settings, for Apple Intelligence that is off. (A model still downloading needs nothing from
    /// them.) iOS gives apps no address for that pane, so there the words say where to go.
    var settingsURL: URL? {
        kind == .appleIntelligenceOff ? IntelligenceSettings.url : nil
    }

    /// Something that may clear up by itself while the app stays open (a model downloading, Image Playground getting
    /// ready), so the status is worth checking again now and then.
    var mayClearUp: Bool { [.modelNotReady, .imagesUnavailable].contains(kind) }

    /// The issue worded for the cover desk, where the take's words can't be edited: too long or in an unsupported
    /// language says what to change, and where.
    var forCovers: IntelligenceIssue {
        switch kind {
        case .tooLong:
            IntelligenceIssue(.tooLong, title: "Too long to read at once",
                              message: "The take’s brief and lyrics are longer than Apple Intelligence can read for a cover.",
                              recovery: "Shorten the brief or lyrics in Compose, then make the new take’s cover.")
        case .unsupportedLanguage:
            IntelligenceIssue(.unsupportedLanguage, title: "Language not supported",
                              message: "Apple Intelligence can’t read this take’s words in their language.",
                              recovery: "Use a language Apple Intelligence supports: in “More like”, or in Compose’s brief for a new take.")
        default: self
        }
    }

    /// One plain line for where covers are made, saying what to do: "Turn on Apple Intelligence in System Settings to
    /// draw covers."
    var coverLine: String {
        switch kind {
        case .appleIntelligenceOff: "Turn on Apple Intelligence in \(Self.settingsApp) to draw covers."
        case .modelNotReady: "Apple Intelligence is still downloading. Covers can be drawn once it’s ready."
        case .imagesUnavailable: "Image Playground isn’t available here right now, so covers can’t be drawn. It may still be downloading, or be limited by Screen Time or by region."
        case .deviceNotEligible: "Covers are drawn with Apple Intelligence, which this device doesn’t have."
        default: "\(title). \(recovery ?? message)"
        }
    }

    private static var settingsApp: String {
        #if os(macOS)
        "System Settings"
        #else
        "Settings"
        #endif
    }

    private static func words(for kind: Kind) -> (title: String, message: String, recovery: String?) {
        switch kind {
        case .appleIntelligenceOff:
            ("Apple Intelligence is off",
             "Writing lyrics and making covers use Apple Intelligence on this device.",
             "Turn it on in \(settingsPath).")
        case .deviceNotEligible:
            ("Not available on this device",
             "This device can’t run Apple Intelligence, so Cantis can’t write lyrics or make covers here.",
             nil)
        case .modelNotReady:
            ("Apple Intelligence is getting ready",
             "The on-device model is still downloading or preparing.",
             "Try again in a few minutes.")
        case .instrumental:
            ("This one’s instrumental",
             "The style asks for no vocals, so there are no words to write.",
             "Remove the instrumental tag to add lyrics.")
        case .guardrail:
            ("Couldn’t write that",
             "Apple Intelligence declined this brief.",
             "Try describing the mood or story another way.")
        case .refusal:
            ("Couldn’t write that",
             "Apple Intelligence declined to write this.",
             "Try describing the mood or story another way.")
        case .tooLong:
            ("Too long to rework at once",
             "The brief and lyrics are longer than the on-device model can read in one go.",
             "Shorten the lyrics, or write fresh ones.")
        case .unsupportedLanguage:
            ("Language not supported",
             "Apple Intelligence can’t write in this language on this device.",
             "Describe the song in a language Apple Intelligence supports on this device.")
        case .busy:
            ("Apple Intelligence is busy",
             "Too many requests arrived at once.",
             "Wait a moment and try again.")
        case .imagesNotSupported:
            ("Covers can’t be made automatically",
             "Image Playground can’t create images for Cantis on this device.",
             "Try again.")
        case .imagesUnavailable:
            ("Image Playground is unavailable",
             "Image Playground isn’t available on this device right now.",
             "It may still be downloading, or be limited by Screen Time or by region.")
        case .imagesNeedPerson:
            ("Covers can’t show people",
             "The idea for this cover included a person, which Image Playground won’t draw here.",
             "Try again for a new idea, or describe a scene without people.")
        case .failed:
            ("Something went wrong",
             "Apple Intelligence couldn’t finish.",
             "Try again.")
        }
    }
}

/// The Settings pane where Apple Intelligence is turned on, where the system offers an address for it.
enum IntelligenceSettings {
    /// System Settings › Apple Intelligence & Siri on the Mac; nil on iPhone and iPad, which offer no such address.
    static var url: URL? {
        #if os(macOS)
        URL(string: "x-apple.systempreferences:com.apple.Siri-Settings.extension")
        #else
        nil
        #endif
    }

    /// System Settings itself, for when its Apple Intelligence pane can't be opened by address.
    static var app: URL? {
        #if os(macOS)
        URL(string: "x-apple.systempreferences:")
        #else
        nil
        #endif
    }
}

#if canImport(SwiftUI)
import SwiftUI

extension OpenURLAction {
    /// Opens `url` in System Settings, or System Settings itself if the pane's address isn't accepted.
    @MainActor func intelligenceSettings(_ url: URL) {
        self(url) { accepted in
            if !accepted, let app = IntelligenceSettings.app { self(app) }
        }
    }
}
#endif

/// Whether a feature can run, and if not, why not.
enum IntelligenceAvailability: Equatable, Sendable {
    case available
    case unavailable(IntelligenceIssue)

    var isAvailable: Bool { self == .available }
    var issue: IntelligenceIssue? {
        if case .unavailable(let issue) = self { issue } else { nil }
    }
}

#if canImport(FoundationModels)
extension IntelligenceAvailability {
    /// The on-device language model's state, for lyric writing and cover concepts.
    @available(macOS 26.0, iOS 26.0, *)
    static func languageModel(_ model: SystemLanguageModel = .default) -> IntelligenceAvailability {
        switch model.availability {
        case .available:
            return .available
        case .unavailable(let reason):
            switch reason {
            case .appleIntelligenceNotEnabled: return .unavailable(IntelligenceIssue(.appleIntelligenceOff))
            case .deviceNotEligible: return .unavailable(IntelligenceIssue(.deviceNotEligible))
            case .modelNotReady: return .unavailable(IntelligenceIssue(.modelNotReady))
            @unknown default: return .unavailable(IntelligenceIssue(.failed, message: "Apple Intelligence is unavailable (\(reason))."))
            }
        }
    }
}

extension IntelligenceIssue {
    /// The issue a language model call threw, or nil for cancellation.
    @available(macOS 26.0, iOS 26.0, *)
    static func from(languageModelError error: any Error) -> IntelligenceIssue? {
        if error is CancellationError { return nil }
        if let issue = error as? IntelligenceIssue { return issue }
        #if compiler(>=6.4) // These error types are in the 27 SDKs; the macOS 26 toolchain (Swift 6.3) lacks them.
        if #available(macOS 27.0, iOS 27.0, *) {
            if let error = error as? LanguageModelError {
                switch error {
                case .contextSizeExceeded: return IntelligenceIssue(.tooLong)
                case .guardrailViolation: return IntelligenceIssue(.guardrail)
                case .refusal: return IntelligenceIssue(.refusal)
                case .rateLimited: return IntelligenceIssue(.busy)
                case .unsupportedLanguageOrLocale: return IntelligenceIssue(.unsupportedLanguage)
                case .timeout: return IntelligenceIssue(.busy, message: "Apple Intelligence took too long to answer.")
                default: return IntelligenceIssue(.failed, message: error.localizedDescription)
                }
            }
            if error is SystemLanguageModel.Error { return IntelligenceIssue(.modelNotReady) }
            if let error = error as? LanguageModelSession.Error, error == .concurrentRequests { return IntelligenceIssue(.busy) }
        }
        #endif
        #if os(macOS)
        // macOS 26 reports these; the iOS target starts at 27, where they are deprecated in favour of the above.
        if let error = error as? LanguageModelSession.GenerationError {
            switch error {
            case .exceededContextWindowSize: return IntelligenceIssue(.tooLong)
            case .guardrailViolation: return IntelligenceIssue(.guardrail)
            case .refusal: return IntelligenceIssue(.refusal)
            case .rateLimited, .concurrentRequests: return IntelligenceIssue(.busy)
            case .unsupportedLanguageOrLocale: return IntelligenceIssue(.unsupportedLanguage)
            case .assetsUnavailable: return IntelligenceIssue(.modelNotReady)
            default: return IntelligenceIssue(.failed, message: error.localizedDescription)
            }
        }
        #endif
        return IntelligenceIssue(.failed, message: error.localizedDescription)
    }
}
#endif

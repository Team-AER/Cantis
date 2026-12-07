import Foundation

/// What the DiT pipeline is being asked to do for a given generation.
///
/// Mirrors the columns in the ACE-Step v1.5 feature matrix
/// (Text2Music / Cover / Repaint / Extract). `text2musicLM` is our local
/// addition for the LM-driven hint path that the upstream calls "audio_codes".
///
/// `text2music`, `cover`, `repaint`, `extract` are wired end-to-end.
/// `text2musicLM` is reserved for future audio-code hints.
enum GenerationMode: String, Codable, CaseIterable, Identifiable, Sendable {
    case text2music
    case text2musicLM
    case cover
    case repaint
    case `extract`
    case instrumentLayer

    var id: String { rawValue }

    var taskName: String {
        switch self {
        case .text2music, .text2musicLM: "Start with words"
        case .cover: "Reimagine a clip"
        case .repaint: "Change part of a clip"
        case .extract: "Match a clip’s sound"
        case .instrumentLayer: "Add an instrument"
        }
    }

    var displayName: String {
        switch self {
        case .text2music:   return "Text → Music"
        case .text2musicLM: return "Text → Music (LM hints)"
        case .cover:        return "Cover"
        case .repaint:      return "Repaint"
        case .extract:      return "Extract"
        case .instrumentLayer: return "Instrument layer"
        }
    }

    /// Whether the engine currently knows how to run this mode.
    var isImplemented: Bool {
        switch self {
        case .text2music, .extract, .cover, .repaint, .instrumentLayer: return true
        case .text2musicLM:                            return false
        }
    }

    var requiresSourceAudio: Bool {
        self == .cover || self == .repaint || self == .instrumentLayer
    }

    var requiresReferAudio: Bool {
        self == .extract
    }

    var requiresRepaintMask: Bool {
        self == .repaint
    }

    /// The task line ACE-Step v1.5 was trained with for this mode (`acestep/constants.py`, `TASK_INSTRUCTIONS`).
    /// "Match a clip’s sound" is text-to-music with a timbre reference, not upstream's stem extraction,
    /// so it keeps the text-to-music line. Instrument layers use `InstrumentLayer.instruction`.
    var taskInstruction: String {
        switch self {
        case .cover: "Generate audio semantic tokens based on the given conditions:"
        case .repaint: "Repaint the mask area based on the given conditions:"
        case .text2music, .text2musicLM, .extract, .instrumentLayer: MusicRenderIO.textToMusicInstruction
        }
    }

    static var studioModes: [Self] { allCases.filter { $0.isImplemented && $0 != .instrumentLayer } }
}

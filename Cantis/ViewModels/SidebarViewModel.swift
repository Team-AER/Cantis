import Foundation
import Observation

enum SidebarSection: String, CaseIterable, Identifiable {
    case generate
    case record
    case history
    case soundLibrary
    case audioToAudio
    case musicEditor

    var id: String { rawValue }

    /// The toolbar destinations, in ⌘-number order.
    static let destinations: [Self] = [.generate, .record, .soundLibrary, .history, .musicEditor]

    /// Mix has its own transport, and Record plays its recording and take on the page.
    var offersPlayer: Bool { self != .musicEditor && self != .record }

    /// Audio modes share the Compose page. `audioToAudio` stays as an internal
    /// alias so existing callers can keep naming the audio entry point.
    var destination: Self { self == .audioToAudio ? .generate : self }

    /// One name per destination, used by the toolbar, window title and help.
    var title: String {
        switch self {
        case .generate, .audioToAudio: "Compose"
        case .record: "Record"
        case .history: "Library"
        case .soundLibrary: "Sounds"
        case .musicEditor: "Mix"
        }
    }
}

/// A request, from Compose or Record, to tune a sound for a model: Sounds opens the sound with that model chosen.
struct SoundTuningRequest: Equatable {
    let sound: UUID
    let model: DiTVariant
}

@MainActor
@Observable
final class SidebarViewModel {
    /// Taken by the Sounds page when it next appears.
    var soundTuning: SoundTuningRequest?

    func tune(_ sound: UUID, for model: DiTVariant) {
        soundTuning = SoundTuningRequest(sound: sound, model: model)
        selectedSection = .soundLibrary
    }

    @ObservationIgnored var hasLibraryActivity: () -> Bool = { false }
    private var expanded = false
    private var playerOrigin: SidebarSection?
    var showPlayer: Bool {
        get { expanded }
        set {
            expanded = newValue
            playerOrigin = nil
        }
    }

    var selectedSection: SidebarSection? = .generate {
        didSet {
            // Text and clip modes share the Compose page, so compare destinations.
            guard oldValue?.destination != selectedSection?.destination else { return }
            guard hasLibraryActivity() else { playerOrigin = nil; return }
            if expanded, oldValue?.offersPlayer == true {
                playerOrigin = oldValue?.destination
                expanded = false
            } else if let playerOrigin, playerOrigin == selectedSection?.destination {
                expanded = true
                self.playerOrigin = nil
            }
        }
    }

    func open(_ section: SidebarSection, in draft: GenerationViewModel) {
        let usesAudio = draft.mode.requiresSourceAudio || draft.mode.requiresReferAudio
        switch section {
        case .generate:
            // Compose keeps the starting point chosen in its own menu.
            selectedSection = usesAudio ? .audioToAudio : .generate
            return
        case .audioToAudio:
            if !usesAudio { draft.mode = .cover }
        case .record, .history, .soundLibrary, .musicEditor:
            break
        }
        selectedSection = section
    }
}

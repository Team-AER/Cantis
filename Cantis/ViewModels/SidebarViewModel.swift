import Foundation
import Observation

enum SidebarSection: String, CaseIterable, Identifiable {
    case generate
    case history
    case soundLibrary
    case audioToAudio
    case musicEditor
    case settings

    var id: String { rawValue }

    /// The four toolbar destinations, in ⌘-number order.
    static let destinations: [Self] = [.generate, .soundLibrary, .history, .musicEditor]

    var offersPlayer: Bool { self != .settings && self != .musicEditor }

    /// Audio modes share the Compose page. `audioToAudio` stays as an internal
    /// alias so existing callers can keep naming the audio entry point.
    var destination: Self { self == .audioToAudio ? .generate : self }

    /// One name per destination, used by the toolbar, window title and help.
    var title: String {
        switch self {
        case .generate, .audioToAudio: "Compose"
        case .history: "Library"
        case .soundLibrary: "Sounds"
        case .musicEditor: "Mix"
        case .settings: "Settings"
        }
    }
}

@MainActor
@Observable
final class SidebarViewModel {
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
        case .history, .soundLibrary, .musicEditor, .settings:
            break
        }
        selectedSection = section
    }
}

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

    var offersPlayer: Bool { self != .settings && self != .musicEditor }

    var title: String {
        switch self {
        case .generate: "Generate"
        case .history: "Track library"
        case .soundLibrary: "Sound library"
        case .audioToAudio: "Audio to Audio"
        case .musicEditor: "Music editor"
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
            guard oldValue != selectedSection else { return }
            guard hasLibraryActivity() else { playerOrigin = nil; return }
            if expanded, oldValue?.offersPlayer == true {
                playerOrigin = oldValue
                expanded = false
            } else if let playerOrigin, playerOrigin == selectedSection {
                expanded = true
                self.playerOrigin = nil
            }
        }
    }

    func open(_ section: SidebarSection, in draft: GenerationViewModel) {
        switch section {
        case .generate:
            draft.mode = .text2music
        case .audioToAudio:
            if !draft.mode.requiresSourceAudio && !draft.mode.requiresReferAudio { draft.mode = .cover }
        case .history, .soundLibrary, .musicEditor, .settings:
            break
        }
        selectedSection = section
    }
}

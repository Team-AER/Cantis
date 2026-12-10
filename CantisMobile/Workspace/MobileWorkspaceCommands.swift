import SwiftUI

/// What the workspace offers the hardware keyboard and the iPad menu bar. A `nil` action is unavailable.
struct MobileWorkspaceActions {
    let section: MobileSection
    /// Switches destination; `nil` while Compose or the workspace presents something that must not be stranded.
    let show: (@MainActor (MobileSection) -> Void)?
    let toggleSidebar: (@MainActor () -> Void)?
    let sidebarCollapsed: Bool
    let playPause: (@MainActor () -> Void)?
    /// Mix is the current destination, nothing covers it and no text is being edited, so Mix's own
    /// commands apply. Otherwise ⌘Z and ⇧⌘Z stay with the system's text undo.
    let mixCommandsApply: Bool
}

/// The Mix page's keyboard actions; `nil` when unavailable. The workspace only offers them while
/// `MobileWorkspaceActions.mixCommandsApply` holds.
struct MobileMixActions {
    let removeTrack: (@MainActor () -> Void)?
    let undo: (@MainActor () -> Void)?
    let redo: (@MainActor () -> Void)?
}

extension FocusedValues {
    @Entry var mobileWorkspace: MobileWorkspaceActions?
    @Entry var mobileMix: MobileMixActions?
}

/// Keyboard shortcuts as menu commands, so they need no hidden controls in the accessibility tree and are
/// listed when ⌘ is held. ⌘1–⌘5 switch destinations (Compose, Record, Sounds, Library,
/// Mix), ⌘, opens Models, ⌘\ folds
/// the sidebar, Space plays or pauses (or, in Record, starts and stops a recording), and in Mix ⌘Z, ⇧⌘Z and Delete
/// undo, redo and remove the selected track. Compose and Record own ⌘↩.
/// Bare keys come after text entry, so Space and Delete still type in a focused field.
struct MobileWorkspaceCommands: Commands {
    @FocusedValue(\.mobileWorkspace) private var workspace
    @FocusedValue(\.mobileMix) private var mix

    var body: some Commands {
        CommandGroup(replacing: .appSettings) {
            destination("Models…", .models, key: ",")
        }
        CommandGroup(before: .sidebar) {
            ForEach(Array(MobileSection.pages.enumerated()), id: \.element) { index, section in
                destination(section.rawValue, section, key: KeyEquivalent(Character(String(index + 1))))
            }
            Divider()
            Button(workspace?.sidebarCollapsed == true ? "Expand Sidebar" : "Collapse Sidebar") {
                workspace?.toggleSidebar?()
            }
            .keyboardShortcut("\\", modifiers: .command)
            .disabled(workspace?.toggleSidebar == nil)
        }
        CommandMenu("Controls") {
            Button("Play or Pause") { workspace?.playPause?() }
                .keyboardShortcut(.space, modifiers: [])
                .disabled(workspace?.playPause == nil)
        }
        // Mix takes over Undo and Redo only while its commands apply, so text fields keep the system's own.
        if mixCommandsApply {
            CommandGroup(replacing: .undoRedo) {
                Button("Undo Mix Edit") { mix?.undo?() }
                    .keyboardShortcut("z", modifiers: .command)
                    .disabled(mix?.undo == nil)
                Button("Redo Mix Edit") { mix?.redo?() }
                    .keyboardShortcut("z", modifiers: [.command, .shift])
                    .disabled(mix?.redo == nil)
            }
        }
        CommandGroup(after: .pasteboard) {
            Button("Remove Track") { mix?.removeTrack?() }
                .keyboardShortcut(.delete, modifiers: [])
                .disabled(!mixCommandsApply || mix?.removeTrack == nil)
        }
    }

    private var mixCommandsApply: Bool { workspace?.mixCommandsApply == true }

    private func destination(_ title: String, _ section: MobileSection, key: KeyEquivalent) -> some View {
        Button(title) { workspace?.show?(section) }
            .keyboardShortcut(key, modifiers: .command)
            .disabled(workspace?.show == nil)
    }
}

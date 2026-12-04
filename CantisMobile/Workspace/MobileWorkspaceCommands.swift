import SwiftUI

/// What the workspace offers the hardware keyboard and the iPad menu bar. A `nil` action is unavailable.
struct MobileWorkspaceActions {
    let section: MobileSection
    /// Switches destination; `nil` while Compose or the workspace presents something that must not be stranded.
    let show: (@MainActor (MobileSection) -> Void)?
    let toggleSidebar: (@MainActor () -> Void)?
    let sidebarCollapsed: Bool
    let playPause: (@MainActor () -> Void)?
    /// A text field or text view is being edited, so bare keys belong to it.
    let typing: Bool
}

/// The Mix page's keyboard actions. The workspace only offers them while Mix is the current destination.
struct MobileMixActions {
    let removeTrack: (@MainActor () -> Void)?
}

extension FocusedValues {
    @Entry var mobileWorkspace: MobileWorkspaceActions?
    @Entry var mobileMix: MobileMixActions?
}

/// Keyboard shortcuts as menu commands, so they need no hidden controls in the accessibility tree and are
/// listed when ⌘ is held. ⌘1–⌘3 switch destinations, ⌘, opens Models, ⌘\ folds the sidebar, Space plays or
/// pauses and Delete removes the selected mix track. Compose owns ⌘↩ and Mix's toolbar owns ⌘Z and ⇧⌘Z.
/// Bare keys come after text entry, so Space and Delete still type in a focused field.
struct MobileWorkspaceCommands: Commands {
    @FocusedValue(\.mobileWorkspace) private var workspace
    @FocusedValue(\.mobileMix) private var mix

    var body: some Commands {
        CommandGroup(replacing: .appSettings) {
            destination("Models…", .models, key: ",")
        }
        CommandGroup(before: .sidebar) {
            destination(MobileSection.compose.rawValue, .compose, key: "1")
            destination(MobileSection.library.rawValue, .library, key: "2")
            destination(MobileSection.mix.rawValue, .mix, key: "3")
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
        CommandGroup(after: .pasteboard) {
            Button("Remove Track") { mix?.removeTrack?() }
                .keyboardShortcut(.delete, modifiers: [])
                .disabled(workspace?.section != .mix || workspace?.typing != false || mix?.removeTrack == nil)
        }
    }

    private func destination(_ title: String, _ section: MobileSection, key: KeyEquivalent) -> some View {
        Button(title) { workspace?.show?(section) }
            .keyboardShortcut(key, modifiers: .command)
            .disabled(workspace?.show == nil)
    }
}

import SwiftUI

struct WorkspaceToolbar: ToolbarContent {
    let tasks: [WorkspaceTaskActivity]
    let playback: WorkspacePlaybackActivity?
    let windowWidth: CGFloat

    private var sharesTrailingRoom: Bool { playback != nil && !tasks.isEmpty }
    private var extraWidth: CGFloat { max(0, windowWidth - AppConstants.minimumWindowWidth) }
    private var playbackWidth: CGFloat { sharesTrailingRoom ? min(246, 202 + extraWidth * 0.28) : 234 }
    private var progressWidth: CGFloat { sharesTrailingRoom ? min(150, 125 + extraWidth * 0.11) : 147 }
    private let actionWidth: CGFloat = 32

    private var tabDensity: WorkspaceTabDensity {
        // Reserve room for the window controls and the trailing group. AppKit
        // can shift the principal item as playback and progress expand.
        let leading: CGFloat = 100
        let trailing = (playback == nil ? 0 : playbackWidth + 7)
            + (tasks.isEmpty ? 36 : progressWidth) + 2 * actionWidth + 26
        let available = windowWidth - leading - trailing
        if available >= 420 { return .labeled }
        if available >= 310 { return .dense }
        return .icons
    }

    var body: some ToolbarContent {
        ToolbarItem(placement: .principal) {
            WorkspaceHeader(density: tabDensity)
        }
        .sharedBackgroundVisibility(.hidden)

        ToolbarItem(placement: .primaryAction) {
            HStack(spacing: 3) {
                if let playback {
                    WorkspaceToolbarPlayback(playback: playback, width: playbackWidth)
                    separator
                }
                WorkspaceProgressMenu(tasks: tasks, width: progressWidth)
                separator
                HStack(spacing: 0) {
                    WorkspacePlayerButton(width: actionWidth)
                    WorkspaceSettingsButton(width: actionWidth)
                }
                .buttonStyle(.plain)
            }
            .padding(.horizontal, 3)
            .fixedSize()
            .accessibilityElement(children: .contain)
            .accessibilityLabel("Workspace activity and controls")
        }
    }

    private var separator: some View {
        Rectangle().fill(.primary.opacity(0.14))
            .frame(width: 1, height: 15)
            .accessibilityHidden(true)
    }
}

private enum WorkspaceTabDensity: Equatable {
    case labeled, dense, icons

    var horizontalInset: CGFloat {
        switch self {
        case .labeled: 12
        case .dense: 9
        case .icons: 10
        }
    }

    var fontSize: CGFloat { self == .dense ? 12 : 13 }

    /// Every tab draws the same parts whether or not it is selected, so a
    /// selection change only moves the capsule.
    var showsIcon: Bool { self != .dense }
    var showsTitle: Bool { self != .icons }
}

private struct WorkspaceHeader: View {
    let density: WorkspaceTabDensity
    @Environment(SidebarViewModel.self) private var sidebar
    @Environment(GenerationViewModel.self) private var draft
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Namespace private var selection

    var body: some View {
        HStack(spacing: 2) {
            ForEach(Array(SidebarSection.destinations.enumerated()), id: \.element) { index, section in
                destination(section, symbol: symbol(for: section),
                            shortcut: KeyEquivalent(Character(String(index + 1))))
            }
        }
        .padding(3)
        .fixedSize()
        .glassEffect(.regular, in: Capsule())
        .animation(reduceMotion ? nil : .smooth(duration: 0.24), value: sidebar.selectedSection)
        .animation(reduceMotion ? nil : .smooth(duration: 0.24), value: density)
        .accessibilityElement(children: .contain)
        .accessibilityLabel("Workspace navigation")
        .accessibilityIdentifier("workspace-navigation")
    }

    private func symbol(for section: SidebarSection) -> String {
        switch section {
        case .generate, .audioToAudio: "music.note"
        case .soundLibrary: "square.stack.3d.up"
        case .history: "clock.arrow.circlepath"
        case .musicEditor: "slider.horizontal.3"
        case .settings: "gearshape"
        }
    }

    private func destination(_ section: SidebarSection, symbol: String, shortcut: KeyEquivalent) -> some View {
        WorkspaceHeaderButton(title: section.title, symbol: symbol, selected: sidebar.selectedSection?.destination == section,
                              density: density, selection: selection) {
            sidebar.open(section, in: draft)
        }
        .keyboardShortcut(shortcut, modifiers: .command)
        .accessibilityIdentifier("rail-" + section.rawValue)
        .help(section.title + " (⌘" + String(shortcut.character) + ")")
    }
}

private func workspaceToolbarIcon(_ symbol: String, width: CGFloat) -> some View {
    Image(systemName: symbol)
        .font(.system(size: 15, weight: .medium))
        .frame(width: width, height: 32)
        .contentShape(.rect)
}

private struct WorkspacePlayerButton: View {
    let width: CGFloat
    @Environment(SidebarViewModel.self) private var sidebar
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        let open = sidebar.showPlayer && (sidebar.selectedSection?.offersPlayer ?? true)
        let title = open ? "Hide player" : "Show player"
        Button {
            if sidebar.selectedSection?.offersPlayer == false { sidebar.selectedSection = .history }
            withAnimation(reduceMotion ? nil : .smooth(duration: 0.22)) { sidebar.showPlayer = !open }
        } label: {
            workspaceToolbarIcon("sidebar.right", width: width)
        }
        .symbolVariant(open ? .fill : .none)
        .accessibilityLabel(title)
        .accessibilityIdentifier("rail-player")
        .accessibilityValue(open ? "Open" : "Closed")
        .keyboardShortcut("p", modifiers: [.option, .command])
        .help(title + " (⌥⌘P)")
    }
}

private struct WorkspaceSettingsButton: View {
    let width: CGFloat
    @Environment(SidebarViewModel.self) private var sidebar
    @Environment(GenerationViewModel.self) private var draft

    var body: some View {
        Button {
            sidebar.open(.settings, in: draft)
        } label: {
            workspaceToolbarIcon("gearshape", width: width)
        }
        .symbolVariant(sidebar.selectedSection == .settings ? .fill : .none)
        .accessibilityLabel("Settings")
        .accessibilityAddTraits(sidebar.selectedSection == .settings ? .isSelected : [])
        .accessibilityIdentifier("rail-settings")
        .keyboardShortcut(",", modifiers: .command)
        .help("Settings (⌘,)")
    }
}

private struct WorkspaceHeaderButton: View {
    let title: String
    let symbol: String
    let selected: Bool
    let density: WorkspaceTabDensity
    let selection: Namespace.ID
    let action: () -> Void

    @State private var hovered = false
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        Button(action: action) {
            HStack(spacing: 6) {
                if density.showsIcon {
                    Image(systemName: symbol)
                        .frame(width: 16)
                        .accessibilityHidden(true)
                }
                if density.showsTitle {
                    Text(title)
                }
            }
                .font(.system(size: density.fontSize, weight: .medium))
                .padding(.horizontal, density.horizontalInset)
                .frame(height: 30)
                .foregroundStyle(selected ? StudioPalette.ink : Color.primary)
                .background {
                    if selected {
                        Capsule().fill(StudioPalette.cobalt.opacity(0.19))
                            .matchedGeometryEffect(id: "destination", in: selection)
                    } else if hovered {
                        Capsule().fill(.primary.opacity(0.075))
                    }
                }
                .contentShape(Capsule())
        }
        .buttonStyle(.plain)
        .onHover { hovered = $0 }
        .animation(reduceMotion ? nil : .easeOut(duration: 0.15), value: hovered)
        .accessibilityLabel(title)
        .accessibilityAddTraits(selected ? .isSelected : [])
    }
}

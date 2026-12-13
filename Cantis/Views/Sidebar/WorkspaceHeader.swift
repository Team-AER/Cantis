import SwiftUI
import UniformTypeIdentifiers

struct WorkspaceToolbar: ToolbarContent {
    let tasks: [WorkspaceTaskActivity]
    let playback: WorkspacePlaybackActivity?
    let windowWidth: CGFloat

    private var sharesTrailingRoom: Bool { playback != nil && !tasks.isEmpty }
    /// The widths below were tuned at this window width. Narrower windows only
    /// shorten the playback title, so both pills and icon tabs still fit at 720 pt.
    private static let sizingAnchor: CGFloat = 820
    private var extraWidth: CGFloat { windowWidth - Self.sizingAnchor }
    private var playbackWidth: CGFloat {
        sharesTrailingRoom ? min(246, max(184, 202 + extraWidth * 0.28)) : 234
    }
    private var progressWidth: CGFloat { sharesTrailingRoom ? min(150, 125 + max(0, extraWidth) * 0.11) : 172 }
    private let actionWidth: CGFloat = 32

    private var tabDensity: WorkspaceTabDensity {
        // Reserve room for the window controls and the trailing group. AppKit
        // can shift the principal item as playback and progress expand.
        let leading: CGFloat = 158
        let trailing = (playback == nil ? 0 : playbackWidth + 7)
            + (tasks.isEmpty ? 36 : progressWidth) + 2 * actionWidth + 26
        let available = windowWidth - leading - trailing
        // Five tabs: labeled they need about 440 pt, dense about 350.
        if available >= 480 { return .labeled }
        if available >= 380 { return .dense }
        return .icons
    }

    var body: some ToolbarContent {
        ToolbarItem(placement: .navigation) {
            Text(AppConstants.appName)
                .font(.headline)
                .fixedSize()
        }
        .sharedBackgroundVisibility(.hidden)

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
    @Environment(MusicEditorViewModel.self) private var editor
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Namespace private var selection
    /// The spring-loaded tab, Mix or Compose, that a drag of audio is resting on.
    @State private var springTarget: SidebarSection?
    /// The destination the capsule sits on. It follows the sidebar's selection inside an explicit animation:
    /// a toolbar item does not animate a model change through `.animation(_:value:)`, so the capsule would jump.
    @State private var shownSection: SidebarSection?

    private var shownDestination: SidebarSection? { (shownSection ?? sidebar.selectedSection)?.destination }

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
        .onChange(of: sidebar.selectedSection, initial: true) { _, section in
            withAnimation(reduceMotion ? nil : StudioMotion.quick) { shownSection = section }
        }
        .animation(reduceMotion ? nil : StudioMotion.quick, value: density)
        .accessibilityElement(children: .contain)
        .accessibilityLabel("Workspace navigation")
        .accessibilityIdentifier("workspace-navigation")
        // Spring-loaded: a drag that rests on Mix opens Mix, where it can land on a lane, and one that rests on
        // Compose opens Compose, where it can land on a clip slot. The same dwell as the iPhone and iPad.
        .task(id: springTarget) {
            guard let target = springTarget, sidebar.selectedSection?.destination != target else { return }
            try? await Task.sleep(for: .milliseconds(600))
            if !Task.isCancelled { sidebar.open(target, in: draft) }
        }
    }

    private func symbol(for section: SidebarSection) -> String {
        switch section {
        case .generate, .audioToAudio: "music.note"
        case .record: "record.circle"
        case .soundLibrary: "square.stack.3d.up"
        case .history: "clock.arrow.circlepath"
        case .musicEditor: "slider.horizontal.3"
        }
    }

    @ViewBuilder
    private func destination(_ section: SidebarSection, symbol: String, shortcut: KeyEquivalent) -> some View {
        let tab = WorkspaceHeaderButton(title: section.title, symbol: symbol, selected: shownDestination == section,
                                        dropTargeted: springTarget == section,
                                        density: density, selection: selection) {
            sidebar.open(section, in: draft)
        }
        .keyboardShortcut(shortcut, modifiers: .command)
        .accessibilityIdentifier("rail-" + section.rawValue)
        .studioDemoCell("tab", SidebarSection.destinations.firstIndex(of: section))
        switch section {
        case .musicEditor:
            tab
                .help(section.title + " (⌘" + String(shortcut.character) + ") · Drop audio here to add it to the mix")
                .onDrop(of: AudioDropDelegate.types, delegate: mixTabDrop)
                .studioDemoDropTarget("mix-tab", mixTabDrop)
        case .generate:
            tab
                .help(section.title + " (⌘" + String(shortcut.character) + ")")
                .onDrop(of: AudioDropDelegate.types, delegate: composeTabDrop)
                .studioDemoDropTarget("compose-tab", composeTabDrop)
        default:
            tab.help(section.title + " (⌘" + String(shortcut.character) + ")")
        }
    }

    private var mixTabDrop: AudioDropDelegate {
        AudioDropDelegate(targeted: { spring(.musicEditor, $0) }) { audio, _ in addToMix(audio) }
    }

    /// Compose only opens: its clip slots are on the page, so the tab takes no drop of its own.
    private var composeTabDrop: AudioDropDelegate {
        AudioDropDelegate(takesDrops: false, targeted: { spring(.generate, $0) }) { _, _ in }
    }

    private func spring(_ section: SidebarSection, _ resting: Bool) {
        #if DEBUG
        DemoMouse.noteDrop((resting ? "marked " : "unmarked ") + section.title)
        #endif
        if resting {
            springTarget = section
        } else if springTarget == section {
            springTarget = nil
        }
    }

    /// A drop on the tab itself adds the audio after the last track and opens Mix. If the editor
    /// can't take it, Mix opens on the reason.
    private func addToMix(_ audio: [URL]) {
        editor.importFiles(audio)
        sidebar.selectedSection = .musicEditor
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
    @Environment(HistoryViewModel.self) private var history
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        let open = sidebar.showPlayer && (sidebar.selectedSection?.offersPlayer ?? true)
        let title = open ? "Hide player" : "Show player"
        Button {
            if sidebar.selectedSection?.offersPlayer == false {
                // The take player sits beside the takes.
                history.collection = .takes
                sidebar.selectedSection = .history
            }
            withAnimation(reduceMotion ? nil : StudioMotion.layout) { sidebar.showPlayer = !open }
        } label: {
            workspaceToolbarIcon("sidebar.right", width: width)
        }
        .symbolVariant(open ? .fill : .none)
        .accessibilityLabel(title)
        .accessibilityIdentifier("rail-player")
        .studioDemoCell("toolbar", name: "player")
        .accessibilityValue(open ? "Open" : "Closed")
        .keyboardShortcut("p", modifiers: [.option, .command])
        .help(title + " (⌥⌘P)")
    }
}

/// Opens the Settings window. The app menu's Settings… item owns ⌘,.
private struct WorkspaceSettingsButton: View {
    let width: CGFloat
    @Environment(\.openSettings) private var openSettings

    var body: some View {
        Button {
            openSettings()
        } label: {
            workspaceToolbarIcon("gearshape", width: width)
        }
        .accessibilityLabel("Settings")
        .accessibilityIdentifier("rail-settings")
        .studioDemoCell("toolbar", name: "settings")
        .help("Settings (⌘,)")
    }
}

private struct WorkspaceHeaderButton: View {
    let title: String
    let symbol: String
    let selected: Bool
    let dropTargeted: Bool
    let density: WorkspaceTabDensity
    let selection: Namespace.ID
    let action: () -> Void

    @State private var hovered = false
    #if DEBUG
    @Environment(\.studioDemoKey) private var demoKey
    #endif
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
                .overlay {
                    if dropTargeted {
                        Capsule().fill(StudioPalette.cobalt.opacity(0.24))
                            .overlay { Capsule().strokeBorder(StudioPalette.ink, lineWidth: 1.5) }
                            .allowsHitTesting(false)
                    }
                }
                .contentShape(Capsule())
        }
        .buttonStyle(.plain)
        .onHover { hovered = $0 }
        #if DEBUG
        .onChange(of: hovered) { _, now in DemoMouse.noteHover(demoKey, now) }
        #endif
        .animation(reduceMotion ? nil : StudioMotion.hover, value: hovered)
        .animation(reduceMotion ? nil : StudioMotion.hover, value: dropTargeted)
        .accessibilityLabel(title)
        .accessibilityAddTraits(selected ? .isSelected : [])
    }
}

import SwiftUI

private enum MobileSection: String, CaseIterable, Identifiable {
    case compose = "Compose", library = "Library", mix = "Mix", models = "Models"
    var id: Self { self }

    var symbol: String {
        switch self {
        case .compose: "music.note"
        case .library: "square.stack"
        case .mix: "slider.horizontal.3"
        case .models: "cube"
        }
    }

    /// Destinations in the tab bar. Models is reached from the Compose masthead on a phone,
    /// and from the foot of the sidebar when there is room for one.
    static func tabs(wide: Bool) -> [Self] { wide ? allCases : [.compose, .library, .mix] }

    var shortcut: KeyEquivalent? {
        switch self {
        case .compose: "1"
        case .library: "2"
        case .mix: "3"
        case .models: nil
        }
    }
}

struct MobileWorkspace: View {
    let studio: MobileStudio
    let player: MobilePlayer
    let mix: MobileMixStudio
    let installer: MobilePackInstaller
    @Environment(\.horizontalSizeClass) private var sizeClass
    @Environment(\.dynamicTypeSize) private var type
    @ScaledMetric(relativeTo: .body) private var navigationLabelWidth: CGFloat = 76
    @State private var selection: MobileSection = .compose
    @State private var requestedTake: UUID?
    @State private var sleeveSession = MobileSleeveSession()
    @State private var composeWaveforms = MobileComposeWaveforms()
    @State private var notice: String?
    @State private var isWide = false
    @State private var showingModels = false

    private var activity: MobileRenderActivity? {
        studio.active == nil ? nil : MobileRenderActivity(studio.renderProgress, cancelling: studio.cancelling)
    }

    var body: some View {
        GeometryReader { geometry in
            let wide = sizeClass == .regular && geometry.size.width >= (type.isAccessibilitySize ? 950 : 760)
            HStack(spacing: 0) {
                if wide { sidebar }
                TabView(selection: $selection) {
                    ForEach(MobileSection.tabs(wide: wide)) { section in
                        Tab(section.rawValue, systemImage: section.symbol, value: section) {
                            Group {
                                if section == .library {
                                    pane(section, wide: wide)
                                } else {
                                    NavigationStack { pane(section, wide: wide) }
                                }
                            }
                            .environment(\.horizontalSizeClass, wide ? .regular : .compact)
                        }
                    }
                }
                .tabViewStyle(.tabBarOnly)
            }
            .onChange(of: wide, initial: true) { _, wide in
                isWide = wide
                if wide, showingModels {
                    showingModels = false
                    selection = .models
                } else if !wide, selection == .models {
                    selection = .compose
                    showingModels = true
                }
            }
        }
        .background { keyboardShortcuts }
        .sheet(isPresented: $showingModels) { modelsSheet }
        .sensoryFeedback(.start, trigger: studio.active?.id) { _, id in id != nil }
        .sensoryFeedback(.success, trigger: studio.latestResultID) { _, id in
            id != nil && studio.history.first { $0.id == id }?.status == .complete
        }
        .environment(sleeveSession)
        .background(StudioPalette.backdrop.ignoresSafeArea())
        .tint(StudioPalette.ink)
        .onChange(of: MobileComposeWaveforms.requests(for: studio.draft, active: selection == .compose), initial: true) { _, requests in
            composeWaveforms.update(requests)
        }
        .onChange(of: selection) { _, _ in
            UIApplication.shared.sendAction(#selector(UIResponder.resignFirstResponder),
                                            to: nil, from: nil, for: nil)
        }
        .onChange(of: activity?.title) { _, title in
            if let title { AccessibilityNotification.Announcement(title).post() }
        }
        .onChange(of: studio.latestResultID) { _, id in
            if let id, let result = studio.history.first(where: { $0.id == id }) {
                let text = result.status == .complete ? "Take ready in Library." : "Render \(result.status.libraryTitle.lowercased())."
                AccessibilityNotification.Announcement(text).post()
            }
        }
        .onOpenURL { url in
            if url.isFileURL { openInMix(url) }
        }
        .alert("Cantis", isPresented: Binding(get: { notice != nil }, set: { if !$0 { notice = nil } })) {
            Button("OK", role: .cancel) { notice = nil }
        } message: { Text(notice ?? "") }
    }

    private var sidebar: some View {
        GeometryReader { bounds in
            ScrollView {
                VStack(alignment: .leading, spacing: 4) {
                    Text("Cantis")
                        .font(.system(.largeTitle, design: .serif, weight: .medium).italic())
                        .tracking(-1.6)
                        .padding(.leading, 12).padding(.bottom, 28)
                    ForEach([MobileSection.compose, .library, .mix]) { section in
                        navigationButton(section)
                    }
                    Spacer(minLength: 28)
                    Divider().padding(.horizontal, 10).padding(.bottom, 6)
                    navigationButton(.models)
                }
                .padding(.horizontal, 12)
                .padding(.vertical, 22)
                .frame(minHeight: bounds.size.height, alignment: .topLeading)
            }
        }
        .frame(width: type.isAccessibilitySize ? max(218, navigationLabelWidth + 48) : max(168, navigationLabelWidth + 92))
        .background(StudioPalette.panel.ignoresSafeArea())
        .overlay(alignment: .trailing) { Rectangle().fill(StudioPalette.rule).frame(width: 1).ignoresSafeArea() }
    }

    private func navigationButton(_ section: MobileSection) -> some View {
        let selected = selection == section
        return Button { selection = section } label: {
            HStack(spacing: 9) {
                if !type.isAccessibilitySize {
                    Image(systemName: section.symbol)
                        .frame(width: 22)
                        .foregroundStyle(selected ? StudioPalette.ink : .secondary)
                }
                Text(section.rawValue)
                    .font(.body.weight(selected ? .semibold : .regular))
                    .fixedSize(horizontal: true, vertical: true)
                    .layoutPriority(1)
                Spacer(minLength: 0)
            }
            .padding(.horizontal, 12)
            .frame(maxWidth: .infinity, minHeight: 48, alignment: .leading)
            .background(selected ? StudioPalette.ink.opacity(0.14) : .clear, in: Capsule())
            .contentShape(.rect)
        }
        .buttonStyle(.plain)
        .contentShape(.hoverEffect, Capsule())
        .hoverEffect(.highlight)
        .accessibilityAddTraits(selected ? .isSelected : [])
        .accessibilityIdentifier("workspace-nav-\(section.rawValue)")
    }

    /// On a phone Models opens over the current page. With a sidebar it is a destination of its own.
    private func openModels() {
        if isWide { selection = .models } else { showingModels = true }
    }

    private var modelsSheet: some View {
        MobileModelsView(studio: studio, installer: installer)
            .safeAreaInset(edge: .top, spacing: 0) {
                HStack {
                    Spacer()
                    Button("Done") { showingModels = false }
                        .buttonStyle(MobileStudioButtonStyle(.secondary))
                        .keyboardShortcut(.cancelAction)
                        .accessibilityIdentifier("models-done")
                }
                .padding(.horizontal, 20)
                .padding(.top, 12)
            }
            .environment(\.horizontalSizeClass, .compact)
            .environment(sleeveSession)
            .presentationDragIndicator(.visible)
            .presentationBackground(StudioPalette.backdrop)
            .tint(StudioPalette.ink)
            .preferredColorScheme(.dark)
    }

    /// Hardware keyboard: ⌘1–⌘3 switch destinations, ⌘↩ runs the Compose action and ⌘, opens Models.
    private var keyboardShortcuts: some View {
        let compose = MobileComposeAction(studio: studio)
        let composeAvailable = selection == .compose && !showingModels && !mix.busy && !installer.isInstalling
        return ZStack {
            ForEach(MobileSection.tabs(wide: false)) { section in
                if let key = section.shortcut {
                    Button(section.rawValue) {
                        showingModels = false
                        selection = section
                    }
                    .keyboardShortcut(key, modifiers: .command)
                }
            }
            Button(compose.title) {
                UIApplication.shared.sendAction(#selector(UIResponder.resignFirstResponder), to: nil, from: nil, for: nil)
                compose.perform(openModels: openModels)
            }
            .keyboardShortcut(.return, modifiers: .command)
            .disabled(!composeAvailable || !compose.isEnabled)
            Button("Models") { openModels() }
                .keyboardShortcut(",", modifiers: .command)
        }
        .frame(width: 0, height: 0)
        .opacity(0)
        .allowsHitTesting(false)
        .accessibilityHidden(true)
    }

    private func openInMix(_ url: URL) {
        guard studio.active == nil else {
            notice = "Finish or cancel the render before adding audio to a mix."
            return
        }
        player.stop()
        selection = .mix
        mix.add(url)
    }

    private func pane(_ section: MobileSection, wide: Bool) -> some View {
        workspace(section)
            .background(StudioPalette.backdrop.ignoresSafeArea())
            .safeAreaInset(edge: .bottom, spacing: 0) { status(for: section) }
            // Apply this inside the destination so a dismissed keyboard cannot shorten the iPad editor after rotation.
            .ignoresSafeArea(.keyboard, edges: section == .mix || section == .models ? .bottom : [])
            .toolbarVisibility(wide ? .hidden : .visible, for: .tabBar)
    }

    @ViewBuilder private func workspace(_ section: MobileSection) -> some View {
        switch section {
        case .compose:
            MobileComposeView(studio: studio, waveforms: composeWaveforms, openModels: openModels)
                .disabled(mix.busy || installer.isInstalling)
        case .library:
            MobileLibraryView(studio: studio, player: player, requestedTake: $requestedTake,
                              compose: { selection = .compose }, reuse: { run in
                studio.reuse(run)
                selection = .compose
            }, useReference: { recording in
                do {
                    try studio.useReference(recording)
                    selection = .compose
                } catch { notice = error.localizedDescription }
            }, addToMix: openInMix)
        case .mix:
            MobileMixView(mix: mix) { url in
                try await studio.useSource(url)
                selection = .compose
            }
            .disabled(studio.active != nil)
        case .models:
            MobileModelsView(studio: studio, installer: installer)
        }
    }

    @ViewBuilder private func status(for section: MobileSection) -> some View {
        if section != .compose, let activity {
            MobileRenderStrip(activity: activity) { selection = .compose }
        } else if let id = studio.latestResultID, let result = studio.history.first(where: { $0.id == id }) {
            MobileStatusPill {
                HStack(spacing: 4) {
                    Button {
                        requestedTake = id
                        selection = .library
                    } label: {
                        HStack(spacing: 10) {
                            Image(systemName: result.status.librarySymbol).foregroundStyle(StudioPalette.ink)
                            Text(result.status == .complete ? "Take ready" : "Take \(result.status.libraryTitle.lowercased())")
                                .font(.subheadline.weight(.semibold))
                            Spacer(minLength: 0)
                            Image(systemName: "chevron.right").font(.caption.weight(.semibold)).foregroundStyle(.secondary)
                        }
                        .padding(.leading, 6)
                        .frame(minHeight: 44)
                        .contentShape(Capsule())
                    }
                    .buttonStyle(.plain)
                    .accessibilityIdentifier("render-result")
                    .accessibilityHint("Opens the take in Library.")
                    Button("Dismiss", systemImage: "xmark") { studio.acknowledgeResult(id) }
                        .labelStyle(.iconOnly)
                        .frame(minWidth: 44, minHeight: 44)
                }
            }
        } else if section == .compose && (mix.busy || installer.isInstalling) {
            Button(mix.busy ? "View mix operation" : "View model installation") {
                if mix.busy { selection = .mix } else { openModels() }
            }
            .buttonStyle(MobileStudioButtonStyle(.secondary))
            .padding(.vertical, 4)
        } else if section != .mix && mix.isPlaying {
            MobileStatusPill {
                HStack {
                    Button("Pause mix", systemImage: "pause.fill") { mix.stop() }
                        .labelStyle(.iconOnly).frame(minWidth: 44, minHeight: 44)
                    Button(mix.session.title) { selection = .mix }.lineLimit(1)
                    Spacer(minLength: 0)
                }
            }
        } else if section != .library, let url = player.url, section != .mix || player.isPlaying {
            let title = studio.history.first { $0.audio == url }?.libraryTitle ?? url.deletingPathExtension().lastPathComponent
            MobilePlaybackStrip(title: title, elapsed: player.currentTime, playing: player.isPlaying) {
                do { try player.toggle(url) } catch { notice = error.localizedDescription }
            }
        }
    }
}

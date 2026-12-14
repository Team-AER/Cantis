import SwiftUI
import UniformTypeIdentifiers

enum MobileSection: String, CaseIterable, Identifiable {
    case compose = "Compose", record = "Record", sounds = "Sounds", library = "Library", mix = "Mix", models = "Models"
    var id: Self { self }

    var symbol: String {
        switch self {
        case .compose: "music.note"
        case .record: "record.circle"
        case .sounds: "waveform"
        case .library: "square.stack"
        case .mix: "slider.horizontal.3"
        case .models: "cube"
        }
    }

    /// Destinations in the tab bar. Models is reached from the Compose masthead on a phone,
    /// and from the foot of the sidebar when there is room for one.
    static func tabs(wide: Bool) -> [Self] { wide ? allCases : pages }

    /// The studio's pages, in the order the tab bar, the sidebar and ⌘1… list them.
    static let pages: [Self] = [.compose, .record, .sounds, .library, .mix]

    /// The page whose render the render strip leads back to.
    init(origin: MobileRenderOrigin) {
        self = origin == .record ? .record : .compose
    }
}

/// Whether the iPad sidebar shows labels or only icons. Stored, so the choice survives relaunch.
enum MobileSidebarChoice: String {
    case automatic, expanded, collapsed

    /// Below this width Mix needs the room, so the automatic sidebar folds to icons there.
    static let mixCollapseWidth: CGFloat = 1100

    /// `folded` is true while an unfolded hinge creases the window. The automatic sidebar then folds to icons
    /// on every page, so each half of the screen holds one column of the page.
    func isCollapsed(in section: MobileSection, width: CGFloat, folded: Bool = false) -> Bool {
        switch self {
        case .collapsed: true
        case .expanded: false
        case .automatic: folded || (section == .mix && width < Self.mixCollapseWidth)
        }
    }

    /// The choice after the musician toggles the sidebar. A wish that matches the automatic rule returns to it,
    /// so expanding over a narrow Mix sticks while collapsing it again restores the automatic behaviour.
    func toggled(in section: MobileSection, width: CGFloat, folded: Bool = false) -> Self {
        let collapse = !isCollapsed(in: section, width: width, folded: folded)
        if collapse == Self.automatic.isCollapsed(in: section, width: width, folded: folded) { return .automatic }
        return collapse ? .collapsed : .expanded
    }
}

/// What Space plays or pauses. Something audible is paused first; otherwise Mix plays the mix, Record starts or
/// stops a recording while it is ready to record, and the other destinations resume the loaded take.
enum MobileSpaceTarget: Equatable {
    case take, mix, record

    static func resolve(inMix: Bool, mixAvailable: Bool, mixPlaying: Bool, takeLoaded: Bool, takePlaying: Bool,
                        recordCapture: Bool = false, recording: Bool = false) -> Self? {
        if recording { return .record }
        if takePlaying { return .take }
        if mixPlaying { return .mix }
        if inMix { return mixAvailable ? .mix : nil }
        if recordCapture { return .record }
        return takeLoaded ? .take : nil
    }
}

struct MobileWorkspace: View {
    let studio: MobileStudio
    let player: MobilePlayer
    let mix: MobileMixStudio
    let installer: MobilePackInstaller
    let record: MobileRecordRoom
    /// A model shared from a Mac, while it imports and briefly after (see `MobileModelHandoffReceiver`).
    @Environment(MobileModelHandoff.self) private var handoff: MobileModelHandoff?
    @Environment(\.horizontalSizeClass) private var sizeClass
    @Environment(\.dynamicTypeSize) private var type
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(MobileIntelligence.self) private var intelligence: MobileIntelligence?
    @Environment(MobileSoundShelf.self) private var shelf: MobileSoundShelf?
    @ScaledMetric(relativeTo: .body) private var navigationLabelWidth: CGFloat = 76
    @AppStorage("workspace.sidebar") private var sidebarChoice = MobileSidebarChoice.automatic
    @State private var selection: MobileSection = .compose
    @State private var requestedTake: UUID?
    /// Record's "All recordings" opens Library's recordings.
    @State private var requestedRecordings = false
    @State private var sleeveSession = MobileSleeveSession()
    @State private var composeWaveforms = MobileComposeWaveforms()
    @State private var notice: String?
    @State private var isWide = false
    @State private var showingModels = false
    @State private var composePresenting = false
    @State private var mixPresenting = false
    @State private var libraryPresenting = false
    @State private var soundsPresenting = false
    /// A sound another page asked Sounds to open.
    @State private var requestedSound: UUID?
    @State private var textEntry = MobileTextEntry()
    @State private var width: CGFloat = 0
    /// The whole window, safe areas included, so the hinge's crease can be placed in it.
    @State private var windowSize = CGSize.zero
    @State private var halfOpen = false
    @State private var unfolded = false
    /// Whether the sidebar is laid out. It follows `isWide` a beat behind, so the sidebar can arrive as a
    /// designed move once the window has its new size, rather than appear with the resize.
    @State private var sidebarPresented = false
    @State private var printedResult: UUID?
    /// A take-ready pill opened while its sleeve was still arriving from Compose. It opens as the sleeve lands.
    @State private var pendingOpen: UUID?
    /// The bottom tab bar's width on a phone, which the status pills match.
    @State private var tabBarWidth: CGFloat?
    @State private var hostWindow = MobileHostWindow.Reference()
    /// The destination a drag of audio is resting on. Held there for the dwell, it opens.
    @State private var springTarget: MobileSection?
    /// The phone tab a drag of audio is resting on, in global coordinates, for its mark over the system bar.
    @State private var springTabFrame: CGRect?
    /// Counts destinations opened by a resting drag, for the mark's pulse and the haptic.
    @State private var springOpened = 0
    /// The destination whose dwell is running, or has just opened it, while the drag stays on it.
    @State private var springDwelling: MobileSection?
    /// The icon rail's destinations in global coordinates, for the dwell ring drawn around them.
    @State private var springRailFrames: [MobileSection: CGRect] = [:]
    @State private var tabBarDrop = MobileTabBarDropTarget()
    /// The sidebar's selection mark, which moves from one destination to the next.
    @Namespace private var navigationMark

    private static let collapsedRailWidth: CGFloat = 72
    /// The workspace's one spring: the sidebar arriving, leaving and folding to icons.
    private static let sidebarSpring = MobileStudioMotion.panel
    /// A pressed sleeve settling into the take-ready pill, and travelling on from it into the take's page.
    static let handoffSpring = StudioMotion.travel

    private var activity: MobileRenderActivity? {
        studio.active == nil ? nil : studio.renderActivity
    }

    /// The page that shows the render in progress; the others show the render strip back to it.
    private var renderPage: MobileSection { MobileSection(origin: studio.activeOrigin) }

    /// Where an unfolded hinge creases the window, in global coordinates, half open or held flat. Only the sidebar
    /// layout follows it; a phone layout is already one column. Held flat the crease is faint, but a control or a
    /// jacket lying across it still reads as broken, so the open screen keeps the same two halves as the half-open one.
    private var foldLine: CGFloat? {
        isWide ? MobileFold.foldLine(creased: halfOpen || unfolded, windowSize: windowSize) : nil
    }

    private var sidebarCollapsed: Bool {
        sidebarChoice.isCollapsed(in: selection, width: width, folded: foldLine != nil)
    }

    /// The sidebar pushes in from the leading edge as the pages narrow to make room for it. Reduce Motion fades
    /// it in place instead.
    private var sidebarTransition: AnyTransition { reduceMotion ? .opacity : .move(edge: .leading) }

    var body: some View {
        VStack(spacing: 0) {
            workspaceContent
            if MobileRenderProfile.supportsFlash {
                HStack(spacing: 4) {
                    Text("Flash by")
                    Link("ACE Music", destination: FlashCheckpoint.website).underline()
                }
                .font(.subheadline)
                .foregroundStyle(.secondary)
                .padding(.vertical, 5)
                .frame(maxWidth: .infinity)
                .background(StudioPalette.backdrop)
            }
        }
        .background(StudioPalette.backdrop.ignoresSafeArea())
    }

    private var workspaceContent: some View {
        GeometryReader { geometry in
            let wide = sizeClass == .regular && geometry.size.width >= (type.isAccessibilitySize ? 950 : 760)
            let showsSidebar = sidebarPresented
            HStack(spacing: 0) {
                if showsSidebar {
                    sidebar(collapsed: sidebarCollapsed)
                        .transition(sidebarTransition)
                }
                TabView(selection: $selection) {
                    ForEach(MobileSection.tabs(wide: wide)) { section in
                        Tab(section.rawValue, systemImage: section.symbol, value: section) {
                            Group {
                                if section == .library {
                                    pane(section, wide: wide, tabBarHidden: showsSidebar)
                                } else {
                                    NavigationStack { pane(section, wide: wide, tabBarHidden: showsSidebar) }
                                }
                            }
                            .environment(\.horizontalSizeClass, wide ? .regular : .compact)
                        }
                    }
                }
                .tabViewStyle(.tabBarOnly)
                // With Reduce Motion the pages take their new width at once while the sidebar fades.
                .transaction(value: showsSidebar) { if reduceMotion { $0.animation = nil } }
            }
            .environment(\.mobileFoldLine, foldLine)
            .environment(\.mobileHingeLine, MobileFold.hingeLine(unfolded: unfolded, windowSize: windowSize))
            // Reduce Motion swaps the rail's width at once and only cross-fades its contents.
            .animation(reduceMotion ? nil : Self.sidebarSpring, value: sidebarCollapsed)
            .overlay(alignment: .topLeading) { flightLayer(in: geometry.frame(in: .global)) }
            .overlay(alignment: .topLeading) { springTabMark(in: geometry.frame(in: .global)) }
            .onChange(of: geometry.size.width, initial: true) { _, next in width = next }
            .onChange(of: MobileWindowSize(geometry), initial: true) { _, next in windowSize = next.size }
            .onChange(of: wide, initial: true) { was, wide in
                isWide = wide
                guard was != wide else {
                    sidebarPresented = wide
                    return
                }
                handOffModels(wide: wide)
                hostWindow.afterResize { settleSidebar() }
            }
        }
        .onHalfOpenChange(animation: reduceMotion ? nil : Self.sidebarSpring) { halfOpen = $0 }
        .onUnfoldChange { unfolded = $0 }
        .background { MobileHostWindow(reference: hostWindow) }
        .focusedSceneValue(\.mobileWorkspace, keyboardActions)
        .sheet(isPresented: $showingModels) { modelsSheet }
        .task(id: sleeveSession.handoff?.id) {
            // A sleeve whose pill never laid out, as when the window changes under it, is put down where it is.
            guard let id = sleeveSession.handoff?.id else { return }
            try? await Task.sleep(for: .seconds(2))
            guard !Task.isCancelled, sleeveSession.handoff?.id == id else { return }
            finishHandoff(id)
        }
        .task(id: MobileTabBarKey(size: windowSize, sidebar: sidebarPresented)) {
            // Measured once the bar has settled into the new window size.
            try? await Task.sleep(for: .milliseconds(350))
            guard !Task.isCancelled else { return }
            tabBarWidth = sidebarPresented ? nil : hostWindow.bottomTabBarWidth()
            if !sidebarPresented, let bar = hostWindow.bottomTabBar() { listenForDrags(on: bar) }
        }
        .task(id: springTarget) {
            // Spring-loading: a drag of audio that rests on a destination opens it, so it can travel on to a target.
            guard let target = springTarget, selection != target else {
                springDwelling = nil
                return
            }
            springDwelling = target
            try? await Task.sleep(for: MobileSpringLoading.dwell)
            guard !Task.isCancelled, springTarget == target else { return }
            springOpened += 1
            selection = target
        }
        .sensoryFeedback(.impact(weight: .light), trigger: springOpened)
        .environment(\.mobileTabBarWidth, tabBarWidth)
        .task(id: sleeveSession.opening?.id) {
            // Library flies an opened take's sleeve within a moment. Until then the pill keeps its sleeve hidden.
            guard sleeveSession.opening != nil else { return }
            try? await Task.sleep(for: .seconds(1.2))
            if !Task.isCancelled { sleeveSession.opening = nil }
        }
        .sensoryFeedback(.start, trigger: studio.active?.id) { _, id in id != nil }
        // A take Compose is pressing on screen lands with its own success, when its record goes home.
        .sensoryFeedback(.success, trigger: studio.latestResultID) { _, id in
            id != nil && id != sleeveSession.pressing && studio.history.first { $0.id == id }?.status == .complete
        }
        .environment(sleeveSession)
        .modifier(MobileSoundsFollow(shelf: shelf, studio: studio, record: record))
        // A model download from an earlier launch picks up where it is; a finished one makes the model ready.
        .task { await MobileModelDownloads.shared.reconnect() }
        .onChange(of: MobileModelDownloads.shared.installs) { studio.refreshModel() }
        // A new take's cover waits for Compose's pressing to come to rest, so it develops there first.
        .onChange(of: sleeveSession.pressing, initial: true) { _, id in intelligence?.pressingOnScreen = id }
        #if DEBUG
        .task {
            async let intelligence: Void = automateIntelligence()
            async let sounds: Void = stageSoundsDemo()
            _ = await (intelligence, sounds)
        }
        #endif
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
            // A model shared from a Mac is the app's to import (`MobileModelHandoffReceiver`), not audio for Mix.
            if url.isFileURL && !MobileModelHandoff.accepts(url) { openInMix(url) }
        }
        .alert("Cantis", isPresented: Binding(get: { notice != nil }, set: { if !$0 { notice = nil } })) {
            Button("OK", role: .cancel) { notice = nil }
        } message: { Text(notice ?? "") }
    }

    /// The rail folds to a 72 pt column of icons, without the app's name.
    private func sidebar(collapsed: Bool) -> some View {
        GeometryReader { bounds in
            ScrollView {
                VStack(alignment: collapsed ? .center : .leading, spacing: 4) {
                    sidebarToggle(collapsed: collapsed)
                        .padding(.leading, collapsed ? 0 : 2)
                    // The folded rail is icons only; the app's name would read as one more destination.
                    if !collapsed {
                        Text("Cantis")
                            .font(.system(.largeTitle, design: .serif, weight: .medium).italic())
                            .tracking(-1.6)
                            .fixedSize()
                            .padding(.leading, 12)
                            .padding(.bottom, 28)
                            .transition(.opacity)
                    } else {
                        Color.clear.frame(height: 12)
                    }
                    ForEach(MobileSection.pages) { section in
                        navigationButton(section, collapsed: collapsed)
                    }
                    Spacer(minLength: 28)
                    Divider().padding(.horizontal, collapsed ? 4 : 10).padding(.bottom, 6)
                    navigationButton(.models, collapsed: collapsed)
                }
                .padding(.horizontal, 12)
                .padding(.top, 10)
                .padding(.bottom, 22)
                .frame(minHeight: bounds.size.height, alignment: .top)
                .animation(MobileStudioMotion.fade, value: collapsed)
                .animation(reduceMotion ? nil : MobileStudioMotion.panel, value: selection)
            }
        }
        .frame(width: collapsed ? Self.collapsedRailWidth
               : type.isAccessibilitySize ? max(218, navigationLabelWidth + 48) : max(168, navigationLabelWidth + 92))
        .background(StudioPalette.panel.ignoresSafeArea())
        .overlay(alignment: .trailing) { Rectangle().fill(StudioPalette.rule).frame(width: 1).ignoresSafeArea() }
    }

    private func sidebarToggle(collapsed: Bool) -> some View {
        Button(action: toggleSidebar) {
            Image(systemName: "sidebar.leading")
                .font(.body)
                .foregroundStyle(.secondary)
                .frame(width: 44, height: 44)
                .contentShape(Circle())
        }
        .buttonStyle(.plain)
        .contentShape(.hoverEffect, Circle())
        .hoverEffect(.highlight)
        .help(collapsed ? "Expand sidebar (⌘\\)" : "Collapse sidebar (⌘\\)")
        .accessibilityLabel(collapsed ? "Expand sidebar" : "Collapse sidebar")
        .accessibilityIdentifier("workspace-sidebar-toggle")
    }

    private func toggleSidebar() {
        sidebarChoice = sidebarChoice.toggled(in: selection, width: width, folded: foldLine != nil)
    }

    /// Brings the sidebar in or out to match the window. Called once the system has finished resizing the
    /// window, so on iPhone Duo the move plays on the unfolded screen rather than under the system's own
    /// transition, and on iPad it follows a resize across the threshold.
    private func settleSidebar() {
        guard sidebarPresented != isWide else { return }
        withAnimation(reduceMotion ? MobileStudioMotion.fade : Self.sidebarSpring) { sidebarPresented = isWide }
    }

    /// Models is a sidebar destination but a sheet on a phone. Unfolding drops the sheet without its slide, so
    /// the page underneath simply is Models; folding lifts Models into its sheet over Compose once the outer
    /// screen shows, so its slide reads as the page moving aside rather than a new screen.
    private func handOffModels(wide: Bool) {
        if wide, showingModels {
            var quiet = Transaction()
            quiet.disablesAnimations = true
            withTransaction(quiet) { showingModels = false }
            selection = .models
        } else if !wide, selection == .models {
            selection = .compose
            hostWindow.afterResize {
                if !isWide, selection == .compose { showingModels = true }
            }
        }
    }

    private func navigationButton(_ section: MobileSection, collapsed: Bool) -> some View {
        let selected = selection == section
        return Button { selection = section } label: {
            Group {
                if collapsed {
                    Image(systemName: section.symbol)
                        .font(.body.weight(selected ? .semibold : .regular))
                        .foregroundStyle(selected ? StudioPalette.ink : .secondary)
                        .frame(width: 48, height: 48)
                        .background { selectionMark(selected, shape: Circle()) }
                        .background { springMark(section, shape: Circle()) }
                        // Where the dwell ring goes: the rail is narrower than a lifted sleeve, which hides the mark.
                        .onGeometryChange(for: CGRect.self) { $0.frame(in: .global) } action: { springRailFrames[section] = $0 }
                        .onDisappear { springRailFrames[section] = nil }
                        .help(section.rawValue)
                        .transition(.opacity)
                } else {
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
                    .background { selectionMark(selected, shape: Capsule()) }
                    .background { springMark(section, shape: Capsule()) }
                    .transition(.opacity)
                }
            }
            .contentShape(.rect)
        }
        .buttonStyle(.plain)
        .contentShape(.hoverEffect, collapsed ? AnyShape(Circle()) : AnyShape(Capsule()))
        .hoverEffect(.highlight)
        .accessibilityLabel(section.rawValue)
        .accessibilityShowsLargeContentViewer()
        .accessibilityAddTraits(selected ? .isSelected : [])
        .accessibilityIdentifier("workspace-nav-\(section.rawValue)")
        .modifier(MobileSpringDestination(section: section, target: $springTarget, reduceMotion: reduceMotion,
                                          drop: { section, urls in dropOnDestination(section, urls) }))
    }

    /// A drag of audio resting on `section`, marked under the destination.
    @ViewBuilder private func springMark(_ section: MobileSection, shape: some InsettableShape) -> some View {
        if springTarget == section {
            MobileSpringMark(shape: shape, opened: springOpened)
                .transition(.opacity)
        }
    }

    /// The phone tab bar is the system's, so a drag resting on one of its tabs is marked over it, in the tab's frame.
    @ViewBuilder private func springTabMark(in frame: CGRect) -> some View {
        if let tab = springTabFrame {
            MobileSpringMark(shape: Capsule(), opened: springOpened)
                .frame(width: tab.width - 4, height: tab.height - 4)
                .position(x: tab.midX - frame.minX, y: tab.midY - frame.minY)
                .transition(.opacity)
        }
        // A tab and a rail icon are smaller than the sleeve resting on them, so the dwell also draws a ring that
        // reaches past the sleeve and fills as the page gets ready to open.
        if let dwelling = springDwelling, springTarget == dwelling,
           let item = springTabFrame ?? springRailFrames[dwelling] {
            MobileSpringRing(opened: springOpened)
                .id(dwelling)
                .position(x: item.midX - frame.minX, y: item.midY - frame.minY)
                .transition(.opacity)
        }
    }

    private func listenForDrags(on bar: UITabBar) {
        tabBarDrop.sections = MobileSection.tabs(wide: false)
        tabBarDrop.hovered = { section, frame in
            withAnimation(reduceMotion ? nil : MobileStudioMotion.quick) {
                springTarget = section
                springTabFrame = frame
            }
        }
        tabBarDrop.dropped = { section, urls in dropOnDestination(section, urls) }
        tabBarDrop.attach(to: bar)
    }

    /// Audio let go on a destination itself. On Mix it joins the mix after the last lane and Mix opens, as on the
    /// Mac; other destinations only open, so the drag can travel on to the slot it is meant for.
    private func dropOnDestination(_ section: MobileSection, _ urls: [URL]) -> Bool {
        let audio = urls.filter { $0.isFileURL && UTType(filenameExtension: $0.pathExtension)?.conforms(to: .audio) == true }
        guard section == .mix, !audio.isEmpty, studio.active == nil else { return false }
        player.stop()
        selection = .mix
        mix.importFiles(audio)
        return true
    }

    /// The selected destination's mark. It slides from one destination to the next on the panel spring;
    /// Reduce Motion moves it at once.
    @ViewBuilder private func selectionMark(_ selected: Bool, shape: some Shape) -> some View {
        if selected {
            shape.fill(StudioPalette.ink.opacity(0.14))
                .matchedGeometryEffect(id: "selection", in: navigationMark)
        }
    }

    /// On a phone Models opens over the current page. With a sidebar it is a destination of its own.
    private func openModels() {
        if isWide { selection = .models } else { showingModels = true }
    }

    private var modelsSheet: some View {
        MobileModelsView(studio: studio, installer: installer)
            // A bar, not an inset: once the page scrolls under it, Done must still receive the tap.
            .safeAreaBar(edge: .top, spacing: 0) {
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

    /// Hardware keyboard and menu bar actions; `MobileWorkspaceCommands` turns them into shortcuts. Destinations
    /// stand aside while any page or the workspace is presenting, so a sheet cannot be stranded; the Models sheet
    /// alone closes when another destination is chosen. Space and Mix's commands also wait for text entry.
    private var keyboardActions: MobileWorkspaceActions {
        let pagePresenting = composePresenting || mixPresenting || libraryPresenting || soundsPresenting
        let covered = pagePresenting || notice != nil || showingModels
        let show: @MainActor (MobileSection) -> Void = { section in
            if section == .models {
                openModels()
            } else {
                showingModels = false
                selection = section
            }
        }
        let toggle: @MainActor () -> Void = { toggleSidebar() }
        let playPause: @MainActor () -> Void = { togglePlayback() }
        return MobileWorkspaceActions(section: selection,
                                      show: pagePresenting || notice != nil ? nil : show,
                                      toggleSidebar: isWide ? toggle : nil,
                                      sidebarCollapsed: sidebarCollapsed,
                                      playPause: covered || textEntry.isEditing || spaceTarget == nil ? nil : playPause,
                                      mixCommandsApply: selection == .mix && !covered && !textEntry.isEditing
                                          && studio.active == nil)
    }

    private var spaceTarget: MobileSpaceTarget? {
        MobileSpaceTarget.resolve(inMix: selection == .mix,
                                  mixAvailable: !mix.session.tracks.isEmpty && !mix.busy && studio.active == nil,
                                  mixPlaying: mix.isPlaying, takeLoaded: player.url != nil, takePlaying: player.isPlaying,
                                  recordCapture: selection == .record && record.stage == .capture && record.canRecord
                                      && !record.microphoneDenied,
                                  recording: record.recorder.isRecording)
    }

    private func togglePlayback() {
        // Sheets opened deeper in a page, such as take details, are not tracked here, but this scene's window knows.
        guard hostWindow.window?.rootViewController?.presentedViewController == nil, let target = spaceTarget else { return }
        switch target {
        case .record:
            if record.recorder.isRecording { record.stopRecording() } else { Task { await record.startRecording() } }
        case .mix:
            mix.togglePlayback()
        case .take:
            guard let url = player.url else { return }
            record.yieldMicrophone()
            do { try player.toggle(url) } catch { notice = error.localizedDescription }
        }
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

    /// `tabBarHidden` follows the sidebar rather than the width, so the tab bar and the sidebar trade places
    /// in one move: one fades as the other slides in.
    private func pane(_ section: MobileSection, wide: Bool, tabBarHidden: Bool) -> some View {
        workspace(section)
            .background(StudioPalette.backdrop.ignoresSafeArea())
            .modifier(MobileStatusPlacement(barred: section == .compose, kind: statusKind(for: section)) {
                status(for: section)
            })
            // Apply this inside the destination so a dismissed keyboard cannot shorten the iPad editor after rotation.
            .ignoresSafeArea(.keyboard, edges: section == .mix || section == .models || section == .sounds ? .bottom : [])
            // While Record records, only Stop and Discard are in reach.
            .toolbarVisibility(tabBarHidden || (section == .record && record.hidesTabBar) ? .hidden : .visible, for: .tabBar)
    }

    @ViewBuilder private func workspace(_ section: MobileSection) -> some View {
        switch section {
        case .compose:
            MobileComposeView(studio: studio, waveforms: composeWaveforms, presenting: $composePresenting,
                              openModels: openModels)
                .disabled(mix.busy || installer.isInstalling)
                .environment(player)
        case .record:
            MobileRecordView(room: record, openModels: openModels, showRecordings: {
                requestedRecordings = true
                selection = .library
            }, addToMix: openInMix)
        case .sounds:
            if let shelf {
                MobileSoundsView(shelf: shelf, player: player, actions: soundActions, presenting: $soundsPresenting,
                                 requested: $requestedSound)
            }
        case .library:
            MobileLibraryView(studio: studio, player: player, requestedTake: $requestedTake,
                              requestedRecordings: $requestedRecordings,
                              presenting: $libraryPresenting, compose: { selection = .compose }, reuse: { run in
                studio.reuse(run)
                selection = .compose
            }, useReference: { recording in
                do {
                    try studio.useReference(recording)
                    selection = .compose
                } catch { notice = error.localizedDescription }
            }, addToMix: openInMix)
        case .mix:
            MobileMixView(mix: mix, presenting: $mixPresenting) { url in
                try await studio.useSource(url)
                selection = .compose
            }
            .disabled(studio.active != nil)
        case .models:
            MobileModelsView(studio: studio, installer: installer)
        }
    }

    /// Sounds' ways out: render in a sound from Compose or Record, or take one of its recordings into Compose or Mix.
    private var soundActions: MobileSoundActions {
        MobileSoundActions(useInCompose: { project in
            guard let shelf else { return }
            guard studio.active == nil else {
                notice = "Finish or cancel the render before choosing a sound."
                return
            }
            studio.useSound(shelf.selection(project))
            selection = .compose
        }, useInRecord: { project in
            guard let shelf else { return }
            record.sound = shelf.selection(project)
            selection = .record
        }, useAsReference: { url in
            Task {
                do {
                    try await studio.useReference(fileAt: url, named: shelf?.recordingTitle(at: url))
                    selection = .compose
                } catch { notice = error.localizedDescription }
            }
        }, addToMix: openInMix)
    }

    @ViewBuilder private func status(for section: MobileSection) -> some View {
        if let handoff, handoff.stage != nil {
            MobileModelHandoffBanner(handoff: handoff, installer: installer)
        } else if showsRenderStrip(on: section), let activity {
            let page = renderPage
            MobileRenderStrip(activity: activity, page: page.rawValue) { selection = page }
        } else if section == .compose && (mix.busy || installer.isInstalling) {
            // Compose is disabled while either runs, so this is its only way back to the work in progress.
            Button(mix.busy ? "View mix operation" : "View model installation") {
                if mix.busy { selection = .mix } else { openModels() }
            }
            .buttonStyle(MobileStudioButtonStyle(.secondary))
            .padding(.vertical, 4)
        } else if let id = studio.latestResultID, !(section == .compose && sleeveSession.pressing == id),
                  !(section == .record && record.takeID == id),
                  let result = studio.history.first(where: { $0.id == id }) {
            // A sleeve handed over from Compose's pressing was printed there, and is drawn in flight until it lands.
            let arriving = sleeveSession.handoff?.id == id
            MobileTakeReadyPill(result: result, printed: printedResult == id || arriving,
                                sleeveHidden: sleeveSession.opening?.id == id || arriving,
                                didPrint: { printedResult = id },
                                located: { if arriving { land(id, at: $0) } },
                                open: { openResult(result, sleeve: $0) },
                                dismiss: {
                                    if pendingOpen == id { pendingOpen = nil }
                                    studio.acknowledgeResult(id)
                                })
        } else if section != .mix && mix.isPlaying {
            MobileStatusPill {
                HStack {
                    Button("Pause mix", systemImage: "pause.fill") { mix.stop() }
                        .labelStyle(.iconOnly).frame(minWidth: 44, minHeight: 44)
                    Button(mix.session.title) { selection = .mix }.lineLimit(1)
                    Spacer(minLength: 0)
                }
            }
        } else if section != .library, let url = player.url, section != .mix || player.isPlaying,
                  !(section == .record && record.shows(url)) {
            let title = studio.history.first { $0.audio == url }?.libraryTitle ?? shelf?.recordingTitle(at: url)
                ?? url.deletingPathExtension().lastPathComponent
            MobilePlaybackStrip(title: title, elapsed: player.currentTime, playing: player.isPlaying) {
                record.yieldMicrophone()
                do { try player.toggle(url) } catch { notice = error.localizedDescription }
            }
        }
    }

    /// Every page but the one showing the render offers the strip back to it. Record shows only its own take, so a
    /// render it isn't showing, from Compose or one it has let go of, keeps the strip there too.
    private func showsRenderStrip(on section: MobileSection) -> Bool {
        guard studio.active != nil else { return false }
        if section == .record { return record.takeID != studio.active?.id }
        return section != renderPage
    }

    /// Which status a page shows, so a pill arriving or changing kind can rise into place.
    private func statusKind(for section: MobileSection) -> String {
        if handoff?.stage != nil { return "handoff" }
        if showsRenderStrip(on: section), activity != nil { return "render" }
        if section == .compose && (mix.busy || installer.isInstalling) { return "busy" }
        if let id = studio.latestResultID, !(section == .compose && sleeveSession.pressing == id),
           !(section == .record && record.takeID == id),
           studio.history.contains(where: { $0.id == id }) { return "result-\(id)" }
        if section != .mix && mix.isPlaying { return "mix" }
        if section != .library, player.url != nil, section != .mix || player.isPlaying,
           !(section == .record && record.shows(player.url)) { return "playback" }
        return ""
    }

    // MARK: Finished take

    /// Flies the sleeve Compose handed over into the pill's thumbnail, now that the pill has been laid out.
    /// The pill rises into place as it arrives, so the sleeve turns towards wherever its thumbnail has got to.
    private func land(_ id: UUID, at frame: CGRect) {
        guard let handoff = sleeveSession.handoff, handoff.id == id,
              !frame.isEmpty, !frame.isInfinite, !frame.isNull else { return }
        if handoff.destination != nil {
            if handoff.destination != frame {
                withAnimation(handoff.landed ? Self.handoffSpring : nil) { sleeveSession.handoff?.destination = frame }
            }
            return
        }
        sleeveSession.handoff?.destination = frame
        Task { @MainActor in
            // Let the sleeve show at its origin for a frame before it moves.
            await Task.yield()
            guard sleeveSession.handoff?.id == id else { return }
            withAnimation(Self.handoffSpring, completionCriteria: .logicallyComplete) {
                sleeveSession.handoff?.landed = true
            } completion: {
                guard sleeveSession.handoff?.id == id else { return }
                finishHandoff(id)
            }
        }
    }

    /// Puts the arriving sleeve down in the pill. A pill opened while its sleeve was on the way opens now, and the
    /// sleeve travels on from the pill to the take's page.
    private func finishHandoff(_ id: UUID) {
        let landing = sleeveSession.handoff?.destination
        printedResult = id
        sleeveSession.handoff = nil
        guard pendingOpen == id else { return }
        pendingOpen = nil
        guard studio.latestResultID == id, let result = studio.history.first(where: { $0.id == id }) else { return }
        openResult(result, sleeve: landing ?? .null)
    }

    /// Opens a finished take's page in Library. Its sleeve leaves the pill for the page's jacket, where Library
    /// flies it as the page appears, so the pressing, the pill and the page hold one sleeve. Reduce Motion, other
    /// results and an unknown sleeve frame open the page without the flight.
    private func openResult(_ result: RenderMeasurement, sleeve: CGRect) {
        if let handoff = sleeveSession.handoff {
            // The sleeve is still flying in from Compose. The tap is kept rather than lost: the sleeve finishes its
            // arc into the pill and goes straight on to the page from there.
            if handoff.id == result.id { pendingOpen = result.id } else { openTake(result.id) }
            return
        }
        if result.status == .complete, !reduceMotion, !sleeve.isEmpty, !sleeve.isInfinite, !sleeve.isNull {
            sleeveSession.opening = MobileSleeveOpening(id: result.id, origin: sleeve)
        }
        openTake(result.id)
    }

    private func openTake(_ id: UUID) {
        requestedTake = id
        selection = .library
    }

    #if DEBUG
    /// `--ui-open-models` and `--ui-auto-cover` (see `MobileIntelligence.Debug`),
    /// `--ui-open-section <Compose|Record|Library|Mix>`, which opens that page, for captures, and the Record room's
    /// `--ui-demo-record` flags. It only works in the
    /// simulator, which never holds a musician's own library.
    private func automateIntelligence() async {
        typealias Debug = MobileIntelligence.Debug
        #if targetEnvironment(simulator)
        let requestedSection = Debug.option("--ui-open-section").flatMap(MobileSection.init(rawValue:))
        #else
        let requestedSection: MobileSection? = nil
        #endif
        if MobileRecordRoom.demoRequested, Debug.once("record") {
            // `--ui-demo-record…` (see `MobileRecordRoom`) opens Record and runs there; `--ui-open-section` can then
            // move on, as to Compose to see the render strip lead back.
            try? await Task.sleep(for: .seconds(0.6))
            selection = .record
            Task { await record.runDemo(openModels: openModels) }
        }
        if let section = requestedSection, Debug.once("section") {
            try? await Task.sleep(for: .seconds(MobileRecordRoom.demoRequested ? 10 : 1))
            selection = section
        }
        if Debug.openModels, Debug.once("models") {
            try? await Task.sleep(for: .seconds(1))
            openModels()
        }
        guard Debug.autoCover, let intelligence, Debug.once("cover") else { return }
        // Waits for a finished take, so it can follow `--ui-auto-generate` (then only a take made by this launch
        // counts), and for its pill to settle.
        let launched = Date()
        let generating = Debug.option(MobileStudio.autoGenerateFlag) != nil
        var take: RenderMeasurement?
        for _ in 0..<600 {
            if studio.active == nil, sleeveSession.handoff == nil,
               let newest = studio.history.first(where: { $0.status == .complete && (!generating || $0.started > launched) }) {
                take = newest
                break
            }
            try? await Task.sleep(for: .milliseconds(150))
        }
        guard let take else {
            Debug.report("cover", "no finished take to open")
            return
        }
        try? await Task.sleep(for: .seconds(studio.latestResultID == take.id ? 1.6 : 0.8))
        while intelligence.artist.capability == .unknown { try? await Task.sleep(for: .milliseconds(100)) }
        Debug.report("cover", "opening \(take.libraryTitle) capability=\(MobileIntelligence.describe(intelligence.artist.capability))")
        intelligence.requestDesk(for: take.id)
        openTake(take.id)
    }
    #endif

    #if DEBUG
    /// `--ui-demo-sounds <scene>` (see `MobileSoundsDemo`): seeds the demo iCloud, lets sync bring the sounds here,
    /// and opens the scene's page.
    private func stageSoundsDemo() async {
        typealias Demo = MobileSoundsDemo
        guard let scene = Demo.scene, let shelf, MobileIntelligence.Debug.once("sounds") else { return }
        let sync = shelf.sync
        let ids = Demo.seeded
        do { try await Demo.seed() } catch { NSLog("Cantis sounds demo: seeding failed: %@", error.localizedDescription) }
        guard scene != .off, scene != .notInBuild else {
            selection = .sounds
            return
        }
        sync.refresh()
        let quick = [ids.midnightDetailed, ids.midnightFast, ids.feltDetailed, ids.choirFast]
        for _ in 0..<300 where !quick.allSatisfy({ sync.items[$0] == .inCloudAndHere }) {
            try? await Task.sleep(for: .milliseconds(100))
        }
        // The choir's version goes back to iCloud, as the musician's Remove from this iPhone does.
        try? await sync.evict(ids.choirFast, in: ids.choir)
        for arrival in sync.arrivals { sync.consumeArrival(arrival.id) }
        await shelf.reload()
        switch scene {
        case .off, .notInBuild, .shelf:
            selection = .sounds
        case .arrival:
            selection = .sounds
            try? await Task.sleep(for: .seconds(1.5))
            try? await Demo.pressArrival()
            sync.refresh()
        case .sound:
            selection = .sounds
            requestedSound = ids.midnight
        case .compose, .untuned, .notHere:
            let sound = scene == .compose ? ids.midnight : scene == .untuned ? ids.felt : ids.choir
            studio.profile = scene != .compose && studio.turboInstalled ? .turbo : .sft
            if let project = shelf.sound(sound) { studio.useSound(shelf.selection(project)) }
            selection = .compose
        case .record:
            if let project = shelf.sound(ids.midnight) { record.sound = shelf.selection(project) }
            selection = .record
        case .storageFull:
            await Demo.cloud.fillStorage()
            await shelf.rename(ids.felt, to: "Felt piano, far mic")
            sync.refresh()
            selection = .sounds
        case .accountChanged, .notSignedIn:
            await Demo.cloud.signIn(scene == .accountChanged ? "another-account" : nil)
            sync.refresh()
            selection = .sounds
        case .storage:
            openModels()
        case .held:
            await Demo.cloud.signIn("another-account")
            sync.refresh()
            for _ in 0..<100 where sync.status != .unavailable(.accountChanged) {
                try? await Task.sleep(for: .milliseconds(100))
            }
            await sync.useCurrentAccount()
            await shelf.reload()
            selection = .sounds
            requestedSound = ids.felt
        }
    }
    #endif

    @ViewBuilder private func flightLayer(in frame: CGRect) -> some View {
        if let handoff = sleeveSession.handoff {
            let rect = handoff.landed ? handoff.destination ?? handoff.origin : handoff.origin
            RecordSleeve(name: handoff.title, tags: handoff.tags, cover: handoff.cover)
                .frame(width: rect.width, height: rect.height)
                // The pressing's shadow settles as the sleeve reaches the pill.
                .shadow(color: .black.opacity(handoff.landed ? 0 : 0.48), radius: 2, x: 3, y: 1)
                .position(x: rect.midX - frame.minX, y: rect.midY - frame.minY)
                .allowsHitTesting(false)
                .accessibilityHidden(true)
        }
        if let flight = sleeveSession.flight {
            let rect = flight.destination ?? flight.origin
            RecordSleeve(name: flight.title, tags: flight.tags, lifted: false, cover: flight.cover)
                .frame(width: rect.width, height: rect.height)
                // The jacket's shadow gathers as the sleeve lands.
                .shadow(color: .black.opacity(flight.destination == nil ? 0 : 0.48), radius: 2, x: 3, y: 1)
                .position(x: rect.midX - frame.minX, y: rect.midY - frame.minY)
                .allowsHitTesting(false)
                .accessibilityHidden(true)
        }
    }
}

/// The sound library is listed again whenever iCloud lands a change, and the sounds Compose and Record render in
/// follow it: renamed, with new versions and choices, or gone once deleted.
private struct MobileSoundsFollow: ViewModifier {
    let shelf: MobileSoundShelf?
    let studio: MobileStudio
    let record: MobileRecordRoom

    func body(content: Content) -> some View {
        content
            .task(id: shelf?.listingKey) { await shelf?.reload() }
            .onChange(of: shelf?.revision) { follow() }
            // A render holds Compose's sound as it started; once it ends, catch up with what changed meanwhile, such
            // as the sound being deleted here or on another device.
            .onChange(of: studio.active == nil) { _, idle in if idle { follow() } }
    }

    private func follow() { shelf?.follow(studio: studio, record: record) }
}

/// Holds a page's status pill above the tab bar. On Compose the pill is a bar: the page's scroll edge effect
/// reaches up behind it, so writing that scrolls under the pill softens away instead of being cut by its edge, and
/// the page can scroll its last line clear of it.
///
/// The page's content keeps 12 pt clear of the pill, so it rests above it and scrolls clear of it. A pill arrives by
/// rising 12 pt as it fades in, on the travel spring; Reduce Motion only fades it.
private struct MobileStatusPlacement<Status: View>: ViewModifier {
    let barred: Bool
    /// Which status shows; a change of kind is an arrival.
    let kind: String
    @ViewBuilder let status: Status
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    /// The pane the page's pill belongs to, which the page reports.
    @State private var lane = MobileStatusLane()

    private var arriving: some View {
        status
            .environment(\.mobileStatusLane, lane)
            .transition(MobileStatusPillMotion.transition(reduceMotion: reduceMotion))
            .animation(MobileStatusPillMotion.animation(reduceMotion: reduceMotion), value: kind)
            .onGeometryChange(for: CGRect.self) { $0.frame(in: .global) } action: { frame in
                lane.pill = kind.isEmpty || frame.height < 1 ? nil : frame
            }
    }

    func body(content: Content) -> some View {
        if barred {
            content
                .environment(\.mobileStatusLane, lane)
                .scrollEdgeEffectStyle(.soft, for: .bottom)
                .safeAreaBar(edge: .bottom, spacing: kind.isEmpty ? 0 : 12) { arriving }
        } else {
            content
                .environment(\.mobileStatusLane, lane)
                .safeAreaInset(edge: .bottom, spacing: kind.isEmpty ? 0 : 12) { arriving }
        }
    }
}

/// How a status pill, or Compose's dock, comes and goes.
enum MobileStatusPillMotion {
    static func transition(reduceMotion: Bool) -> AnyTransition {
        reduceMotion ? .opacity : .opacity.combined(with: .offset(y: 12))
    }

    static func animation(reduceMotion: Bool) -> Animation {
        reduceMotion ? MobileStudioMotion.fade : MobileWorkspace.handoffSpring
    }
}

/// Whether a text field or text view is being edited anywhere in the app, so bare-key shortcuts such as
/// Space stand aside. SwiftUI text fields are backed by UIKit, which announces editing for both kinds. Each
/// editor is tracked on its own, so one field starting before another finishes cannot clear the state.
@MainActor @Observable
final class MobileTextEntry {
    private var editors: Set<ObjectIdentifier> = []
    @ObservationIgnored private var observers: [NSObjectProtocol] = []

    var isEditing: Bool { !editors.isEmpty }

    init() {
        let changes: [(Notification.Name, Bool)] = [
            (UITextField.textDidBeginEditingNotification, true), (UITextField.textDidEndEditingNotification, false),
            (UITextView.textDidBeginEditingNotification, true), (UITextView.textDidEndEditingNotification, false)
        ]
        for (name, editing) in changes {
            observers.append(NotificationCenter.default.addObserver(forName: name, object: nil, queue: .main) { [weak self] note in
                guard let editor = note.object.map({ ObjectIdentifier($0 as AnyObject) }) else { return }
                MainActor.assumeIsolated {
                    if editing { self?.editors.insert(editor) } else { self?.editors.remove(editor) }
                }
            })
        }
    }

    isolated deinit {
        for observer in observers { NotificationCenter.default.removeObserver(observer) }
    }
}

private struct MobileTabBarKey: Equatable {
    let size: CGSize
    let sidebar: Bool
}

extension EnvironmentValues {
    /// The width of the tab bar along the bottom of a phone, which status pills above it match, or nil.
    @Entry var mobileTabBarWidth: CGFloat?
}

/// The workspace's whole window, safe areas included, measured from its root geometry.
private struct MobileWindowSize: Equatable {
    let size: CGSize

    init(_ geometry: GeometryProxy) {
        let insets = geometry.safeAreaInsets
        size = CGSize(width: geometry.size.width + insets.leading + insets.trailing,
                      height: geometry.size.height + insets.top + insets.bottom)
    }
}

/// Finds the window that hosts the workspace, so presentation checks use this scene rather than whichever window
/// happens to be key. It also follows UIKit's size transitions, such as folding or
/// unfolding iPhone Duo or resizing an iPad window, so work can wait until the window has its new size on screen.
private struct MobileHostWindow: UIViewControllerRepresentable {
    @MainActor final class Reference {
        weak var window: UIWindow?
        private var transitions = 0
        private var afterTransition: [@MainActor () -> Void] = []

        /// Runs `work` once any size transition in flight has finished, or at once when none is.
        func afterResize(_ work: @escaping @MainActor () -> Void) {
            if transitions > 0 { afterTransition.append(work) } else { work() }
        }

        fileprivate func transitionBegan() { transitions += 1 }

        fileprivate func transitionEnded() {
            transitions = max(0, transitions - 1)
            guard transitions == 0 else { return }
            let work = afterTransition
            afterTransition = []
            work.forEach { $0() }
        }

        /// The tab bar along the bottom of the window, when one shows.
        func bottomTabBar() -> UITabBar? {
            guard let window, let bar = Self.views(in: window).lazy.compactMap({ $0 as? UITabBar }).first,
                  !bar.isHidden, bar.alpha > 0.01, bar.window != nil else { return nil }
            return bar
        }

        /// The width of the tab bar's floating platter when it runs along the bottom of the window, measured from
        /// its buttons, or nil when there is no such bar.
        func bottomTabBarWidth() -> CGFloat? {
            guard let window, let bar = Self.views(in: window).lazy.compactMap({ $0 as? UITabBar }).first,
                  !bar.isHidden, bar.alpha > 0.01, bar.window != nil else { return nil }
            let frame = bar.convert(bar.bounds, to: window)
            guard frame.width > frame.height, frame.midY > window.bounds.midY else { return nil }
            let buttons = Self.views(in: window).compactMap { view -> CGRect? in
                guard view is UIControl, !view.isHidden, view.alpha > 0.01 else { return nil }
                let rect = view.convert(view.bounds, to: window)
                guard rect.width <= 160, rect.height <= 120, frame.contains(CGPoint(x: rect.midX, y: rect.midY)) else { return nil }
                return rect
            }
            guard let first = buttons.first else { return nil }
            // The platter holds its buttons with a few points to spare at either end.
            return buttons.dropFirst().reduce(first) { $0.union($1) }.width + 8
        }

        private static func views(in root: UIView) -> [UIView] {
            root.subviews.flatMap { [$0] + views(in: $0) }
        }
    }

    let reference: Reference

    func makeUIViewController(context: Context) -> Observer {
        Observer(reference: reference)
    }

    func updateUIViewController(_ controller: Observer, context: Context) {}

    final class Observer: UIViewController {
        private let reference: Reference

        init(reference: Reference) {
            self.reference = reference
            super.init(nibName: nil, bundle: nil)
        }

        @available(*, unavailable)
        required init?(coder: NSCoder) { fatalError("init(coder:) is not supported") }

        override func loadView() {
            view = HostView(reference: reference)
        }

        override func viewWillTransition(to size: CGSize, with coordinator: any UIViewControllerTransitionCoordinator) {
            super.viewWillTransition(to: size, with: coordinator)
            reference.transitionBegan()
            coordinator.animate(alongsideTransition: nil) { [reference] _ in reference.transitionEnded() }
        }
    }

    final class HostView: UIView {
        private let reference: Reference

        init(reference: Reference) {
            self.reference = reference
            super.init(frame: .zero)
            isUserInteractionEnabled = false
            isAccessibilityElement = false
        }

        @available(*, unavailable)
        required init?(coder: NSCoder) { fatalError("init(coder:) is not supported") }

        override func didMoveToWindow() {
            super.didMoveToWindow()
            reference.window = window
        }
    }
}

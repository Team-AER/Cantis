import SwiftUI

struct MobileTakeDetail: View {
    let run: RenderMeasurement
    let studio: MobileStudio
    let player: MobilePlayer
    let store: MobileLibraryStore
    @Binding var favorites: Set<UUID>
    let wide: Bool
    let focusTitle: Bool
    let sleeveInFlight: Bool
    /// The page arrives by fading in, while a sleeve flies into its jacket or under Reduce Motion.
    var fadesIn = false
    var appeared: () -> Void = {}
    let onSleeveFrame: (CGRect) -> Void
    let reuse: () -> Void
    let addToMix: () -> Void

    @Environment(\.dynamicTypeSize) private var typeSize
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.mobileHingeLine) private var hingeLine
    @AccessibilityFocusState private var titleFocused: Bool
    @ScaledMetric(relativeTo: .title) private var compactTitle = 34.0
    @ScaledMetric(relativeTo: .largeTitle) private var regularTitle = 46.0
    @ScaledMetric(relativeTo: .title2) private var longTitle = 28.0
    @State private var savingFavorite = false
    @State private var favoriteError: String?
    @State private var showingDetails = false
    @State private var showingExport = false
    @State private var favoriteSaves = 0
    @State private var arrived = false
    /// Whether the page faded in when it first appeared. A page already on screen when asked to fade stays put.
    @State private var enteredFading: Bool?
    /// The page's frame in global coordinates, to find where an unfolded hinge crosses it.
    @State private var pageFrame = CGRect.zero

    /// Where an unfolded iPhone Duo's hinge splits the page, as the leading half's width, or nil when no hinge
    /// crosses it with room for a half on either side. Split, the page reads as a spread: the jacket and its
    /// record on one side, the take's words, player and actions on the other, so the crease runs between them.
    private var hingeSplit: CGFloat? {
        guard !typeSize.isAccessibilitySize, let hingeLine, pageFrame.width > 0 else { return nil }
        let leading = hingeLine - pageFrame.minX
        guard leading >= 240, pageFrame.maxX - hingeLine >= 300 else { return nil }
        return leading
    }

    private var isFavorite: Bool { favorites.contains(run.id) }
    private var playbackEnabled: Bool { studio.active == nil }

    private var hasPlayableAudio: Bool {
        MobileLibraryStore.hasFile(at: run.audio)
    }

    var body: some View {
        Group {
            if let split = hingeSplit {
                HStack(spacing: 0) {
                    jacket(wide: false)
                        .padding(.horizontal, 24)
                        .frame(width: split)
                        .frame(maxHeight: .infinity)
                    details(jacket: false, wide: false)
                }
            } else {
                details(jacket: true, wide: wide)
            }
        }
        .onGeometryChange(for: CGRect.self) { $0.frame(in: .global) } action: { pageFrame = $0 }
        .opacity((enteredFading ?? fadesIn) && !arrived ? 0 : 1)
        .background(StudioPalette.backdrop)
        .onAppear {
            appeared()
            enteredFading = fadesIn
            guard fadesIn else { return }
            withAnimation(reduceMotion ? MobileStudioMotion.fade : MobileStudioMotion.layout) { arrived = true }
        }
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("take-player")
        .task {
            if reduceMotion && focusTitle {
                await Task.yield()
                titleFocused = true
            }
        }
        .alert("Couldn’t save favorite", isPresented: Binding(
            get: { favoriteError != nil }, set: { if !$0 { favoriteError = nil } }
        )) {
            Button("OK", role: .cancel) { favoriteError = nil }
        } message: {
            Text(favoriteError ?? "")
        }
        .sensoryFeedback(.impact(weight: .light), trigger: favoriteSaves)
        .sheet(isPresented: $showingExport) {
            NavigationStack { MobileAudioExportView(url: run.audio, title: run.libraryTitle) }
        }
        .sheet(isPresented: $showingDetails) {
            NavigationStack { detailSheet }
        }
    }

    private func jacket(wide: Bool) -> some View {
        ListeningJacket(name: run.libraryTitle, tags: run.libraryTags, wide: wide,
                        hidden: sleeveInFlight, onFrame: onSleeveFrame)
    }

    private func details(jacket showsJacket: Bool, wide: Bool) -> some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 23) {
                title(jacket: showsJacket, wide: wide)
                if hasPlayableAudio {
                    MobilePreviewControls(player: player, url: run.audio, nominalDuration: Double(run.preset.rawValue),
                                          playbackEnabled: playbackEnabled)
                }
                if run.status != .complete || !hasPlayableAudio {
                    Label(recoveryMessage, systemImage: run.status == .complete ? "exclamationmark.circle" : run.status.librarySymbol)
                        .foregroundStyle(.secondary)
                }
                actions
            }
            // Beside the jacket, across the hinge, the words start a gutter's width from the crease.
            .padding(.leading, showsJacket ? (wide ? 28 : 20) : 24)
            .padding(.trailing, wide ? 28 : 20)
            .padding(.top, wide || !showsJacket ? 28 : 10)
            .padding(.bottom, 24)
        }
    }

    private func title(jacket showsJacket: Bool, wide: Bool) -> some View {
        VStack(alignment: .leading, spacing: 12) {
            if showsJacket && !typeSize.isAccessibilitySize {
                jacket(wide: wide)
            }
            HStack {
                Text(run.started, format: .dateTime.month(.wide).day().year())
                    .font(.subheadline)
                    .foregroundStyle(.secondary)
                Spacer()
                Button(isFavorite ? "Remove from favorites" : "Add to favorites",
                       systemImage: isFavorite ? "star.fill" : "star", action: saveFavorite)
                    .labelStyle(.iconOnly)
                    .foregroundStyle(isFavorite ? StudioPalette.pink : StudioPalette.ink)
                    .frame(minWidth: 44, minHeight: 44)
                    .disabled(savingFavorite)
            }
            Text(run.libraryTitle)
                .font(.system(size: run.libraryTitle.count > 52 ? longTitle : (wide ? regularTitle : compactTitle), weight: .semibold, design: .serif).italic())
                .lineLimit(typeSize.isAccessibilitySize ? nil : 4)
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityAddTraits(.isHeader)
                .accessibilityIdentifier("take-player-title")
                .accessibilityFocused($titleFocused)
        }
    }

    private var recoveryMessage: String {
        switch run.status {
        case .running: "Your take is being generated."
        case .complete: "The audio file is missing. You can make another take from this brief."
        case .failed: playbackEnabled ? "This take couldn’t finish. Open the brief to edit it or try again." : "This take couldn’t finish. The brief is saved."
        case .cancelled: "You cancelled this take. The brief is saved."
        case .interrupted: "Generation stopped before the take finished. The brief is saved."
        }
    }

    private var actions: some View {
        VStack(alignment: .leading, spacing: 8) {
            if playbackEnabled && run.status != .running && (!hasPlayableAudio || run.status != .complete) {
                Button("Open brief in Compose", systemImage: "pencil", action: reuse)
                    .buttonStyle(MobileStudioButtonStyle(.primary))
            }
            if playbackEnabled && hasPlayableAudio {
                Button("Add to Mix", systemImage: "slider.horizontal.3", action: addToMix)
                    .buttonStyle(MobileStudioButtonStyle(.secondary))
            }
            VStack(spacing: 0) {
                if playbackEnabled && hasPlayableAudio && run.status == .complete {
                    MobileLibraryAction("Reuse brief", systemImage: "arrow.triangle.2.circlepath", action: reuse)
                    Divider().overlay(StudioPalette.rule)
                }
                if hasPlayableAudio {
                    MobileLibraryAction("Export audio", systemImage: "square.and.arrow.up") { showingExport = true }
                    Divider().overlay(StudioPalette.rule)
                }
                MobileLibraryAction("Take details", systemImage: "info.circle") { showingDetails = true }
            }
        }
    }

    private var detailSheet: some View {
        Form {
            Section {
                Label(run.status.libraryTitle, systemImage: run.status.librarySymbol)
                Text(run.started, format: .dateTime.year().month(.abbreviated).day().hour().minute())
                    .foregroundStyle(.secondary)
                LabeledContent("Length", value: "\(run.preset.rawValue) seconds")
                Button(isFavorite ? "Remove from favorites" : "Add to favorites",
                       systemImage: isFavorite ? "star.fill" : "star", action: saveFavorite)
                    .disabled(savingFavorite)
            }

            Section("Brief") {
                if !run.prompt.isEmpty { Text(run.prompt).textSelection(.enabled) }
                if let tags = run.composition?.tags, !tags.isEmpty {
                    LabeledContent("Style", value: tags.joined(separator: ", "))
                }
                LabeledContent("Seed", value: run.seed.formatted(.number.grouping(.never)))
            }
            if !run.lyrics.isEmpty {
                Section("Lyrics") { Text(run.lyrics).textSelection(.enabled) }
            }

        }
        .scrollContentBackground(.hidden)
        .background(StudioPalette.backdrop)
        .navigationTitle("Take details")
        .navigationBarTitleDisplayMode(.inline)
        .toolbar {
            ToolbarItem(placement: .topBarTrailing) {
                Button("Done") { showingDetails = false }
            }
        }

    }

    private func saveFavorite() {
        let favorite = !isFavorite
        savingFavorite = true
        Task {
            defer { savingFavorite = false }
            do {
                try await store.setFavorite(run.id, isFavorite: favorite)
                if favorite { favorites.insert(run.id) } else { favorites.remove(run.id) }
                favoriteSaves += 1
            } catch {
                favoriteError = error.localizedDescription
            }
        }
    }
}

extension RenderMeasurement {
    var libraryTitle: String {
        let brief = prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        if !brief.isEmpty { return brief }
        return composition?.tags.first ?? "Untitled take"
    }

    var libraryTags: [String] { composition?.tags ?? [] }
}

struct MobileLibraryAction: View {
    let title: String
    let systemImage: String
    let action: () -> Void

    @Environment(\.isEnabled) private var enabled

    init(_ title: String, systemImage: String, action: @escaping () -> Void) {
        self.title = title
        self.systemImage = systemImage
        self.action = action
    }

    var body: some View {
        Button(action: action) {
            HStack(spacing: 13) {
                Image(systemName: systemImage)
                    .font(.body.weight(.medium))
                    .frame(width: 24)
                    .accessibilityHidden(true)
                Text(title)
                Spacer(minLength: 7)
                Image(systemName: "chevron.right")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(.secondary)
                    .accessibilityHidden(true)
            }
            .padding(.vertical, 11)
            .frame(minHeight: 48)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .opacity(enabled ? 1 : 0.45)
    }
}

extension RenderMeasurement.Status {
    var libraryTitle: String {
        switch self {
        case .running: "Generating"
        case .complete: "Complete"
        case .cancelled: "Cancelled"
        case .failed: "Failed"
        case .interrupted: "Interrupted"
        }
    }

    var librarySymbol: String {
        switch self {
        case .running: "hourglass"
        case .complete: "checkmark.circle"
        case .cancelled: "xmark.circle"
        case .failed: "exclamationmark.circle"
        case .interrupted: "pause.circle"
        }
    }
}


/// A take's sleeve with its record out beside it. While a sleeve flies in to take its place the jacket is empty;
/// once it lands the record slides out of it, as it slid home on the pressing.
struct ListeningJacket: View {
    let name: String
    let tags: [String]
    let wide: Bool
    var hidden = false
    /// A recording's own waveform, printed on the jacket in place of the fan print, as its row in Library shows it.
    var peaks: [Float]? = nil
    /// The sleeve's frame in global coordinates.
    var onFrame: (CGRect) -> Void = { _ in }

    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var out: Bool
    @State private var sleeveFrame = CGRect.zero

    init(name: String, tags: [String], wide: Bool, hidden: Bool = false, peaks: [Float]? = nil,
         onFrame: @escaping (CGRect) -> Void = { _ in }) {
        self.name = name
        self.tags = tags
        self.wide = wide
        self.hidden = hidden
        self.peaks = peaks
        self.onFrame = onFrame
        _out = State(initialValue: !hidden)
    }

    var body: some View {
        GeometryReader { geometry in
            let side = min(geometry.size.width / 1.70, geometry.size.height - 12)
            let center = CGPoint(x: geometry.size.width / 2, y: geometry.size.height / 2)
            let sleeveX = center.x - side * 0.29
            ZStack(alignment: .topLeading) {
                PressedVinyl()
                    .frame(width: side * 0.96, height: side * 0.96)
                    .position(x: out ? center.x + side * 0.31 : sleeveX + side * 0.02, y: center.y)
                    .opacity(hidden ? 0 : 1)
                Group {
                    if let peaks, !peaks.isEmpty {
                        MobileSleeveWaveform(peaks: peaks, progress: nil, cornerRadius: side * 0.055)
                    } else {
                        RecordSleeve(name: name, tags: tags)
                    }
                }
                    .frame(width: side, height: side)
                    .shadow(color: .black.opacity(0.48), radius: 2, x: 3, y: 1)
                    .opacity(hidden ? 0 : 1)
                    .onGeometryChange(for: CGRect.self, of: { $0.frame(in: .global) }) { frame in
                        sleeveFrame = frame
                        onFrame(frame)
                    }
                    .position(x: sleeveX, y: center.y)
            }
        }
        .frame(height: wide ? 242 : 216)
        .onChange(of: hidden) { _, hidden in
            if hidden {
                out = false
                // A sleeve sent to a jacket already on screen needs to know where it is.
                if !sleeveFrame.isEmpty { onFrame(sleeveFrame) }
            } else {
                withAnimation(reduceMotion ? nil : StudioMotion.recordOut) { out = true }
            }
        }
        .accessibilityHidden(true)
    }
}

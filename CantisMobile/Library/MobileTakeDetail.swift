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
    let onSleeveFrame: (CGRect) -> Void
    let reuse: () -> Void
    let addToMix: () -> Void

    @Environment(\.dynamicTypeSize) private var typeSize
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @AccessibilityFocusState private var titleFocused: Bool
    @ScaledMetric(relativeTo: .title) private var compactTitle = 34.0
    @ScaledMetric(relativeTo: .largeTitle) private var regularTitle = 46.0
    @ScaledMetric(relativeTo: .title2) private var longTitle = 28.0
    @State private var savingFavorite = false
    @State private var favoriteError: String?
    @State private var showingDetails = false
    @State private var showingExport = false
    @State private var favoriteSaves = 0

    private var isFavorite: Bool { favorites.contains(run.id) }
    private var playbackEnabled: Bool { studio.active == nil }

    private var hasPlayableAudio: Bool {
        MobileLibraryStore.hasFile(at: run.audio)
    }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 23) {
                title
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
            .padding(.horizontal, wide ? 28 : 20)
            .padding(.top, wide ? 28 : 10)
            .padding(.bottom, 24)
        }
        .background(StudioPalette.backdrop)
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

    private var title: some View {
        VStack(alignment: .leading, spacing: 12) {
            if !typeSize.isAccessibilitySize {
                ListeningJacket(name: run.libraryTitle, tags: run.libraryTags, wide: wide,
                                hidden: sleeveInFlight, onFrame: onSleeveFrame)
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


struct ListeningJacket: View {
    let name: String
    let tags: [String]
    let wide: Bool
    var hidden = false
    var onFrame: (CGRect) -> Void = { _ in }

    var body: some View {
        GeometryReader { geometry in
            let side = min(geometry.size.width / 1.70, geometry.size.height - 12)
            let center = CGPoint(x: geometry.size.width / 2, y: geometry.size.height / 2)
            ZStack(alignment: .topLeading) {
                PressedVinyl()
                    .frame(width: side * 0.96, height: side * 0.96)
                    .position(x: center.x + side * 0.31, y: center.y)
                RecordSleeve(name: name, tags: tags)
                    .frame(width: side, height: side)
                    .shadow(color: .black.opacity(0.48), radius: 2, x: 3, y: 1)
                    .opacity(hidden ? 0 : 1)
                    .onGeometryChange(for: CGRect.self, of: { $0.frame(in: .named(MobileLibraryView.sleeveSpace)) },
                                      action: onFrame)
                    .position(x: center.x - side * 0.29, y: center.y)
            }
        }
        .frame(height: wide ? 242 : 216)
        .accessibilityHidden(true)
    }
}

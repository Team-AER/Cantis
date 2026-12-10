import SwiftUI

/// Settings ▸ Storage: how each kind of thing Cantis makes is saved, what it all takes on disk, and the clean-up
/// actions. Simple choices up front; codecs and sizes per minute under Sizes and codecs.
struct StorageSettingsPane: View {
    @Environment(StorageCenter.self) private var storage
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var showsDetails = false
    @State private var confirmingClear = false
    @State private var leftovers: [StorageLeftover]?

    var body: some View {
        @Bindable var storage = storage
        ScrollViewReader { reader in
        ScrollView {
            SettingsForm {
                SettingsSection("Saved formats") {
                    SettingsRow("Takes") {
                        choice("Takes", TakeAudioFormat.allCases, $storage.preferences.takes, title: \.title,
                               caption: { format in
                                   let size = "\(format.codec) · about \(StorageMeter.format(format.bytesPerMinute)) a minute"
                                   return format.isLossy ? size + "\n" + TakeAudioFormat.redrawNote : size
                               })
                    }
                    SettingsRow("Mix and stems") {
                        choice("Mix and stems", WorkingAudioFormat.allCases, $storage.preferences.working, title: \.title,
                               caption: { "\($0.codec) · about \(StorageMeter.format($0.bytesPerMinute)) a minute" })
                    }
                    SettingsRow("Covers") {
                        choice("Covers", CoverQuality.allCases, $storage.preferences.covers, title: \.title,
                               caption: { quality in
                                   let codec = TakeCoverFile.canEncodeHEIC ? quality.codec : "JPEG, up to \(quality.maximumSide) px"
                                   return "\(codec) · about \(StorageMeter.format(quality.typicalBytes)) each"
                               })
                    }
                    SettingsRow("Recordings") {
                        choice("Recordings", RecordingStoragePolicy.allCases, $storage.preferences.recordings, title: \.title,
                               caption: {
                                   $0 == .storeLossless
                                       ? "WAV and AIFF become Apple Lossless: the same samples, about half the space."
                                       : "Each file is kept exactly as it came."
                               })
                    }
                    SettingsRow(nil) {
                        DisclosureGroup("Sizes and codecs", isExpanded: $showsDetails) {
                            StorageFormatDetails(preferences: storage.preferences)
                                .padding(.top, 8)
                        }
                        .font(.callout)
                        .tint(StudioPalette.ink)
                    }
                    SettingsRow(nil) {
                        Text("Changes apply to what Cantis saves from now on.")
                            .font(.caption).foregroundStyle(.secondary)
                    }
                }
                SettingsSection("Usage") {
                    StorageUsageView(storage: storage)
                }
                SettingsSection("Clean up") {
                    Color.clear.frame(height: 0).id("clean-up")
                    SettingsRow("Cache limit") {
                        VStack(alignment: .leading, spacing: 4) {
                            StudioChips(label: "Cache limit", options: StoragePreferences.cacheLimits,
                                        selection: $storage.preferences.cacheLimit) { StorageMeter.format($0) }
                            Text("Core AI’s compiled models, diagnostics and training caches. The oldest go first.")
                                .font(.caption).foregroundStyle(.secondary)
                                .fixedSize(horizontal: false, vertical: true)
                        }
                    }
                    SettingsRow("Caches") {
                        Button("Clear caches…") {
                            Task {
                                await storage.measureClearable()
                                confirmingClear = true
                            }
                        }
                        .buttonStyle(.studioSecondary)
                        .disabled(storage.activity != nil || storage.isWorkRunning)
                    }
                    SettingsRow("Leftovers") {
                        VStack(alignment: .leading, spacing: 4) {
                            Button(storage.activity == .findingLeftovers ? "Looking…" : "Remove leftovers…") {
                                Task { leftovers = await storage.findLeftovers() }
                            }
                            .buttonStyle(.studioSecondary)
                            .disabled(storage.activity != nil || storage.isWorkRunning)
                            Text(storage.isWorkRunning
                                 ? "Clean-up waits until the render or training finishes."
                                 : "Files nothing uses any more. You’ll see the list before anything goes.")
                                .font(.caption).foregroundStyle(.secondary)
                                .contentTransition(.opacity)
                        }
                    }
                    if let report = storage.report {
                        SettingsRow(nil) {
                            Label(report, systemImage: "checkmark.circle")
                                .font(.callout)
                                .foregroundStyle(StudioPalette.ink)
                                .transition(.opacity.combined(with: .move(edge: .top)))
                        }
                    }
                }
            }
            .animation(reduceMotion ? nil : StudioMotion.layout, value: storage.report)
        }
        #if DEBUG
        .task {
            // `--ui-demo-storage-details` and `--ui-demo-storage-leftovers` (Debug, layout audit only): open the
            // codec table, or seed a few leftovers in the audit's temporary folders and show their confirmation.
            let arguments = ProcessInfo.processInfo.arguments
            guard CantisApp.isLayoutAudit else { return }
            if arguments.contains("--ui-demo-storage-details") { showsDetails = true }
            if arguments.contains("--ui-demo-storage-leftovers") {
                StorageDemo.seedLeftovers(in: storage.locations)
                try? await Task.sleep(for: .seconds(1.2))
                reader.scrollTo("clean-up", anchor: .top)
                try? await Task.sleep(for: .seconds(0.8))
                leftovers = await storage.findLeftovers()
            }
        }
        #endif
        }
        .frame(width: settingsWidth, height: 680)
        .task { await storage.measure() }
        .confirmationDialog("Clear caches?", isPresented: $confirmingClear, titleVisibility: .visible) {
            Button("Clear \(StorageMeter.format(storage.clearableBytes))", role: .destructive) {
                Task { await storage.clearCaches() }
            }
        } message: {
            Text("Core AI’s compiled models, the network cache, diagnostics reports and the training examples of sounds with no paused run go. Takes, mixes, recordings and sounds stay. The next render takes a little longer while Core AI compiles again. This can’t be undone.")
        }
        .sheet(item: Binding(get: { leftovers.map(LeftoverList.init) }, set: { if $0 == nil { leftovers = nil } })) { list in
            LeftoverConfirmation(leftovers: list.items) { chosen in
                leftovers = nil
                Task { await storage.remove(chosen) }
            } cancel: {
                leftovers = nil
            }
        }
    }

    /// A row of chips and a line saying what the chosen one means.
    private func choice<Value: Hashable>(_ label: String, _ options: [Value], _ selection: Binding<Value>,
                                         title: KeyPath<Value, String>, caption: @escaping (Value) -> String) -> some View {
        VStack(alignment: .leading, spacing: 5) {
            StudioChips(label: label, options: options, selection: selection) { $0[keyPath: title] }
            Text(caption(selection.wrappedValue))
                .font(.caption)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
                .contentTransition(.opacity)
                .animation(reduceMotion ? nil : StudioMotion.quick, value: selection.wrappedValue)
        }
    }

    private struct LeftoverList: Identifiable {
        let items: [StorageLeftover]
        var id: Int { items.hashValue }
    }
}

/// Every format, its codec and what a minute of it takes, the chosen ones marked. The bars share one scale, so the
/// difference between AAC and WAV is plain to see.
private struct StorageFormatDetails: View {
    let preferences: StoragePreferences

    var body: some View {
        let scale = Double(WorkingAudioFormat.uncompressed.bytesPerMinute)
        Grid(alignment: .leading, horizontalSpacing: 12, verticalSpacing: 6) {
            header("Takes")
            ForEach(TakeAudioFormat.allCases) { format in
                row(format.title, ["AAC 128k · M4A", "AAC 256k · M4A", "ALAC 16 · M4A", "PCM 16 · WAV"][TakeAudioFormat.allCases.firstIndex(of: format)!],
                    bytes: format.bytesPerMinute, scale: scale, chosen: format == preferences.takes)
            }
            header("Mix lanes and stems")
            ForEach(WorkingAudioFormat.allCases) { format in
                row(format.title, format == .lossless ? "ALAC 16/24 · CAF" : "Float 32 · CAF", bytes: format.bytesPerMinute,
                    scale: scale, chosen: format == preferences.working)
            }
        }
        .font(.caption)
        Text("Per minute of 48 kHz stereo. Apple Lossless varies with the music.")
            .font(.caption2).foregroundStyle(.tertiary)
            .padding(.top, 4)
    }

    private func header(_ title: String) -> some View {
        GridRow {
            Text(title).font(.caption.weight(.semibold)).foregroundStyle(.secondary)
                .gridCellColumns(4)
                .padding(.top, 4)
        }
    }

    private func row(_ title: String, _ codec: String, bytes: Int64, scale: Double, chosen: Bool) -> some View {
        GridRow(alignment: .center) {
            Label(title, systemImage: chosen ? "checkmark.circle.fill" : "circle")
                .foregroundStyle(chosen ? StudioPalette.ink : .secondary)
                .fixedSize()
            Text(codec).font(.caption.monospaced()).foregroundStyle(.secondary).fixedSize()
            Capsule()
                .fill(chosen ? StudioPalette.cobalt : Color.white.opacity(0.18))
                .frame(width: max(3, 72 * Double(bytes) / scale), height: 5)
                .frame(width: 72, alignment: .leading)
                .accessibilityHidden(true)
            Text(StorageMeter.format(bytes)).monospacedDigit().foregroundStyle(chosen ? .primary : .secondary)
        }
        .accessibilityElement(children: .combine)
    }
}

/// What each kind uses: one bar for the musician's own work, a legend, and models apart below.
private struct StorageUsageView: View {
    let storage: StorageCenter
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(SoundSync.self) private var sync: SoundSync?

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            let made = storage.made
            let total = made.reduce(Int64(0)) { $0 + $1.bytes }
            HStack(alignment: .firstTextBaseline) {
                Text(storage.usage.isEmpty ? "Measuring…" : StorageMeter.format(total))
                    .font(.title3.weight(.semibold).monospacedDigit())
                    .contentTransition(.numericText())
                Text("of your work").foregroundStyle(.secondary)
                Spacer()
                if storage.activity == .measuring { ProgressView().controlSize(.small) }
                Button("Measure again", systemImage: "arrow.clockwise") { Task { await storage.measure() } }
                    .labelStyle(.iconOnly)
                    .buttonStyle(.borderless)
                    .disabled(storage.activity != nil)
                    .help("Measure again")
            }
            StorageBar(usage: made, total: total)
                .frame(height: 10)
            LazyVGrid(columns: [GridItem(.flexible(), alignment: .leading), GridItem(.flexible(), alignment: .leading)],
                      alignment: .leading, spacing: 6) {
                ForEach(made) { item in legend(item) }
            }
            if let sync, sync.isEnabled, sync.cloud.sounds > 0 {
                Label("Sound recordings and versions also take \(StorageMeter.format(sync.cloud.bytes)) of your iCloud storage. Turning off iCloud in Sounds keeps them on this Mac.",
                      systemImage: "icloud")
                    .font(.caption).foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            Divider().overlay(StudioPalette.rule)
            ForEach(storage.models) { item in
                HStack {
                    Label(item.kind.title, systemImage: item.kind.systemImage).foregroundStyle(.secondary)
                    Spacer()
                    Text(StorageMeter.format(item.bytes)).monospacedDigit().foregroundStyle(.secondary)
                }
                .font(.callout)
                .accessibilityElement(children: .combine)
            }
            Text("Models are managed in Models.").font(.caption).foregroundStyle(.tertiary)
        }
        .animation(reduceMotion ? nil : StudioMotion.settle, value: storage.usage)
    }

    private func legend(_ item: StorageUsage) -> some View {
        HStack(spacing: 7) {
            Circle().fill(item.kind.tint).frame(width: 7, height: 7).accessibilityHidden(true)
            Text(item.kind.title)
            Spacer(minLength: 6)
            Text(StorageMeter.format(item.bytes)).monospacedDigit().foregroundStyle(.secondary)
                .contentTransition(.numericText())
        }
        .font(.callout)
        .padding(.trailing, 12)
        .accessibilityElement(children: .combine)
    }
}

/// The list of leftovers, each with why it can go, before anything is removed.
private struct LeftoverConfirmation: View {
    let leftovers: [StorageLeftover]
    let remove: ([StorageLeftover]) -> Void
    let cancel: () -> Void

    var body: some View {
        let total = leftovers.reduce(Int64(0)) { $0 + $1.bytes }
        VStack(alignment: .leading, spacing: 14) {
            Text(leftovers.isEmpty ? "No leftovers" : "Remove \(leftovers.count) \(leftovers.count == 1 ? "leftover" : "leftovers")?")
                .font(.title3.weight(.semibold))
            Text(leftovers.isEmpty
                 ? "Everything Cantis keeps is in use."
                 : "These files aren’t used by any take, mix, recording or sound. Removing them frees \(StorageMeter.format(total)) and can’t be undone.")
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            if !leftovers.isEmpty {
                List(leftovers) { item in
                    HStack {
                        VStack(alignment: .leading, spacing: 2) {
                            Text(item.name).lineLimit(1).truncationMode(.middle)
                            Text(item.reason).font(.caption).foregroundStyle(.secondary)
                        }
                        Spacer()
                        Text(StorageMeter.format(item.bytes)).monospacedDigit().foregroundStyle(.secondary)
                    }
                }
                // Tall enough for every row up to about six, then it scrolls.
                .frame(height: min(260, CGFloat(leftovers.count) * 42 + 14))
                .scrollContentBackground(.hidden)
                .background(StudioPalette.panel, in: .rect(cornerRadius: 8))
            }
            HStack {
                Spacer()
                Button(leftovers.isEmpty ? "Done" : "Cancel", action: cancel)
                    .keyboardShortcut(.cancelAction)
                    .buttonStyle(.studioSecondary)
                if !leftovers.isEmpty {
                    Button("Remove \(StorageMeter.format(total))", role: .destructive) { remove(leftovers) }
                        .buttonStyle(.studioPrimary)
                }
            }
        }
        .padding(22)
        .frame(width: 480)
        .background(StudioPalette.backdrop)
    }
}

#if DEBUG
/// Leftovers for a layout audit's Storage capture, written only into the audit's own temporary folders.
enum StorageDemo {
    static func seedLeftovers(in locations: any StorageInventory) {
        guard CantisApp.isLayoutAudit, let places = locations as? StorageLocations else { return }
        let work = places.temporary.appending(path: "\(TemporaryWork.prefix)99999999.1-separation-\(UUID().uuidString)",
                                              directoryHint: .isDirectory)
        try? FileManager.default.createDirectory(at: work, withIntermediateDirectories: true)
        try? Data(repeating: 0, count: 3_400_000).write(to: work.appending(path: "Source.caf"))
        let stale = Date.now.addingTimeInterval(-3600)
        for (name, bytes) in [("generated-4F2A1C.m4a", 1_900_000), ("generated-4F2A1C.cover-3b9e10aa.heic", 160_000)] {
            let url = places.generated.appending(path: name)
            try? Data(repeating: 0, count: bytes).write(to: url)
            try? FileManager.default.setAttributes([.modificationDate: stale], ofItemAtPath: url.path)
        }
        let deleting = places.recordings.appending(path: ".deleting-\(UUID().uuidString)", directoryHint: .isDirectory)
        try? FileManager.default.createDirectory(at: deleting, withIntermediateDirectories: true)
        try? Data(repeating: 0, count: 820_000).write(to: deleting.appending(path: "Kitchen piano.m4a"))
    }
}
#endif

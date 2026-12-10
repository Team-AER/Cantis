import SwiftUI

/// Storage's place in Models, the studio's settings: how new takes, Mix lanes, covers and recordings are saved, what
/// everything uses on this device, and the clean-up actions, each confirmed with what it removes.
struct MobileStoragePanel: View {
    @Bindable var storage: StorageCenter
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(MobileSoundShelf.self) private var shelf: MobileSoundShelf?
    @State private var confirmingSounds = false
    /// Why removing sounds from this device didn't fully work, said under its button.
    @State private var soundsFailure: String?
    @State private var showsDetails = false
    @State private var confirmingClear = false
    @State private var leftovers: [StorageLeftover]?

    var body: some View {
        MobileSetupPanel {
            VStack(alignment: .leading, spacing: 3) {
                Label {
                    Text("Storage")
                } icon: {
                    Image(systemName: "externaldrive").foregroundStyle(StudioPalette.ink)
                }
                .font(.headline)
                .foregroundStyle(.white)
            }
            .accessibilityElement(children: .combine)
            .accessibilityAddTraits(.isHeader)
            usage
            Divider().overlay(StudioPalette.rule)
            takes
            segmented("Mix and stems", WorkingAudioFormat.allCases, $storage.preferences.working, title: \.title,
                      caption: "\(storage.preferences.working.codec) · about \(StorageMeter.format(storage.preferences.working.bytesPerMinute)) a minute")
            segmented("Covers", CoverQuality.allCases, $storage.preferences.covers, title: \.title,
                      caption: coverCaption)
            segmented("Recordings", RecordingStoragePolicy.allCases, $storage.preferences.recordings, title: \.title,
                      caption: storage.preferences.recordings == .storeLossless
                        ? "WAV and AIFF become Apple Lossless: the same samples, about half the space."
                        : "Each file is kept exactly as it came.")
            Text("Changes apply to what Cantis saves from now on.")
                .font(.footnote).foregroundStyle(.secondary)
            Divider().overlay(StudioPalette.rule)
            cleanUp
            if let shelf, shelf.sync.isEnabled, !shelf.sounds.isEmpty {
                Divider().overlay(StudioPalette.rule)
                sounds(shelf)
            }
        }
        .accessibilityIdentifier("storage-panel")
        .animation(reduceMotion ? nil : MobileStudioMotion.select, value: storage.preferences)
        .task { await storage.measure() }
        .confirmationDialog("Clear caches?", isPresented: $confirmingClear, titleVisibility: .visible) {
            Button("Clear \(StorageMeter.format(storage.clearableBytes))", role: .destructive) {
                Task { await storage.clearCaches() }
            }
        } message: {
            Text("Core AI’s compiled models and the network cache go. Takes, mixes and recordings stay. The next take may take a little longer to start. This can’t be undone.")
        }
        .sheet(isPresented: Binding(get: { leftovers != nil }, set: { if !$0 { leftovers = nil } })) {
            NavigationStack {
                MobileLeftoverList(leftovers: leftovers ?? []) { chosen in
                    leftovers = nil
                    Task { await storage.remove(chosen) }
                }
            }
            .presentationDetents([.medium, .large])
        }
    }

    // MARK: Sounds

    /// Sounds synced through iCloud can leave this device and come back when they're wanted.
    private func sounds(_ shelf: MobileSoundShelf) -> some View {
        let device = MobileSoundShelf.deviceName
        let bytes = shelf.removableBytes
        return VStack(alignment: .leading, spacing: 8) {
            Text("Sounds").font(.subheadline.weight(.semibold))
            Text("Versions and recordings that are also in iCloud can leave this \(device). They download again when you ask for them in Sounds, Compose or Record.")
                .font(.footnote).foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            Button(bytes > 0 ? "Remove \(StorageMeter.format(bytes)) of sounds…" : "Nothing to remove", systemImage: "icloud.and.arrow.down") {
                confirmingSounds = true
            }
            .buttonStyle(MobileStudioButtonStyle(.secondary))
            .disabled(bytes == 0)
            .accessibilityIdentifier("storage-remove-sounds")
            if let soundsFailure {
                Label(soundsFailure, systemImage: "exclamationmark.circle")
                    .font(.footnote)
                    .foregroundStyle(MobileSoundInk.amber)
                    .fixedSize(horizontal: false, vertical: true)
                    .transition(.opacity)
                    .accessibilityIdentifier("storage-sounds-failure")
            }
        }
        .animation(MobileStudioMotion.quick, value: soundsFailure)
        .confirmationDialog("Remove downloaded sounds from this \(device)?", isPresented: $confirmingSounds, titleVisibility: .visible) {
            Button("Remove \(StorageMeter.format(bytes))", role: .destructive) {
                soundsFailure = nil
                Task {
                    soundsFailure = await shelf.evictEverything()
                    await storage.measure()
                }
            }
        } message: {
            Text("They stay in iCloud and on your other devices. Sounds you keep only on this \(device) aren’t touched.")
        }
    }

    // MARK: Usage

    private var usage: some View {
        let made = storage.made.filter { MobileStorageLocations.kinds.contains($0.kind) }
        let total = made.reduce(Int64(0)) { $0 + $1.bytes }
        return VStack(alignment: .leading, spacing: 10) {
            HStack(alignment: .firstTextBaseline) {
                Text(storage.usage.isEmpty ? "Measuring…" : StorageMeter.format(total))
                    .font(.title3.weight(.semibold).monospacedDigit())
                    .contentTransition(.numericText())
                Text("of your work").font(.subheadline).foregroundStyle(.secondary)
                Spacer()
                if storage.activity == .measuring { ProgressView().controlSize(.small) }
            }
            StorageBar(usage: made, total: total).frame(height: 10)
            VStack(spacing: 0) {
                ForEach(made) { item in
                    HStack(spacing: 8) {
                        Circle().fill(item.kind.tint).frame(width: 8, height: 8).accessibilityHidden(true)
                        Text(item.kind.title).font(.subheadline)
                        Spacer()
                        Text(StorageMeter.format(item.bytes)).font(.subheadline.monospacedDigit()).foregroundStyle(.secondary)
                    }
                    .frame(minHeight: 30)
                    .accessibilityElement(children: .combine)
                }
                ForEach(storage.models) { item in
                    HStack(spacing: 8) {
                        Image(systemName: item.kind.systemImage).font(.caption).foregroundStyle(.secondary).frame(width: 8)
                            .accessibilityHidden(true)
                        Text(item.kind.title).font(.subheadline).foregroundStyle(.secondary)
                        Spacer()
                        Text(StorageMeter.format(item.bytes)).font(.subheadline.monospacedDigit()).foregroundStyle(.secondary)
                    }
                    .frame(minHeight: 30)
                    .accessibilityElement(children: .combine)
                }
            }
        }
        .animation(reduceMotion ? nil : StudioMotion.settle, value: storage.usage)
    }

    // MARK: Formats

    private var takes: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Takes").font(.subheadline.weight(.semibold))
            VStack(spacing: 0) {
                ForEach(TakeAudioFormat.allCases) { format in
                    let selected = format == storage.preferences.takes
                    Button {
                        storage.preferences.takes = format
                    } label: {
                        HStack(spacing: 12) {
                            Image(systemName: selected ? "checkmark.circle.fill" : "circle")
                                .foregroundStyle(selected ? StudioPalette.ink : .secondary)
                                .accessibilityHidden(true)
                            VStack(alignment: .leading, spacing: 1) {
                                Text(format.title)
                                if showsDetails || selected {
                                    Text(format.codec).font(.caption).foregroundStyle(.secondary)
                                }
                            }
                            Spacer(minLength: 8)
                            Text("\(StorageMeter.format(format.bytesPerMinute))/min")
                                .font(.caption.monospacedDigit())
                                .foregroundStyle(selected ? StudioPalette.ink : .secondary)
                        }
                        .frame(minHeight: 46)
                        .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .accessibilityAddTraits(selected ? .isSelected : [])
                    .accessibilityHint("\(format.codec), about \(StorageMeter.format(format.bytesPerMinute)) a minute")
                    if format != TakeAudioFormat.allCases.last { Divider().overlay(StudioPalette.rule) }
                }
            }
            if storage.preferences.takes.isLossy {
                Text(TakeAudioFormat.redrawNote)
                    .font(.footnote).foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
                    .transition(.opacity)
            }
            Button(showsDetails ? "Hide codecs" : "Show codecs") { showsDetails.toggle() }
                .font(.footnote.weight(.medium))
                .foregroundStyle(StudioPalette.ink)
                .frame(minHeight: 44, alignment: .leading)
        }
    }

    private var coverCaption: String {
        let quality = storage.preferences.covers
        let codec = TakeCoverFile.canEncodeHEIC ? quality.codec : "JPEG, up to \(quality.maximumSide) px"
        return "\(codec) · about \(StorageMeter.format(quality.typicalBytes)) each"
    }

    private func segmented<Value: Hashable & Identifiable>(_ label: String, _ options: [Value], _ selection: Binding<Value>,
                                                           title: KeyPath<Value, String>, caption: String) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(label).font(.subheadline.weight(.semibold))
            MobileStudioSegments {
                ForEach(options) { option in
                    let selected = option == selection.wrappedValue
                    Button {
                        selection.wrappedValue = option
                    } label: {
                        Text(option[keyPath: title]).lineLimit(1).minimumScaleFactor(0.8).frame(maxWidth: .infinity)
                    }
                    .buttonStyle(MobileStudioSegmentStyle(selected: selected))
                    .accessibilityAddTraits(selected ? .isSelected : [])
                }
            }
            .accessibilityLabel(label)
            Text(caption)
                .font(.footnote)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
                .contentTransition(.opacity)
        }
    }

    // MARK: Clean up

    private var cleanUp: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 10) {
                Button("Clear caches", systemImage: "arrow.triangle.2.circlepath") {
                    Task {
                        await storage.measureClearable()
                        confirmingClear = true
                    }
                }
                .buttonStyle(MobileStudioButtonStyle(.secondary))
                Button(storage.activity == .findingLeftovers ? "Looking…" : "Leftovers", systemImage: "sparkles") {
                    Task { leftovers = await storage.findLeftovers() }
                }
                .buttonStyle(MobileStudioButtonStyle(.secondary))
            }
            .disabled(storage.activity != nil || storage.isWorkRunning)
            HStack {
                Text("Cache limit").font(.subheadline)
                Spacer()
                Picker("Cache limit", selection: $storage.preferences.cacheLimit) {
                    ForEach(StoragePreferences.cacheLimits, id: \.self) { Text(StorageMeter.format($0)).tag($0) }
                }
                .pickerStyle(.menu)
                .tint(StudioPalette.ink)
            }
            Text(storage.isWorkRunning
                 ? "Clean-up waits until the take finishes."
                 : "Leftovers are files nothing uses any more; you’ll see the list first.")
                .font(.footnote).foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            if let report = storage.report {
                Label(report, systemImage: "checkmark.circle")
                    .font(.footnote.weight(.medium))
                    .foregroundStyle(StudioPalette.ink)
                    .transition(.opacity)
            }
        }
    }
}

/// The leftovers, each with why it can go, before anything is removed.
private struct MobileLeftoverList: View {
    let leftovers: [StorageLeftover]
    let remove: ([StorageLeftover]) -> Void
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        let total = leftovers.reduce(Int64(0)) { $0 + $1.bytes }
        List {
            Section {
                ForEach(leftovers) { item in
                    HStack {
                        VStack(alignment: .leading, spacing: 2) {
                            Text(item.name).lineLimit(1).truncationMode(.middle)
                            Text(item.reason).font(.caption).foregroundStyle(.secondary)
                        }
                        Spacer()
                        Text(StorageMeter.format(item.bytes)).font(.subheadline.monospacedDigit()).foregroundStyle(.secondary)
                    }
                    .listRowBackground(StudioPalette.panel)
                }
            } footer: {
                Text(leftovers.isEmpty
                     ? "Everything Cantis keeps is in use."
                     : "Nothing here is used by a take, mix or recording. Removing frees \(StorageMeter.format(total)) and can’t be undone.")
            }
        }
        .scrollContentBackground(.hidden)
        .background(StudioPalette.backdrop)
        .navigationTitle(leftovers.isEmpty ? "No leftovers" : "\(leftovers.count) leftovers")
        .navigationBarTitleDisplayMode(.inline)
        .toolbar {
            ToolbarItem(placement: .cancellationAction) { Button(leftovers.isEmpty ? "Done" : "Cancel") { dismiss() } }
            if !leftovers.isEmpty {
                ToolbarItem(placement: .confirmationAction) {
                    Button("Remove", role: .destructive) { remove(leftovers) }
                }
            }
        }
    }
}

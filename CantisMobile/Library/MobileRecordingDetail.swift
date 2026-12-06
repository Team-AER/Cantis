import SwiftUI

struct MobileRecordingDetail: View {
    let recording: MobilePersonalRecording
    let url: URL
    let studio: MobileStudio
    let player: MobilePlayer
    let wide: Bool
    let waveforms: MobileSleeveWaveforms
    let useReference: () -> Void
    let addToMix: () -> Void
    let importRecording: () -> Void
    let onDelete: () -> Void

    @State private var confirmingDeletion = false
    @State private var deleting = false
    @State private var deletionError: String?
    @State private var peaks: [Float]?

    private var available: Bool { MobileLibraryStore.hasFile(at: url) }
    private var editingEnabled: Bool { studio.active == nil && !studio.importingAudio }

    private var referenced: Bool { Self.isReferenced(url, in: studio) }

    /// Whether the draft, a saved preset or a take's brief points at this recording.
    static func isReferenced(_ url: URL, in studio: MobileStudio) -> Bool {
        let path = url.standardizedFileURL.path
        func usesRecording(_ composition: MobileComposition) -> Bool {
            [composition.source, composition.reference, composition.coverReference].contains {
                $0?.url.standardizedFileURL.path == path
            }
        }
        return usesRecording(studio.draft)
            || studio.presets.contains { usesRecording($0.composition) }
            || studio.history.contains { $0.composition.map(usesRecording) ?? false }
    }

    /// Stops playback of the recording if needed and removes it from the library.
    static func delete(_ recording: MobilePersonalRecording, from studio: MobileStudio, player: MobilePlayer) async throws {
        let url = studio.libraryStore.recordingURL(recording)
        if player.url?.standardizedFileURL == url.standardizedFileURL { player.stop() }
        try await studio.libraryStore.deleteRecording(recording.id)
        studio.recordingsDidChange()
    }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 24) {
                // The recording's own waveform jacket, as its row shows it, with its record out beside it.
                ListeningJacket(name: recording.title, tags: [], wide: wide, peaks: peaks ?? waveforms.cached(url))
                VStack(alignment: .leading, spacing: 5) {
                    Text(recording.title)
                        .font(.system(.title, design: .serif, weight: .semibold).italic())
                        .accessibilityAddTraits(.isHeader)
                    Text(recording.createdAt, format: .dateTime.year().month(.abbreviated).day())
                        .font(.subheadline)
                        .foregroundStyle(.secondary)
                }
                if available {
                    MobilePreviewControls(player: player, url: url, nominalDuration: recording.duration,
                                          playbackEnabled: studio.active == nil)
                } else {
                    Label("The saved audio is missing. Import the original file to listen again.", systemImage: "exclamationmark.circle")
                        .foregroundStyle(.secondary)
                }
                actions
            }
            .padding(.horizontal, wide ? 28 : 20)
            .padding(.top, wide ? 28 : 10)
            .padding(.bottom, 24)
        }
        .background(StudioPalette.backdrop)
        .disabled(deleting)
        .accessibilityIdentifier("recording-detail")
        .task(id: url) {
            guard waveforms.cached(url) == nil else { return }
            peaks = await waveforms.peaks(for: url, cache: studio.libraryStore.waveformCacheURL(recording))
        }
        .alert("Couldn’t delete recording", isPresented: Binding(
            get: { deletionError != nil }, set: { if !$0 { deletionError = nil } }
        )) {
            Button("OK", role: .cancel) { deletionError = nil }
        } message: {
            Text(deletionError ?? "")
        }
    }

    private var actions: some View {
        VStack(spacing: 0) {
            if available {
                if studio.active == nil {
                    Button("Use as reference", systemImage: "waveform", action: useReference)
                        .buttonStyle(MobileStudioButtonStyle(.secondary))
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .disabled(!editingEnabled)
                        .padding(.bottom, 8)
                    MobileLibraryAction("Add to Mix", systemImage: "slider.horizontal.3", action: addToMix)
                    Divider().overlay(StudioPalette.rule)
                }
                ShareLink(item: url) {
                    Label("Share recording", systemImage: "square.and.arrow.up")
                        .frame(maxWidth: .infinity, minHeight: 48, alignment: .leading)
                }
                .buttonStyle(.plain)
                Divider().overlay(StudioPalette.rule)
            } else if editingEnabled {
                Button("Import original file", systemImage: "plus", action: importRecording)
                    .buttonStyle(MobileStudioButtonStyle(.primary))
                    .disabled(!editingEnabled)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
            if editingEnabled {
                Button("Delete recording", systemImage: "trash", role: .destructive) {
                    confirmingDeletion = true
                }
                .frame(maxWidth: .infinity, minHeight: 48, alignment: .leading)
                .confirmationDialog("Delete this recording?", isPresented: $confirmingDeletion, titleVisibility: .visible) {
                    Button("Delete recording", role: .destructive, action: deleteRecording)
                    Button("Cancel", role: .cancel) {}
                } message: {
                    if referenced {
                        Text("This removes the Cantis copy. Any draft, preset, or take brief that uses it will need a replacement recording.")
                    } else {
                        Text("This removes the Cantis copy of \(recording.originalName).")
                    }
                }
            }
            if deleting { ProgressView("Deleting recording…").padding(.vertical, 12) }
        }
    }

    private func deleteRecording() {
        guard !deleting, editingEnabled else { return }
        deleting = true
        Task {
            defer { deleting = false }
            do {
                try await Self.delete(recording, from: studio, player: player)
                onDelete()
            } catch {
                deletionError = error.localizedDescription
            }
        }
    }
}

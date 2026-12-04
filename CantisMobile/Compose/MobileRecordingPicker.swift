import SwiftUI

/// Recordings already in Library, offered as a source or reference beside the Files importer.
struct MobileRecordingPicker: View {
    let store: MobileLibraryStore
    let revision: Int
    /// "source" or "reference".
    let role: String
    let choose: (MobilePersonalRecording) -> Void
    let chooseFromFiles: () -> Void
    @Environment(\.dismiss) private var dismiss
    @State private var recordings: [MobilePersonalRecording]?

    var body: some View {
        NavigationStack {
            Group {
                if let recordings, recordings.isEmpty {
                    ContentUnavailableView {
                        Label("No recordings yet", systemImage: "waveform")
                    } description: {
                        Text("Recordings you import into Library appear here.")
                    } actions: {
                        filesButton
                    }
                } else {
                    List {
                        Section {
                            ForEach(recordings ?? []) { recording in row(recording) }
                        } footer: {
                            if recordings == nil {
                                ProgressView().frame(maxWidth: .infinity)
                            }
                        }
                        Section { filesButton }
                    }
                    .scrollContentBackground(.hidden)
                }
            }
            .background(StudioPalette.backdrop)
            .navigationTitle("Choose \(role)")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Cancel") { dismiss() }
                }
            }
        }
        .task(id: revision) {
            let contents = await store.contents()
            guard !Task.isCancelled else { return }
            recordings = contents.recordings
        }
    }

    private var filesButton: some View {
        Button("Choose from Files", systemImage: "folder") {
            dismiss()
            chooseFromFiles()
        }
        .frame(minHeight: 44)
        .tint(StudioPalette.ink)
    }

    private func row(_ recording: MobilePersonalRecording) -> some View {
        let available = MobileLibraryStore.hasFile(at: store.recordingURL(recording))
        return Button {
            choose(recording)
            dismiss()
        } label: {
            HStack(spacing: 12) {
                RecordSleeve(name: recording.title, tags: [], lifted: false)
                    .frame(width: 44, height: 44)
                    .accessibilityHidden(true)
                VStack(alignment: .leading, spacing: 3) {
                    Text(recording.title)
                        .font(.headline)
                        .foregroundStyle(.primary)
                    Text("\(recording.createdAt.formatted(date: .abbreviated, time: .shortened)) · \(MobilePreviewControls.timeLabel(recording.duration))")
                        .font(.subheadline)
                        .foregroundStyle(.secondary)
                }
                Spacer(minLength: 0)
            }
            .frame(minHeight: 44)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .disabled(!available)
        .accessibilityHint(available ? "Uses this recording as the \(role)." : "This recording is unavailable.")
        .accessibilityIdentifier("compose-library-recording")
    }
}

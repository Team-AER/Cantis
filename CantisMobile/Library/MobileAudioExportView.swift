import SwiftUI

struct MobileAudioExportView: View {
    let url: URL
    let title: String

    @Environment(\.dismiss) private var dismiss
    @State private var format: AudioExportFormat = .stored
    @State private var pendingFormat: AudioExportFormat?
    @State private var artifact: URL?
    @State private var errorMessage: String?
    @State private var storedCodec: String?

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 20) {
                Text(title)
                    .font(.system(.title, design: .serif, weight: .semibold).italic())
                    .accessibilityAddTraits(.isHeader)
                VStack(alignment: .leading, spacing: 6) {
                    Text("Format").font(.headline)
                    formatRow(.stored, storedLabel, extensionLabel: "." + url.pathExtension.lowercased())
                    Divider()
                    formatRow(.wav, "WAV", extensionLabel: ".wav")
                    Divider()
                    formatRow(.aac, "AAC", extensionLabel: ".m4a")
                    Divider()
                    formatRow(.alac, "Apple Lossless", extensionLabel: ".m4a")
                }
                .disabled(pendingFormat != nil)

                if pendingFormat != nil {
                    ProgressView("Preparing export…")
                        .frame(minHeight: 48)
                } else if let artifact {
                    ShareLink(item: artifact) {
                        Label("Share or save audio", systemImage: "square.and.arrow.up")
                            .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(MobileStudioButtonStyle(.primary))
                } else {
                    Button {
                        pendingFormat = format
                    } label: {
                        Label("Prepare export", systemImage: "arrow.down.to.line")
                            .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(MobileStudioButtonStyle(.primary))
                }
            }
            .padding(20)
        }
        .background(StudioPalette.backdrop)
        .navigationTitle("Export audio")
        .navigationBarTitleDisplayMode(.inline)
        .toolbar { ToolbarItem(placement: .confirmationAction) { Button("Done") { dismiss() } } }
        .onChange(of: format) { clearArtifact() }
        .task(id: url) { storedCodec = AudioStorageEncoder.codecName(of: url) }
        .onDisappear { clearArtifact() }
        .task(id: pendingFormat) {
            guard let pendingFormat else { return }
            await prepare(pendingFormat)
        }
        .alert("Couldn’t export audio", isPresented: Binding(
            get: { errorMessage != nil }, set: { if !$0 { errorMessage = nil } }
        )) {
            Button("OK", role: .cancel) { errorMessage = nil }
        } message: {
            Text(errorMessage ?? "")
        }
    }

    /// The take as Cantis keeps it, named by its codec.
    private var storedLabel: String {
        storedCodec.map { "As stored · \($0)" } ?? "As stored"
    }

    private func formatRow(_ candidate: AudioExportFormat, _ label: String, extensionLabel: String) -> some View {
        Button {
            format = candidate
        } label: {
            HStack(spacing: 12) {
                Image(systemName: format == candidate ? "checkmark.circle.fill" : "circle")
                    .foregroundStyle(format == candidate ? StudioPalette.ink : .secondary)
                    .accessibilityHidden(true)
                Text(label)
                Spacer(minLength: 10)
                Text(extensionLabel)
                    .font(.subheadline.monospaced())
                    .foregroundStyle(.secondary)
            }
            .padding(.horizontal, 12)
            .frame(minHeight: 50)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityAddTraits(format == candidate ? .isSelected : [])
    }

    private func prepare(_ format: AudioExportFormat) async {
        defer { pendingFormat = nil }
        let directory = URL.temporaryDirectory.appending(path: UUID().uuidString, directoryHint: .isDirectory)
        do {
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
            let configuration = AudioExportConfiguration(format: format, sampleRate: 0, title: title, tags: [])
            let exported = try await AudioExportService().export(sourceURL: url, destinationDirectory: directory,
                                                                 configuration: configuration)
            try Task.checkCancellation()
            artifact = exported
        } catch {
            try? FileManager.default.removeItem(at: directory)
            if !Task.isCancelled { errorMessage = error.localizedDescription }
        }
    }

    private func clearArtifact() {
        guard let artifact else { return }
        try? FileManager.default.removeItem(at: artifact.deletingLastPathComponent())
        self.artifact = nil
    }
}

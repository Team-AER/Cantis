import SwiftData
import SwiftUI
import UniformTypeIdentifiers

/// Required clip inputs for the current studio draft. Every clip chosen here is kept in
/// Library's recordings, and recordings already there can be chosen directly.
struct AudioImportView: View {
    @Environment(GenerationViewModel.self) private var viewModel
    @Environment(RecordingLibraryViewModel.self) private var recordings
    @State private var importingSource = false
    @State private var importingRefer = false
    @State private var showReference = false

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            audioInputs
            if viewModel.mode.requiresRepaintMask {
                repaintRangeEditor
            }
        }
    }

    // MARK: - Audio inputs

    private var audioInputs: some View {
        VStack(alignment: .leading, spacing: 14) {
            if viewModel.mode.requiresSourceAudio {
                audioSlot(
                    title: "Source audio",
                    url: kept(Bindable(viewModel).sourceAudioURL),
                    importing: $importingSource,
                    helper: "Your new track will follow the length of this clip."
                )
            }
            if viewModel.mode.requiresReferAudio {
                referenceSlot
            } else if viewModel.mode == .cover {
                DisclosureGroup(viewModel.referAudioURL?.lastPathComponent ?? "Add a reference clip (optional)", isExpanded: $showReference) {
                    referenceSlot.padding(.top, 8)
                }
            }
        }
    }

    private var referenceSlot: some View {
        audioSlot(title: "Reference clip", url: kept(Bindable(viewModel).referAudioURL), importing: $importingRefer,
                  helper: "Choose a recording with the tone or texture you want.")
    }

    @ViewBuilder
    private func audioSlot(
        title: String,
        url: Binding<URL?>,
        importing: Binding<Bool>,
        helper: String
    ) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text(title).font(.title3.weight(.semibold))
                Spacer()
                if url.wrappedValue != nil {
                    Button("Clear") { url.wrappedValue = nil }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                    Button("Replace…") { importing.wrappedValue = true }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                }
                libraryMenu(title: title, url: url)
            }
            if let resolved = url.wrappedValue {
                Label(resolved.lastPathComponent, systemImage: "waveform")
                    .font(.caption.monospaced())
                    .lineLimit(1)
                    .truncationMode(.middle)
                    .padding(8)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(.tint.opacity(0.08), in: RoundedRectangle(cornerRadius: 8))
            } else {
                AudioDropZone(selectedFileURL: url, title: title) { importing.wrappedValue = true }
            }
            Text(helper).font(.caption).foregroundStyle(.secondary)
        }
        .fileImporter(
            isPresented: importing,
            allowedContentTypes: [.audio, UTType.wav, UTType("public.mp3") ?? .audio,
                                  UTType("public.mpeg-4-audio") ?? .audio],
            allowsMultipleSelection: false
        ) { result in
            if case let .success(urls) = result, let first = urls.first {
                url.wrappedValue = first
            }
        }
    }

    /// Recordings the musician brought in earlier, newest first.
    private func libraryMenu(title: String, url: Binding<URL?>) -> some View {
        Menu("From Library…") {
            let choices = recordings.available
            if choices.isEmpty {
                Text("No recordings yet")
            }
            ForEach(choices) { recording in
                let duration = Duration.seconds(recording.duration).formatted(.time(pattern: .minuteSecond))
                let date = recording.createdAt.formatted(date: .abbreviated, time: recordings.showsTime.contains(recording.id) ? .shortened : .omitted)
                Button("\(recording.title) · \(date) · \(duration)") { url.wrappedValue = recordings.url(for: recording) }
            }
        }
        .menuStyle(.button)
        .buttonStyle(.bordered)
        .controlSize(.small)
        .fixedSize()
        .accessibilityLabel("Choose \(title.lowercased()) from Library")
        .help("Choose one of your recordings")
        .task { await recordings.reload() }
    }

    /// Saves a newly chosen clip to the recordings, then points the draft at the library's copy
    /// unless the musician has changed the clip in the meantime.
    private func kept(_ url: Binding<URL?>) -> Binding<URL?> {
        Binding {
            url.wrappedValue
        } set: { chosen in
            url.wrappedValue = chosen
            guard let chosen, !recordings.store.holds(chosen) else { return }
            Task {
                if let copy = await recordings.keep(chosen), url.wrappedValue == chosen { url.wrappedValue = copy }
            }
        }
    }

    // MARK: - Repaint ranges

    private var repaintRangeEditor: some View {
        GroupBox("Repaint ranges") {
            VStack(alignment: .leading, spacing: 6) {
                HStack {
                    Text("Frames inside any range are regenerated. Everything else is kept from the source.")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                    Spacer()
                    Button {
                        let last = viewModel.repaintRanges.last?.end ?? 0
                        viewModel.repaintRanges.append(
                            RepaintRange(start: last, end: min(last + 5, viewModel.sourceDuration ?? last + 5))
                        )
                    } label: {
                        Label("Add range", systemImage: "plus.circle")
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                    .disabled((viewModel.repaintRanges.last?.end ?? 0) >= (viewModel.sourceDuration ?? 0))
                }

                if viewModel.repaintRanges.isEmpty {
                    Text("No ranges yet. Add one to repaint a slice of the source audio.")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                } else {
                    ForEach(viewModel.repaintRanges.indices, id: \.self) { idx in
                        HStack(spacing: 8) {
                            Text("[\(idx + 1)]")
                                .font(.caption.monospacedDigit())
                                .foregroundStyle(.secondary)
                                .frame(width: 24, alignment: .leading)
                            TextField(
                                "start",
                                value: Bindable(viewModel).repaintRanges[idx].start,
                                format: .number.precision(.fractionLength(1))
                            )
                            .textFieldStyle(.roundedBorder)
                            .frame(width: 70)
                            Text("→").foregroundStyle(.secondary)
                            TextField(
                                "end",
                                value: Bindable(viewModel).repaintRanges[idx].end,
                                format: .number.precision(.fractionLength(1))
                            )
                            .textFieldStyle(.roundedBorder)
                            .frame(width: 70)
                            Text("sec").font(.caption2).foregroundStyle(.secondary)
                            Spacer()
                            Button(role: .destructive) {
                                viewModel.repaintRanges.remove(at: idx)
                            } label: {
                                Image(systemName: "trash")
                            }
                            .buttonStyle(.borderless)
                        }
                    }
                }
            }
        }
    }

}

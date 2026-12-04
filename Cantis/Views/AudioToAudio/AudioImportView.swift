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
    /// Why a chosen clip couldn't be copied into Library, by slot title.
    @State private var keepFailures: [String: String] = [:]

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
                    url: kept(Bindable(viewModel).sourceAudioURL, slot: "Source audio"),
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
        audioSlot(title: "Reference clip", url: kept(Bindable(viewModel).referAudioURL, slot: "Reference clip"), importing: $importingRefer,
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
            // A narrow column puts the actions under the title rather than squeezing it.
            ViewThatFits(in: .horizontal) {
                HStack {
                    slotTitle(title)
                    Spacer()
                    slotActions(title: title, url: url, importing: importing)
                }
                VStack(alignment: .leading, spacing: 6) {
                    slotTitle(title)
                    HStack { slotActions(title: title, url: url, importing: importing) }
                }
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
            if let failure = keepFailures[title] {
                Label("Couldn’t keep a copy in Library. \(failure) Compose uses the original file.",
                      systemImage: "exclamationmark.triangle")
                    .font(.caption).foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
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

    private func slotTitle(_ title: String) -> some View {
        Text(title).font(.title3.weight(.semibold)).fixedSize()
    }

    @ViewBuilder
    private func slotActions(title: String, url: Binding<URL?>, importing: Binding<Bool>) -> some View {
        if url.wrappedValue != nil {
            Button("Clear") { url.wrappedValue = nil }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .fixedSize()
            Button("Replace…") { importing.wrappedValue = true }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .fixedSize()
        }
        libraryMenu(title: title, url: url)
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
    /// unless the musician has changed the clip in the meantime. A take dragged from Library is
    /// used where it is.
    private func kept(_ url: Binding<URL?>, slot: String) -> Binding<URL?> {
        Binding {
            url.wrappedValue
        } set: { chosen in
            url.wrappedValue = chosen
            keepFailures[slot] = nil
            // Library's own recordings and takes are already kept; only outside files are copied in.
            guard let chosen, !recordings.store.holds(chosen),
                  !RecordingLibraryStore.file(chosen, isInside: FileUtilities.generatedAudioDirectory) else { return }
            Task {
                do {
                    let copy = try await recordings.keep(chosen)
                    if url.wrappedValue == chosen { url.wrappedValue = copy }
                } catch {
                    if url.wrappedValue == chosen { keepFailures[slot] = error.localizedDescription }
                }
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

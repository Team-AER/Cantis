import SwiftData
import SwiftUI

/// Library's heading, collection switch and tools. It sits above the list rather than in a row of it:
/// AppKit controls inside a table cell re-enter the cell's accessibility tree whenever SwiftUI updates
/// them, and with an accessibility client attached that re-entry can deadlock the view graph. As its
/// own view it also redraws only for what it shows, not for every change to the list.
struct LibraryMasthead: View {
    @Binding var confirmingDeleteAll: Bool
    @Binding var choosingRecordings: Bool
    let searchFocused: FocusState<Bool>.Binding

    @Environment(HistoryViewModel.self) private var viewModel
    @Environment(RecordingLibraryViewModel.self) private var recordings
    @Environment(\.modelContext) private var modelContext

    private var collection: LibraryCollection { viewModel.collection }

    var body: some View {
        StudioMasthead(lead: "Track", accent: "library.") {
            Text(collection == .takes
                 ? "Listen to your generated tracks, export them, or add them to a mix."
                 : "Audio you bring in. Play it, use it as a source in Compose, or add it to a mix.")
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            ViewThatFits(in: .horizontal) {
                HStack(spacing: 8) {
                    LibraryCollectionPicker()
                    tools
                }
                VStack(alignment: .leading, spacing: 8) {
                    LibraryCollectionPicker()
                    HStack(spacing: 8) { tools }
                }
            }
            if collection == .recordings && recordings.importing {
                HStack(spacing: 8) {
                    ProgressView().controlSize(.small)
                    Text("Importing recordings…").font(.callout).foregroundStyle(.secondary)
                }
                .accessibilityElement(children: .combine)
            } else if collection == .recordings, let notice = recordings.notice {
                Label(notice, systemImage: "checkmark.circle")
                    .font(.callout).foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
        } artwork: {
            StudioInstrument(page: .history)
        }
    }

    @ViewBuilder private var tools: some View {
        switch collection {
        case .takes:
            if !viewModel.tracks.isEmpty || !viewModel.query.isEmpty {
                searchField
                Menu("Library actions", systemImage: "ellipsis.circle") {
                    Button("Refresh") { viewModel.refresh(context: modelContext) }
                    Button("Delete all tracks…", role: .destructive) { confirmingDeleteAll = true }
                        .disabled(viewModel.tracks.isEmpty)
                }
                .fixedSize()
                .help("Library actions")
            }
        case .recordings:
            if !recordings.recordings.isEmpty || !viewModel.query.isEmpty {
                searchField
                Button("Import recording…", systemImage: "plus") { choosingRecordings = true }
                    .buttonStyle(.studioSecondary)
                    .fixedSize()
                    .help("Copy audio files into your recordings")
            }
        }
    }

    private var searchField: some View {
        let prompt = collection == .takes ? "Search takes" : "Search recordings"
        return HStack(spacing: 8) {
            Image(systemName: "magnifyingglass").foregroundStyle(.secondary).accessibilityHidden(true)
            TextField(prompt, text: Bindable(viewModel).query)
                .textFieldStyle(.plain)
                .accessibilityLabel(prompt)
                .focused(searchFocused)
            if !viewModel.query.isEmpty {
                Button("Clear search", systemImage: "xmark.circle.fill") { viewModel.query = "" }
                    .labelStyle(.iconOnly).buttonStyle(.plain)
            }
        }
        .padding(.horizontal, 9)
        .frame(minHeight: 28)
        .frame(minWidth: 150, idealWidth: 220, maxWidth: 275)
        .background(.white.opacity(0.055), in: .rect(cornerRadius: 6))
    }
}

/// Takes | Recordings, drawn in SwiftUI like Compose's Easy | Advanced switch rather than as an
/// AppKit segmented control.
private struct LibraryCollectionPicker: View {
    @Environment(HistoryViewModel.self) private var viewModel

    var body: some View {
        StudioSwitch(label: "Library collection",
                     options: LibraryCollection.allCases.map { .init(value: $0, title: $0.rawValue) },
                     selection: Bindable(viewModel).collection)
            .help("Show generated takes or the recordings you brought in")
    }
}

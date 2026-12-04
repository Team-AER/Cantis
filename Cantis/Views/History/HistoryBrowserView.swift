import SwiftData
import SwiftUI

struct HistoryBrowserView: View {
    let addToMix: (GeneratedTrack) -> Void
    @Environment(HistoryViewModel.self) private var viewModel
    @Environment(\.modelContext) private var modelContext
    @Environment(SidebarViewModel.self) private var sidebar
    @Environment(GenerationViewModel.self) private var draft
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var pendingDelete: GeneratedTrack?
    @State private var showDeleteAllConfirm = false
    @FocusState private var searchFocused: Bool

    var body: some View {
        List(selection: visibleSelection) {
            VStack(alignment: .leading, spacing: 24) {
                introduction
                Divider()
            }
            .padding(.top, 24)
            .padding(.bottom, 16)
            .selectionDisabled()
            .listRowInsets(EdgeInsets())
            .listRowSeparator(.hidden)
            .listRowBackground(Color.clear)

            if viewModel.tracks.isEmpty {
                Group {
                    if viewModel.query.isEmpty {
                        emptyLibrary
                    } else {
                        Text("No tracks match “\(viewModel.query)”.")
                            .foregroundStyle(.secondary)
                    }
                }
                .padding(.top, 8)
                .selectionDisabled()
                .listRowInsets(EdgeInsets())
                .listRowSeparator(.hidden)
                .listRowBackground(Color.clear)
            } else {
                ForEach(viewModel.tracks) { track in
                    HistoryItemView(track: track, selected: viewModel.selectedTrack?.id == track.id && sidebar.showPlayer)
                        .tag(track)
                        .onTapGesture { openInPlayer(track) }
                        .accessibilityAction(named: "Open in player") { openInPlayer(track) }
                        .contextMenu {
                            Button("Add to mix", systemImage: "slider.horizontal.3") { addToMix(track) }
                                .disabled(track.audioFilePath == nil)
                            Button(track.isFavorite ? "Remove Favorite" : "Favorite") {
                                viewModel.toggleFavorite(track, context: modelContext)
                            }
                            Divider()
                            Button("Delete", role: .destructive) { pendingDelete = track }
                        }
                        .swipeActions(edge: .trailing, allowsFullSwipe: false) {
                            Button(role: .destructive) { pendingDelete = track } label: {
                                Label("Delete", systemImage: "trash")
                            }
                        }
                        .listRowInsets(EdgeInsets())
                        .listRowSeparator(.visible, edges: .bottom)
                        .listRowSeparatorTint(StudioPalette.rule)
                        .listRowBackground(Color.clear)
                }
            }
        }
        .listStyle(.plain)
        .scrollContentBackground(.hidden)
        .contentMargins(.horizontal, 0, for: .scrollContent)
        .contentMargins(.bottom, 24, for: .scrollContent)
        .accessibilityLabel("Track library")
        .onDeleteCommand {
            if !searchFocused { pendingDelete = visibleSelection.wrappedValue }
        }
        // A plain macOS List adds 8 points around its rows even with zero row insets.
        .padding(.horizontal, -8)
        .studioPageWidth()
        .background(StudioPalette.backdrop)
        .onAppear {
            viewModel.refresh(context: modelContext)
        }
        .onChange(of: viewModel.query) { _, _ in
            viewModel.refresh(context: modelContext)
        }
        .confirmationDialog(
            pendingDelete.map { "Delete \($0.title)?" } ?? "",
            isPresented: Binding(
                get: { pendingDelete != nil },
                set: { if !$0 { pendingDelete = nil } }
            ),
            presenting: pendingDelete
        ) { track in
            Button("Delete", role: .destructive) {
                viewModel.delete(track, context: modelContext)
            }
            Button("Cancel", role: .cancel) { }
        } message: { _ in
            Text("This removes the track and its audio file. This cannot be undone.")
        }
        .confirmationDialog(
            "Delete all history?",
            isPresented: $showDeleteAllConfirm
        ) {
            Button("Delete All", role: .destructive) {
                viewModel.deleteAll(context: modelContext)
            }
            Button("Cancel", role: .cancel) { }
        } message: {
            Text("Removes every generated track and its audio file. This cannot be undone.")
        }
    }

    private var introduction: some View {
        StudioMasthead(lead: "Track", accent: "library.") {
            Text("Listen to your generated tracks, export them, or add them to a mix.")
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            if !viewModel.tracks.isEmpty || !viewModel.query.isEmpty {
                HStack(spacing: 8) {
                    searchField
                    Menu("Library actions", systemImage: "ellipsis.circle") {
                        Button("Refresh") { viewModel.refresh(context: modelContext) }
                        Button("Delete all tracks…", role: .destructive) { showDeleteAllConfirm = true }
                            .disabled(viewModel.tracks.isEmpty)
                    }
                    .fixedSize()
                    .help("Library actions")
                }
            }
        } artwork: {
            StudioInstrument(page: .history)
        }
    }

    private var searchField: some View {
        HStack(spacing: 8) {
            Image(systemName: "magnifyingglass").foregroundStyle(.secondary).accessibilityHidden(true)
            TextField("Search tracks", text: Bindable(viewModel).query)
                .textFieldStyle(.plain)
                .accessibilityLabel("Search tracks")
                .focused($searchFocused)
            if !viewModel.query.isEmpty {
                Button("Clear search", systemImage: "xmark.circle.fill") { viewModel.query = "" }
                    .labelStyle(.iconOnly).buttonStyle(.plain)
            }
        }
        .padding(.horizontal, 9)
        .frame(minHeight: 28)
        .frame(maxWidth: 275)
        .background(.white.opacity(0.055), in: .rect(cornerRadius: 6))
    }

    private var visibleSelection: Binding<GeneratedTrack?> {
        Binding {
            guard let selected = viewModel.selectedTrack else { return nil }
            return viewModel.tracks.first { $0.id == selected.id }
        } set: { track in
            // An absent row is a valid search result. Keep its player open.
            if let track { viewModel.selectedTrack = track }
        }
    }

    private func openInPlayer(_ track: GeneratedTrack) {
        viewModel.selectedTrack = track
        withAnimation(reduceMotion ? nil : .smooth(duration: 0.3)) { sidebar.showPlayer = true }
    }

    private var emptyLibrary: some View {
        StudioEmptyShelf(title: "Press your first take",
                         message: "Tracks you generate land here. Start from a jacket, or write your own brief.") {
            Button("Create first track", systemImage: "plus") { sidebar.open(.generate, in: draft) }
                .buttonStyle(.studioPrimary)
                .fixedSize()
        }
    }
}

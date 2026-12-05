import SwiftData
import SwiftUI

struct RecentListView: View {
    var didChoose: () -> Void = {}
    @Environment(HistoryViewModel.self) private var history
    @Environment(SidebarViewModel.self) private var sidebar
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Query(sort: \GeneratedTrack.createdAt, order: .reverse) private var tracks: [GeneratedTrack]

    var body: some View {
        Section("Recent tracks") {
            if tracks.isEmpty {
                Text("Your generated tracks appear here.").font(.callout).foregroundStyle(.secondary)
            } else {
                ForEach(tracks.prefix(6)) { track in
                    let selected = history.selectedTrack?.id == track.id && sidebar.showPlayer && (sidebar.selectedSection?.offersPlayer ?? true)
                    Button {
                        if sidebar.selectedSection?.offersPlayer == false { sidebar.selectedSection = .history }
                        didChoose()
                        history.collection = .takes
                        history.selectedTrack = track
                        withAnimation(reduceMotion ? nil : StudioMotion.layout) { sidebar.showPlayer = true }
                    } label: {
                        HStack(spacing: 9) {
                            RecordSleeve(name: track.title, tags: track.tags, lifted: selected, cover: track.coverURL)
                                .frame(width: 22, height: 22)
                            Text(track.title).lineLimit(1)
                                .font(.callout)
                                .foregroundStyle(selected ? .primary : .secondary)
                            Spacer(minLength: 0)
                        }
                        .padding(.vertical, 2)
                        .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .help(track.createdAt.formatted(date: .abbreviated, time: .shortened))
                    .accessibilityHint("Open in player.")
                    .accessibilityAddTraits(selected ? .isSelected : [])
                }
            }
        }
    }
}

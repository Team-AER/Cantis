import SwiftUI

struct HistoryItemView: View {
    let track: GeneratedTrack
    let selected: Bool
    @State private var hovered = false

    var body: some View {
        HStack(spacing: 14) {
            RecordSleeve(name: track.title, tags: track.tags, lifted: selected || hovered)
                .frame(width: 44, height: 44)
            VStack(alignment: .leading, spacing: 4) {
                HStack(spacing: 5) {
                    Text(track.title).font(.headline).lineLimit(1)
                    if track.isFavorite {
                        Image(systemName: "star.fill")
                            .font(.caption2).foregroundStyle(StudioPalette.pink)
                            .accessibilityLabel("Favorite")
                    }
                }
                if !track.prompt.isEmpty, track.prompt != track.title {
                    Text(track.prompt).font(.callout).foregroundStyle(.secondary).lineLimit(1)
                }
                if let sound = track.soundName {
                    Label([sound, track.soundVersionName].compactMap(\.self).joined(separator: " · "), systemImage: "opticaldisc")
                        .font(.caption).foregroundStyle(.secondary).lineLimit(1)
                }
                Text(track.createdAt.formatted(date: .abbreviated, time: .shortened))
                    .font(.caption).foregroundStyle(.secondary).lineLimit(1)
            }
            Spacer(minLength: 0)
            Text(Duration.seconds(track.duration).formatted(.time(pattern: .minuteSecond)))
                .font(.callout.monospacedDigit())
                .foregroundStyle(.secondary)
                .accessibilityLabel(Duration.seconds(track.duration).formatted(.units(allowed: [.minutes, .seconds])))
        }
        .padding(.vertical, 9)
        .contentShape(Rectangle())
        .onHover { hovered = $0 }
        .accessibilityElement(children: .combine)
    }
}

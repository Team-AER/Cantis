import SwiftUI

/// A take on Library's shelf: its sleeve, a two-line title and one caption line. The sleeve lifts under the pointer
/// and when chosen, the record peeks out for the chosen or playing take and turns while it plays.
struct HistoryItemView: View {
    let track: GeneratedTrack
    let selected: Bool
    let playing: Bool
    @State private var hovered = false
    #if DEBUG
    @Environment(\.studioDemoKey) private var demoKey
    #endif
    @Environment(\.studioDemoHovered) private var demoHovered
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        VStack(alignment: .leading, spacing: 9) {
            RecordSleeve(name: track.title, tags: track.tags, lifted: selected || hovered || playing, turning: playing,
                         cover: track.coverURL)
            VStack(alignment: .leading, spacing: 3) {
                Text(track.title)
                    .font(.headline)
                    .lineLimit(2)
                    .multilineTextAlignment(.leading)
                HStack(spacing: 4) {
                    if track.isFavorite {
                        Image(systemName: "star.fill")
                            .font(.system(size: 8, weight: .bold))
                            .foregroundStyle(StudioPalette.pink)
                    }
                    Text(caption).lineLimit(1).truncationMode(.tail)
                }
                .font(.caption)
                .foregroundStyle(.secondary)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .background { LibraryShelfSelection(selected: selected) }
        .contentShape(.rect)
        .onHover { hovered = $0 }
        #if DEBUG
        .onChange(of: hovered) { _, now in DemoMouse.noteHover(demoKey, now) }
        #endif
        .onAppear { if demoHovered { hovered = true } }
        .animation(reduceMotion ? nil : StudioMotion.hover, value: hovered)
        .animation(reduceMotion ? StudioMotion.reduced : StudioMotion.select, value: selected)
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(track.title)
        .accessibilityValue(accessibilityValue)
        .accessibilityAddTraits(selected ? [.isSelected, .isButton] : .isButton)
    }

    /// "0:15 · Dec 5", and the sound and version it used.
    private var caption: String {
        var parts = [Duration.seconds(track.duration).formatted(.time(pattern: .minuteSecond)),
                     track.createdAt.formatted(.dateTime.month(.abbreviated).day())]
        if let sound = track.soundName {
            parts.append([sound, track.soundVersionName].compactMap(\.self).joined(separator: " "))
        }
        return parts.joined(separator: " · ")
    }

    private var accessibilityValue: String {
        var parts = [Duration.seconds(track.duration).formatted(.units(allowed: [.minutes, .seconds])),
                     track.createdAt.formatted(date: .abbreviated, time: .shortened)]
        if let sound = track.soundName {
            parts.append([sound, track.soundVersionName].compactMap(\.self).joined(separator: " "))
        }
        if track.isFavorite { parts.append("Favorite") }
        if playing { parts.append("Playing") }
        return parts.joined(separator: ", ")
    }
}

/// The chosen cell on a Library shelf: a cobalt wash with an ink edge, drawn just outside the cell so choosing
/// never moves the shelf.
struct LibraryShelfSelection: View {
    let selected: Bool

    var body: some View {
        RoundedRectangle(cornerRadius: 10)
            .fill(StudioPalette.cobalt.opacity(0.14))
            .overlay { RoundedRectangle(cornerRadius: 10).strokeBorder(StudioPalette.ink, lineWidth: 1) }
            .padding(-8)
            .opacity(selected ? 1 : 0)
            .allowsHitTesting(false)
    }
}

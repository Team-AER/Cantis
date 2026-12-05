import SwiftUI

/// An empty Takes collection laid out as the real grid: the starter jackets at low ink, then a
/// dashed slot for a new brief. The first take prints where the musician is already looking.
struct MobileLibraryEmptyTakes: View {
    let starters: [MobileNamedPreset]
    /// The populated grid's columns, so the first take prints at the same size as the ghosts.
    let columns: [GridItem]
    let startersEnabled: Bool
    let choose: (MobileNamedPreset) -> Void
    let compose: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 18) {
            MobileLibraryEmptyHeading(title: "Press your first take",
                                      detail: "Tap a starter jacket to write its brief in Compose, or start your own.")
            LazyVGrid(columns: columns, alignment: .leading, spacing: 20) {
                ForEach(starters.prefix(3)) { preset in
                    Button { choose(preset) } label: {
                        MobileLibraryGhostSlot(title: preset.name,
                                               detail: "\(preset.composition.duration.rawValue)s") {
                            RecordSleeve(name: preset.name, tags: preset.composition.tags)
                                .opacity(0.42)
                                .saturation(0.7)
                        }
                    }
                    .buttonStyle(.plain)
                    .hoverEffect(.lift)
                    .disabled(!startersEnabled)
                    .accessibilityLabel("\(preset.name), \(preset.composition.duration.rawValue) seconds")
                    .accessibilityHint("Writes this starter brief in Compose")
                }
                Button(action: compose) {
                    MobileLibraryGhostSlot(title: "Your own brief", detail: "Compose", dashed: true) {
                        Image(systemName: "plus")
                            .font(.title.weight(.light))
                            .foregroundStyle(StudioPalette.ink)
                            .frame(maxWidth: .infinity, maxHeight: .infinity)
                            .aspectRatio(1, contentMode: .fit)
                    }
                }
                .buttonStyle(.plain)
                .hoverEffect(.lift)
                .accessibilityLabel("Your own brief")
                .accessibilityHint("Opens Compose")
                .accessibilityIdentifier("library-empty-compose")
            }
        }
        .padding(.vertical, 18)
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}

/// An empty Recordings list: the import action first, then faded rows showing where
/// recordings will appear.
struct MobileLibraryEmptyRecordings: View {
    let canImport: Bool
    let importRecording: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 18) {
            MobileLibraryEmptyHeading(title: "Bring in your first recording",
                                      detail: "Import audio from Files to listen, use as a reference in Compose, or add to Mix.")
            Button(action: importRecording) {
                Label("Import recording", systemImage: "plus")
            }
            .buttonStyle(MobileStudioButtonStyle(.primary))
            .disabled(!canImport)
            VStack(spacing: 0) {
                ForEach(0..<3, id: \.self) { index in
                    HStack(spacing: 12) {
                        MobileSleeveWaveform(peaks: Self.ghostPeaks(index), progress: nil)
                            .frame(width: 66, height: 66)
                            .opacity(0.3)
                        VStack(alignment: .leading, spacing: 7) {
                            Capsule().fill(.white.opacity(0.12)).frame(width: 120 - CGFloat(index) * 18, height: 10)
                            Capsule().fill(.white.opacity(0.07)).frame(width: 54, height: 8)
                        }
                        Spacer()
                    }
                    .padding(10)
                    .overlay(alignment: .bottom) { Divider().overlay(StudioPalette.rule) }
                }
            }
            .opacity(0.8)
            .accessibilityHidden(true)
        }
        .padding(.vertical, 18)
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private static func ghostPeaks(_ seed: Int) -> [Float] {
        (0..<MobileSleeveWaveforms.bins).map { index in
            let phase = Float(index + seed * 7)
            return 0.25 + 0.6 * abs(sin(phase * 0.43) * cos(phase * 0.17))
        }
    }
}

struct MobileLibraryEmptyHeading: View {
    let title: String
    let detail: String

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(title)
                .font(.system(.title, design: .serif).italic())
                .accessibilityAddTraits(.isHeader)
            Text(detail)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
    }
}

/// A sleeve-sized slot with a dashed outline and a caption, matching a take in the grid.
private struct MobileLibraryGhostSlot<Art: View>: View {
    let title: String
    let detail: String
    var dashed = false
    @ViewBuilder let art: Art

    var body: some View {
        // Same geometry as MobileLibraryTakeRow: a full-width square sleeve, then the caption.
        VStack(alignment: .leading, spacing: 7) {
            art
                .aspectRatio(1, contentMode: .fit)
                .frame(maxWidth: .infinity)
                .overlay {
                    if dashed {
                        RoundedRectangle(cornerRadius: 8)
                            .strokeBorder(StudioPalette.ink.opacity(0.55), style: StrokeStyle(lineWidth: 1, dash: [5, 4]))
                    }
                }
            Text(title).font(.headline).lineLimit(2)
            Text(detail).font(.caption.monospacedDigit()).foregroundStyle(.secondary)
        }
        .padding(6)
        .frame(maxWidth: .infinity, alignment: .leading)
        .contentShape(Rectangle())
    }
}

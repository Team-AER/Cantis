import SwiftUI
import UniformTypeIdentifiers

struct AudioDropZone: View {
    @Binding var selectedFileURL: URL?
    let title: String
    let chooseFile: () -> Void
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var targeted = false

    var body: some View {
        Button(action: chooseFile) {
            HStack(spacing: 12) {
                Image(systemName: targeted ? "arrow.down" : "waveform")
                    .font(.title3)
                    .frame(width: 34, height: 34)
                    .foregroundStyle(StudioPalette.ink)
                    .background(StudioPalette.cobalt.opacity(0.12), in: .rect(cornerRadius: 7))
                VStack(alignment: .leading, spacing: 3) {
                    Text(targeted ? "Drop to import" : "Choose a clip…").font(.callout.weight(.medium))
                    Text("or drop an audio file here").font(.caption).foregroundStyle(.secondary)
                }
                Spacer()
                Image(systemName: "folder").foregroundStyle(.secondary)
            }
            .padding(12)
            .contentShape(.rect)
        }
        .buttonStyle(.plain)
        .background(targeted ? StudioPalette.cobalt.opacity(0.13) : StudioPalette.panel, in: .rect(cornerRadius: 9))
        .overlay {
            RoundedRectangle(cornerRadius: 9).strokeBorder(targeted ? StudioPalette.ink : StudioPalette.rule, lineWidth: 1)
                .allowsHitTesting(false)
        }
        .accessibilityLabel("Choose \(title.lowercased())")
        .help("Choose an audio file or drag one here from Finder")
        .onDrop(of: AudioDropDelegate.types, delegate: drop)
        .studioDemoDropTarget("compose-" + title.lowercased(), drop)
    }

    private var drop: AudioDropDelegate {
        AudioDropDelegate(targeted: { inside in
            withAnimation(reduceMotion ? nil : StudioMotion.hover) { targeted = inside }
        }) { audio, _ in selectedFileURL = audio[0] }
    }
}

import SwiftUI

/// The private recording copies a sound learns from, with their roles and passages.
struct SoundRecordingsList: View {
    struct Notice {
        let added: Int
        let skipped: [String]
    }

    let project: SoundProject
    let locked: Bool
    let working: Bool
    let notice: Notice?
    let dismissNotice: () -> Void
    let choose: () -> Void
    let importRecordings: ([URL]) -> Void
    let listen: (SoundSourceClip) -> Void
    let edit: (SoundSourceClip) -> Void
    let remove: (SoundSourceClip) -> Void

    @State private var dropTargeted = false

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Text("Recordings").font(.title3.weight(.semibold)).accessibilityAddTraits(.isHeader)
                Spacer()
                if working { ProgressView().controlSize(.small).accessibilityLabel("Updating recordings") }
                if !project.clips.isEmpty {
                    Button("Add clips…", systemImage: "plus") { choose() }.disabled(locked)
                }
            }
            if let notice {
                VStack(alignment: .leading, spacing: 4) {
                    HStack {
                        Label("\(notice.added) added · \(notice.skipped.count) skipped", systemImage: "info.circle")
                            .font(.callout.weight(.medium))
                        Spacer()
                        Button("Dismiss import details", systemImage: "xmark") { dismissNotice() }
                            .labelStyle(.iconOnly).buttonStyle(.borderless)
                    }
                    ForEach(Array(notice.skipped.enumerated()), id: \.offset) { _, message in
                        Text(message).font(.caption).foregroundStyle(.secondary).textSelection(.enabled)
                    }
                }.padding(10).background(StudioPalette.panel, in: .rect(cornerRadius: 7))
            }
            if project.clips.isEmpty {
                Button { choose() } label: {
                    HStack(spacing: 14) {
                        Image(systemName: "waveform.badge.plus").font(.title2).foregroundStyle(StudioPalette.ink)
                        VStack(alignment: .leading, spacing: 4) {
                            Text("Add clips…").font(.headline)
                            Text("Drop audio files here or choose recordings with a sound you want to teach Cantis.")
                                .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                        }
                        Spacer()
                    }.padding(16).contentShape(.rect)
                }
                .buttonStyle(.plain).disabled(locked)
                .background(StudioPalette.panel, in: .rect(cornerRadius: 9))
                .accessibilityLabel("Add clips…")
                Text("Cantis keeps a private copy on this Mac.").font(.caption).foregroundStyle(.secondary)
            } else {
                Text("Select a recording to describe its sound, choose a passage, or set it aside for comparison.")
                    .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                ForEach(project.clips) { clip in
                    HStack(spacing: 10) {
                        Button("Listen", systemImage: "play.circle") { listen(clip) }
                            .labelStyle(.iconOnly).font(.title3).buttonStyle(.plain).help("Listen to the full recording")
                            .accessibilityLabel("Listen to \(clip.originalName)")
                        Button { edit(clip) } label: {
                            HStack {
                                VStack(alignment: .leading, spacing: 3) {
                                    Text(clip.originalName).font(.callout.weight(.medium)).lineLimit(1).truncationMode(.middle)
                                    Text(clip.caption.isEmpty ? "Add a description…" : clip.caption).font(.caption).foregroundStyle(.secondary).lineLimit(2)
                                    Text(clip.usageSummary).font(.caption.monospacedDigit()).foregroundStyle(.secondary)
                                }
                                Spacer(minLength: 0)
                                Image(systemName: "pencil").foregroundStyle(.secondary)
                            }.contentShape(.rect)
                        }.buttonStyle(.plain).disabled(locked)
                        .accessibilityLabel("Edit \(clip.originalName)").accessibilityValue(clip.usageSummary)
                        Menu {
                            Button("Remove from sound…", role: .destructive) { remove(clip) }
                        } label: { Image(systemName: "ellipsis.circle") }
                        .menuStyle(.borderlessButton).fixedSize().disabled(locked)
                        .accessibilityLabel("More actions for \(clip.originalName)")
                    }
                    Divider()
                }
            }
        }
        .overlay { if dropTargeted && !locked { RoundedRectangle(cornerRadius: 9).strokeBorder(StudioPalette.ink, lineWidth: 2).allowsHitTesting(false) } }
        .dropDestination(for: URL.self) { urls, _ in
            guard !locked, !urls.isEmpty, urls.allSatisfy(\.isFileURL) else { return false }
            importRecordings(urls)
            return true
        } isTargeted: { dropTargeted = $0 }
    }
}

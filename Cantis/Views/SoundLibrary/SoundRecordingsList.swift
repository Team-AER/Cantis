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
    /// Fetch a recording that's in iCloud and not on this Mac, or try a failed transfer again.
    var download: (SoundSourceClip) -> Void = { _ in }

    @Environment(SoundSync.self) private var sync: SoundSync?
    @State private var dropTargeted = false

    private var syncing: Bool { sync?.isEnabled == true && sync?.soundState(project.id).keepOnThisDevice == false }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                StudioSectionTitle("Recordings")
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
                Text(syncing ? "Cantis keeps a private copy on this Mac and in your iCloud, so any Mac can tune the sound further."
                             : "Cantis keeps a private copy on this Mac.")
                    .font(.caption).foregroundStyle(.secondary)
            } else {
                Text(syncing
                     ? "Select a recording to describe its sound, choose a passage, or set it aside for comparison. Recordings travel with the sound, so any Mac can tune it further."
                     : "Select a recording to describe its sound, choose a passage, or set it aside for comparison.")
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
                                    HStack(spacing: 6) {
                                        Text(clip.usageSummary).font(.caption.monospacedDigit()).foregroundStyle(.secondary)
                                        if sync?.badge(for: clip.id) == .inCloud {
                                            Image(systemName: "icloud").font(.caption2).foregroundStyle(.tertiary)
                                                .help("In iCloud").accessibilityLabel("In iCloud")
                                        }
                                    }
                                    if let badge = sync?.badge(for: clip.id), badge != .inCloud, badge != .onlyHere {
                                        SoundCloudLabel(badge: badge, download: badge.canDownload ? { download(clip) } : nil)
                                    }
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
        // Library's takes and recordings arrive through the same delegate as files from Finder.
        .onDrop(of: AudioDropDelegate.types, delegate: AudioDropDelegate(enabled: !locked, targeted: { dropTargeted = $0 }) { audio, _ in
            importRecordings(audio)
        })
    }
}

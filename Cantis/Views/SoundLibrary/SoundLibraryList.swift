import SwiftUI

/// The Sounds page before a sound is open: the masthead and one row per sound, each showing the
/// pressing it would use.
struct SoundLibraryList: View {
    let projects: [SoundProject]
    let store: SoundLibraryStore
    let create: () -> Void
    let open: (SoundProject) -> Void

    @Environment(SoundTrainingService.self) private var training

    var body: some View {
        StudioMasthead(lead: "Sound", accent: "library.") {
            Text("Build a personal sound from your recordings and use it in a music draft.")
                .foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            if !projects.isEmpty { createSound }
        } artwork: {
            StudioInstrument(page: .library)
        }
        Divider()
        if projects.isEmpty {
            StudioEmptyShelf(title: "Make your first sound",
                             message: "Teach Cantis your playing from a few recordings. Until then, start a track from a jacket.") {
                createSound
            }
        } else {
            Text("Your sounds").font(.headline)
            ForEach(projects) { project in
                Button { open(project) } label: {
                    HStack(spacing: 14) {
                        Group {
                            if let version = project.activeVersion {
                                SoundVersionSleeve(soundName: project.name, number: version.number, active: true)
                            } else {
                                RecordSleeve(name: project.name, tags: [])
                            }
                        }
                        .frame(width: 44 * SoundVersionSleeve.aspect, height: 44, alignment: .leading)
                        VStack(alignment: .leading, spacing: 3) {
                            Text(project.name).font(.headline).lineLimit(2)
                            Text("^[\(project.clips.count) recording](inflect: true) · \(status(project))")
                                .font(.caption).foregroundStyle(.secondary)
                        }
                        Spacer()
                        if training.isBusy && training.activeProjectID == project.id { ProgressView().controlSize(.small) }
                        Image(systemName: "chevron.right").foregroundStyle(.secondary)
                    }.contentShape(Rectangle())
                }.buttonStyle(.plain)
                Divider()
            }
        }
    }

    private var createSound: some View {
        Button("Create a sound", systemImage: "plus") { create() }
            .buttonStyle(.studioPrimary)
            .fixedSize()
    }

    private func status(_ project: SoundProject) -> String {
        if training.isBusy && training.activeProjectID == project.id { return "Training" }
        if SoundTrainingRun.resumeInfo(in: store.adapterDirectory(project.id)) != nil { return "Paused" }
        guard let active = project.activeVersion else { return "Draft" }
        return project.versions.count == 1 ? "Ready to use" : "\(project.versions.count) versions · \(active.name)"
    }
}

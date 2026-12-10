import SwiftUI

/// The Sounds page before a sound is open: the masthead, one row per sound showing the pressing it would use, the
/// models it's tuned for and where it stands with iCloud, and the iCloud switch beside them.
struct SoundLibraryList: View {
    let projects: [SoundProject]
    let store: SoundLibraryStore
    let create: () -> Void
    let open: (SoundProject) -> Void

    @Environment(SoundTrainingService.self) private var training
    @Environment(SoundSync.self) private var sync: SoundSync?
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var width: CGFloat = 0

    /// Wide pages set the iCloud card beside the sounds; narrow ones put it beneath them.
    private var wide: Bool { width >= 760 }
    private static let cardWidth: CGFloat = 290

    var body: some View {
        StudioMasthead(lead: "Sound", accent: "library.") {
            Text("Build a personal sound from your recordings, tune it for any model and use it in a music draft.")
                .foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            if !projects.isEmpty { createSound }
        } artwork: {
            StudioInstrument(page: .library)
        }
        Divider()
        if let sync, let arrival = sync.arrivals.first(where: { item in projects.contains { $0.id == item.sound } }),
           let project = projects.first(where: { $0.id == arrival.sound }) {
            arrivalNotice(arrival, in: project, sync: sync)
                .transition(reduceMotion ? .opacity : .opacity.combined(with: .move(edge: .top)))
        }
        Group {
            if wide {
                HStack(alignment: .top, spacing: 28) {
                    shelf.frame(maxWidth: .infinity, alignment: .leading)
                    if let sync { SoundCloudCard(sync: sync).frame(width: Self.cardWidth) }
                }
            } else {
                VStack(alignment: .leading, spacing: 20) {
                    shelf
                    if let sync { SoundCloudCard(sync: sync) }
                }
            }
        }
        .onGeometryChange(for: CGFloat.self) { $0.size.width } action: { width = $0 }
        .animation(reduceMotion ? StudioMotion.reduced : StudioMotion.layout, value: sync?.arrivals.map(\.id))
    }

    @ViewBuilder private var shelf: some View {
        if projects.isEmpty {
            StudioEmptyShelf(title: "Make your first sound",
                             message: "Train a sound from a few of your recordings, then use it in Compose.") {
                createSound
            }
        } else {
            VStack(alignment: .leading, spacing: 0) {
                Text("Your sounds").font(.headline).padding(.bottom, 10)
                Divider()
                ForEach(projects) { project in
                    row(project)
                    Divider()
                }
            }
        }
    }

    private func row(_ project: SoundProject) -> some View {
        let cloud = sync?.summary(of: project)
        let fresh = sync?.arrivals.contains { $0.sound == project.id } == true
        return Button { open(project) } label: {
            HStack(spacing: 14) {
                Group {
                    if let version = project.activeVersion {
                        SoundVersionSleeve(soundName: project.name, number: version.number, active: true, turning: fresh)
                    } else {
                        RecordSleeve(name: project.name, tags: [])
                    }
                }
                .frame(width: 44 * SoundVersionSleeve.aspect, height: 44, alignment: .leading)
                VStack(alignment: .leading, spacing: 3) {
                    Text(project.name).font(.system(.title3, design: .serif).italic()).lineLimit(2)
                    Text(status(project, cloud: cloud))
                        .font(.caption).foregroundStyle(.secondary).lineLimit(2)
                        .contentTransition(.opacity)
                }
                Spacer(minLength: 8)
                if training.isBusy && training.activeProjectID == project.id {
                    ProgressView().controlSize(.small)
                } else if let badge = cloud?.badge, badge != .onlyHere {
                    SoundCloudGlyph(badge: badge)
                        .help(badge.title)
                }
                Image(systemName: "chevron.right").foregroundStyle(.secondary)
            }
            .padding(.vertical, 10).padding(.horizontal, 8)
            .background(RoundedRectangle(cornerRadius: 8).fill(StudioPalette.ink.opacity(fresh ? 0.12 : 0)))
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityLabel(project.name)
        .accessibilityValue(status(project, cloud: cloud))
    }

    private var createSound: some View {
        Button("Create a sound", systemImage: "plus") { create() }
            .buttonStyle(.studioPrimary)
            .fixedSize()
    }

    /// "6 recordings · 3 versions · tuned for Detailed and Fast · sending 1".
    private func status(_ project: SoundProject, cloud: SoundCloudSummary?) -> String {
        var parts = [project.clips.count == 1 ? "1 recording" : "\(project.clips.count) recordings"]
        if training.isBusy && training.activeProjectID == project.id {
            parts.append(training.trainingModel.map { "tuning for \($0.plainName)" } ?? "tuning")
        } else if SoundTrainingRun.resumeInfo(in: store.adapterDirectory(project.id)) != nil {
            parts.append("paused")
        } else if let models = project.tunedModelNames {
            parts.append(project.versions.count == 1 ? "1 version" : "\(project.versions.count) versions")
            parts.append("tuned for \(models)")
        } else {
            parts.append("not tuned yet")
        }
        if let note = cloud?.note { parts.append(note) }
        return parts.joined(separator: " · ")
    }

    /// A version from another device, named, with the way to it.
    private func arrivalNotice(_ arrival: SoundSyncArrival, in project: SoundProject, sync: SoundSync) -> some View {
        HStack(spacing: 14) {
            SoundVersionSleeve(soundName: project.name, number: project.version(arrival.id)?.number ?? 0, active: true, turning: true)
                .frame(width: 36 * SoundVersionSleeve.aspect, height: 36, alignment: .leading)
            VStack(alignment: .leading, spacing: 2) {
                Text("Arrived from another device").font(.callout.weight(.semibold))
                Text("\(project.name), \(arrival.name)").font(.callout).foregroundStyle(.secondary).lineLimit(1)
            }
            Spacer(minLength: 8)
            Button("Open") { open(project) }.buttonStyle(.studioSecondary)
            Button("Dismiss", systemImage: "xmark") {
                for item in sync.arrivals where item.sound == project.id { sync.consumeArrival(item.id) }
            }
            .labelStyle(.iconOnly).buttonStyle(.borderless)
        }
        .padding(12)
        .background(StudioPalette.ink.opacity(0.1), in: .rect(cornerRadius: 12))
        .overlay { RoundedRectangle(cornerRadius: 12).strokeBorder(StudioPalette.ink.opacity(0.45)) }
        .accessibilityElement(children: .contain)
    }
}

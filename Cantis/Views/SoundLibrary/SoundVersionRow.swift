import SwiftUI

/// What a version row can ask the sound page to do.
struct SoundVersionActions {
    var use: (SoundVersion) -> Void
    var makeActive: (SoundVersion) -> Void
    var compare: (SoundVersion) -> Void
    var edit: (SoundVersion, SoundVersionEditSheet.Focus) -> Void
    var export: (SoundVersion) -> Void
    var importVersion: () -> Void
    var delete: (SoundVersion) -> Void
    var continueFrom: (SoundVersion) -> Void
    var reveal: (SoundVersion) -> Void
}

/// One pressing on the shelf. Easy studio shows its name, date, length of training and the Use
/// action; Advanced adds the learning rate, the loss curve, the note and the file actions.
struct SoundVersionRow: View {
    let soundName: String
    let version: SoundVersion
    let parentName: String?
    let isActive: Bool
    let inDraft: Bool
    /// The loss scale every row of this sound shares.
    let lossRange: ClosedRange<Double>?
    let canListen: Bool
    let editable: Bool
    let arrival: SoundShelfArrival
    let marks: Namespace.ID
    let actions: SoundVersionActions
    let requestDelete: () -> Void

    @Environment(SettingsViewModel.self) private var settings
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var hovered = false

    static let sleeveHeight: CGFloat = 58

    var body: some View {
        let advanced = settings.advancedStudio
        HStack(alignment: .center, spacing: 14) {
            sleeve
            VStack(alignment: .leading, spacing: 3) {
                HStack(spacing: 8) {
                    Text(version.name).font(.headline).lineLimit(1).truncationMode(.tail)
                    if isActive {
                        VersionMark(title: "Active", systemImage: "smallcircle.filled.circle", tint: StudioPalette.ink)
                            .shelfMark("active", in: marks, travels: !reduceMotion)
                    }
                    if inDraft {
                        VersionMark(title: "In draft", systemImage: "waveform", tint: StudioPalette.pink)
                            .shelfMark("draft", in: marks, travels: !reduceMotion)
                    }
                }
                Text(details(advanced: advanced)).font(.caption).foregroundStyle(.secondary).lineLimit(1)
                if advanced, !version.note.isEmpty {
                    Text(version.note).font(.caption).italic().foregroundStyle(.secondary).lineLimit(2)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            if advanced, version.lossCurve.count > 1 {
                VStack(alignment: .trailing, spacing: 2) {
                    LossSparkline(values: version.lossCurve, range: lossRange).frame(width: 72, height: 20)
                    if let loss = version.finalLoss {
                        Text("loss \(loss, format: .number.precision(.fractionLength(3)))")
                            .font(.caption2.monospacedDigit()).foregroundStyle(.secondary)
                            .accessibilityHidden(true)
                    }
                }
                .help(LossSparkline.help)
            }
            if !inDraft {
                Button("Use in draft", systemImage: "waveform") { actions.use(version) }
                    .buttonStyle(.studioSecondary)
                    .disabled(!canListen)
                    .accessibilityLabel("Use \(version.name) in draft")
            }
            Menu { menu(advanced: advanced) } label: {
                Image(systemName: "ellipsis.circle").font(.title3)
            }
            .menuStyle(.borderlessButton).menuIndicator(.hidden).fixedSize()
            .accessibilityLabel("Actions for \(version.name)")
            .help("Version actions")
        }
        .padding(.vertical, 9).padding(.horizontal, 10)
        .background {
            RoundedRectangle(cornerRadius: 8)
                .fill(StudioPalette.ink.opacity(arrival.isFresh(version.id) ? 0.13 : 0))
        }
        .contentShape(.rect)
        .onHover { hovered = $0 }
        .contextMenu { menu(advanced: advanced) }
        .accessibilityElement(children: .contain)
        .accessibilityLabel(accessibilityTitle)
        .accessibilityAction(named: "Use in draft") { if canListen { actions.use(version) } }
        .accessibilityAction(named: "Rename") { if editable { actions.edit(version, .name) } }
    }

    /// The sleeve, or the empty slot it is flying into.
    private var sleeve: some View {
        ZStack(alignment: .leading) {
            if arrival.awaitsSleeve(version.id) {
                RoundedRectangle(cornerRadius: 3)
                    .strokeBorder(StudioPalette.rule, style: StrokeStyle(lineWidth: 1, dash: [3, 3]))
                    .background(RoundedRectangle(cornerRadius: 3).fill(.white.opacity(0.02)))
                    .frame(width: Self.sleeveHeight, height: Self.sleeveHeight)
            } else {
                SoundVersionSleeve(soundName: soundName, number: version.number, active: isActive,
                                   hovered: hovered, turning: inDraft)
            }
        }
        .frame(width: Self.sleeveHeight * SoundVersionSleeve.aspect, height: Self.sleeveHeight, alignment: .leading)
        .onGeometryChange(for: CGRect.self) { $0.frame(in: .named(SoundShelfArrival.space)) } action: { frame in
            if arrival.isArriving(version.id) { arrival.destination = frame }
        }
    }

    private func details(advanced: Bool) -> String {
        var parts = [version.createdAt.formatted(date: .abbreviated, time: .omitted)]
        parts.append(version.steps > 0 ? "\(version.steps.formatted()) \(version.steps == 1 ? "update" : "updates")" : "Imported")
        if advanced {
            if version.steps > 0 { parts.append("\(SoundTrainingRecipe.rateName(version.learningRate).lowercased()) rate") }
            if let parentName { parts.append("from \(parentName)") }
            if version.origin == .imported, version.steps > 0 { parts.append("Imported") }
        }
        return parts.joined(separator: " · ")
    }

    private var accessibilityTitle: String {
        var parts = [version.name]
        if isActive { parts.append("active") }
        if inDraft { parts.append("in draft") }
        parts.append(details(advanced: settings.advancedStudio))
        if settings.advancedStudio, version.lossCurve.count > 1 { parts.append("loss " + LossSparkline.summary(version.lossCurve).lowercased()) }
        return parts.joined(separator: ", ")
    }

    @ViewBuilder private func menu(advanced: Bool) -> some View {
        Button(inDraft ? "In draft" : "Use in draft", systemImage: "waveform") { actions.use(version) }
            .disabled(!canListen || inDraft)
        Button("Compare…", systemImage: "headphones") { actions.compare(version) }
            .disabled(!canListen)
        if advanced {
            Button("Make active", systemImage: "smallcircle.filled.circle") { actions.makeActive(version) }
                .disabled(isActive || !editable)
            Button("Continue training from here", systemImage: "arrow.trianglehead.branch") { actions.continueFrom(version) }
                .disabled(!editable)
        }
        Divider()
        Button("Rename…", systemImage: "pencil") { actions.edit(version, .name) }.disabled(!editable)
        if advanced {
            Button(version.note.isEmpty ? "Add note…" : "Edit note…", systemImage: "note.text") { actions.edit(version, .note) }
                .disabled(!editable)
            Button("Details…", systemImage: "info.circle") { actions.edit(version, .details) }
            Divider()
            Button("Export…", systemImage: "square.and.arrow.up") { actions.export(version) }
            Button("Show in Finder", systemImage: "folder") { actions.reveal(version) }
        }
        Divider()
        Button("Delete version…", systemImage: "trash", role: .destructive) { requestDelete() }
            .disabled(!editable)
    }
}

/// A small capsule that names a row's role. Matched geometry carries it from row to row.
private struct VersionMark: View {
    let title: String
    let systemImage: String
    let tint: Color

    var body: some View {
        Label(title, systemImage: systemImage)
            .labelStyle(.titleAndIcon)
            .font(.caption.weight(.semibold))
            .foregroundStyle(tint)
            .padding(.horizontal, 7).padding(.vertical, 2)
            .background(Capsule().fill(tint.opacity(0.14)))
            .overlay { Capsule().strokeBorder(tint.opacity(0.45), lineWidth: 0.7) }
            .fixedSize()
            .accessibilityHidden(true)
    }
}

private extension View {
    /// Travel between rows with matched geometry, or cross-fade in place with Reduce Motion.
    @ViewBuilder
    func shelfMark(_ id: String, in namespace: Namespace.ID, travels: Bool) -> some View {
        if travels {
            matchedGeometryEffect(id: id, in: namespace)
        } else {
            transition(.opacity)
        }
    }
}

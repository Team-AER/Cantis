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
    /// Fetch a version that's in iCloud and not on this Mac, or try a failed transfer again.
    var download: (SoundVersion) -> Void = { _ in }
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
    /// Shows the model beside the version when the sound is tuned for more than one, and names "Make active" by it.
    var showsModel = true
    var multipleModels = false
    /// Where the version's file stands with iCloud, while sync is on.
    var cloud: SoundCloudBadge? = nil
    /// The version just came from another device: its record slides out of the jacket and the row is lit.
    var arrived = false

    @Environment(SettingsViewModel.self) private var settings
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var hovered = false
    /// How far the record still sits inside the jacket, in jacket widths, as an arrival pulls it out.
    @State private var tucked: CGFloat = 0
    #if DEBUG
    @Environment(\.studioDemoKey) private var demoKey
    #endif
    @Environment(\.studioDemoHovered) private var demoHovered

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
                            .shelfMark("active-\(version.modelName)", in: marks, travels: !reduceMotion)
                    }
                    if inDraft {
                        VersionMark(title: "In draft", systemImage: "waveform", tint: StudioPalette.pink)
                            .shelfMark("draft", in: marks, travels: !reduceMotion)
                    }
                }
                detailLine(advanced: advanced)
                if version.isForUnknownModel {
                    // A newer Cantis tuned it for a model this one doesn't have: it stays, syncs and can be exported.
                    Text("Made for a model this version of Cantis doesn’t know. Update Cantis to use it.")
                        .font(.caption).foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
                if arrived {
                    Text("Arrived from another device just now").font(.caption).foregroundStyle(StudioPalette.ink)
                        .transition(.opacity)
                } else if let cloud, cloud != .inCloud, cloud != .onlyHere {
                    // Settled files say so with a small cloud on the line above; files on the move get their own line.
                    SoundCloudLabel(badge: cloud, download: downloadAction(cloud))
                }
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
            if !inDraft, !version.isForUnknownModel {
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
                .fill(StudioPalette.ink.opacity(arrival.isFresh(version.id) || arrived ? 0.13 : 0))
        }
        .animation(reduceMotion ? StudioMotion.reduced : StudioMotion.settle, value: arrived)
        .onChange(of: arrived, initial: true) { _, now in
            guard now, !reduceMotion else { return }
            // The record starts inside the jacket and is drawn out, as a new pressing comes off the post.
            tucked = -0.62
            withAnimation(StudioMotion.recordOut.delay(0.15)) { tucked = 0 }
        }
        .contentShape(.rect)
        .onHover { hovered = $0 }
        #if DEBUG
        .onChange(of: hovered) { _, now in DemoMouse.noteHover(demoKey, now) }
        #endif
        .onAppear { if demoHovered { hovered = true } }
        .contextMenu { menu(advanced: advanced) }
        .accessibilityElement(children: .contain)
        .accessibilityLabel(accessibilityTitle)
        .accessibilityAction(named: "Use in draft") { if canListen, !version.isForUnknownModel { actions.use(version) } }
        .accessibilityAction(named: "Rename") { if editable { actions.edit(version, .name) } }
    }

    /// The sleeve, or the empty slot it is flying into.
    private var sleeve: some View {
        ZStack(alignment: .leading) {
            if arrival.awaitsSleeve(version.id) {
                RoundedRectangle(cornerRadius: 3)
                    .strokeBorder(StudioPalette.rule, style: StrokeStyle(lineWidth: 1, dash: [3, 3]))
                    .background(RoundedRectangle(cornerRadius: 3).fill(StudioPalette.panel))
                    .frame(width: Self.sleeveHeight, height: Self.sleeveHeight)
            } else {
                SoundVersionSleeve(soundName: soundName, number: version.number, active: isActive,
                                   hovered: hovered, turning: inDraft || arrived,
                                   recordCentre: tucked == 0 ? nil : (isActive ? SoundVersionSleeve.activeCentre : SoundVersionSleeve.restingCentre) + tucked)
            }
        }
        .frame(width: Self.sleeveHeight * SoundVersionSleeve.aspect, height: Self.sleeveHeight, alignment: .leading)
        .onGeometryChange(for: CGRect.self) { $0.frame(in: .named(SoundShelfArrival.space)) } action: { frame in
            if arrival.isArriving(version.id) { arrival.destination = frame }
        }
    }

    private func downloadAction(_ badge: SoundCloudBadge) -> (() -> Void)? {
        switch badge {
        case _ where badge.canDownload: { actions.download(version) }
        default: nil
        }
    }

    /// The model in the primary ink, then the date and training in grey: "Detailed · Dec 8 · 80 updates".
    private func detailLine(advanced: Bool) -> some View {
        let rest = details(advanced: advanced)
        // A version for an unknown model says so on the line below instead.
        let text = if showsModel, let model = version.knownModel {
            Text("\(Text(model.plainName).foregroundStyle(Color.primary.opacity(0.82)).fontWeight(.medium)) · \(rest)")
        } else {
            Text(rest)
        }
        return HStack(spacing: 6) {
            text.font(.caption).foregroundStyle(.secondary).lineLimit(1)
            if cloud == .inCloud {
                Image(systemName: "icloud").font(.caption2).foregroundStyle(.tertiary)
                    .help("In iCloud").accessibilityHidden(true)
                    .transition(.opacity)
            }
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
        var parts = [version.name, version.knownModel.map { "tuned for \($0.plainName)" }
                     ?? "made for a model this version of Cantis doesn’t know"]
        if isActive, let model = version.knownModel { parts.append(multipleModels ? "active for \(model.plainName)" : "active") }
        if inDraft { parts.append("in draft") }
        parts.append(details(advanced: settings.advancedStudio))
        if let cloud { parts.append(cloud.title) }
        if settings.advancedStudio, version.lossCurve.count > 1 { parts.append("loss " + LossSparkline.summary(version.lossCurve).lowercased()) }
        return parts.joined(separator: ", ")
    }

    @ViewBuilder private func menu(advanced: Bool) -> some View {
        // A version for a model this build doesn't know can't be heard, made active or tuned further here.
        if let model = version.knownModel {
            Button(inDraft ? "In draft" : "Use in draft", systemImage: "waveform") { actions.use(version) }
                .disabled(!canListen || inDraft)
            Button("Compare…", systemImage: "headphones") { actions.compare(version) }
                .disabled(!canListen)
            Button(multipleModels ? "Make active for \(model.plainName)" : "Make active", systemImage: "smallcircle.filled.circle") {
                actions.makeActive(version)
            }
            .disabled(isActive || !editable)
            if advanced {
                Button("Continue tuning from here", systemImage: "arrow.trianglehead.branch") { actions.continueFrom(version) }
                    .disabled(!editable)
            }
        }
        if let cloud, downloadAction(cloud) != nil {
            Button("Download to this Mac", systemImage: "icloud.and.arrow.down") { actions.download(version) }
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
        StudioMark(title: title, systemImage: systemImage, tint: tint)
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

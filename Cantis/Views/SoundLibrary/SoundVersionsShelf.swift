import SwiftUI
import UniformTypeIdentifiers

/// Every version a sound has pressed, newest first, like pressings of one record on a shelf.
struct SoundVersionsShelf: View {
    let project: SoundProject
    let arrival: SoundShelfArrival
    /// Whether a version made for a model can be heard on this Mac: the model and its pack are ready.
    let canListen: (DiTVariant) -> Bool
    let editable: Bool
    let actions: SoundVersionActions
    /// Versions that just came from another device, greeted once.
    var arrived: Set<UUID> = []

    @Environment(SettingsViewModel.self) private var settings
    @Environment(NativeInferenceEngine.self) private var engine
    @Environment(SoundSync.self) private var sync: SoundSync?
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Namespace private var marks
    @State private var deletion: SoundVersion?

    private var shelved: [SoundVersion] { project.versions.filter { !arrival.hides($0.id) } }

    var body: some View {
        let versions = shelved
        let models = project.tunedModelsInOrder
        let actives = Dictionary(uniqueKeysWithValues: models.map { ($0, arrival.activeID(in: project, model: $0)) })
        let draftVersion = draftVersionID
        let lossRange = LossSparkline.sharedRange(project.versions)
        let hearable = models.filter(canListen)
        VStack(alignment: .leading, spacing: 12) {
            HStack(alignment: .firstTextBaseline, spacing: 10) {
                StudioSectionTitle("Versions")
                if !versions.isEmpty {
                    Text("^[\(versions.count) pressing](inflect: true)").font(.callout).foregroundStyle(.secondary)
                        .contentTransition(reduceMotion ? .identity : .numericText())
                }
                Spacer()
                if settings.advancedStudio {
                    Button("Import…", systemImage: "square.and.arrow.down") { actions.importVersion() }
                        .buttonStyle(.borderless).disabled(!editable)
                        .help("Add a version exported from Cantis")
                }
                if let model = hearable.first(where: { $0 == engine.currentVariant }) ?? hearable.first,
                   let version = project.version(actives[model] ?? nil) ?? project.versions(for: model).first {
                    Button("Compare takes…", systemImage: "headphones") { actions.compare(version) }
                        .buttonStyle(.studioSecondary)
                        .help("Hear a 10-second idea with two versions, or with the model on its own")
                }
            }
            if models.count > 1 {
                Text("Tuned for \(project.tunedModelNames ?? ""). One version is active for each model, and a draft uses the one that fits the model you pick.")
                    .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }
            let unheard = models.filter { !canListen($0) }
            if !unheard.isEmpty, !versions.isEmpty { listeningNotice(unheard) }
            if versions.isEmpty {
                StudioEmptyShelf(
                    title: "Train this sound to press its first version",
                    message: project.trainingClips.isEmpty
                        ? "Add a recording below, then train. Each run presses a new version you can keep, compare and use."
                        : "Each run presses a new version. Keep the ones you like and choose which one a draft uses.",
                    showsStarters: false, slots: 4
                ) { EmptyView() }
                .transition(.opacity)
            } else {
                VStack(spacing: 0) {
                    ForEach(versions) { version in
                        VStack(spacing: 0) {
                            SoundVersionRow(
                                soundName: project.name, version: version,
                                parentName: project.version(version.parentID)?.name,
                                isActive: version.knownModel.map { (actives[$0] ?? nil) == version.id } ?? false,
                                inDraft: draftVersion == version.id,
                                lossRange: lossRange,
                                canListen: version.knownModel.map(canListen) == true && engine.canBeginModelOperation,
                                editable: editable,
                                arrival: arrival, marks: marks, actions: actions,
                                requestDelete: { deletion = version },
                                multipleModels: models.count > 1,
                                cloud: sync?.badge(for: version.id),
                                arrived: arrived.contains(version.id)
                            )
                            .studioDemoCell("version", versions.firstIndex { $0.id == version.id })
                            Divider().padding(.leading, 10)
                        }
                        .transition(rowTransition)
                    }
                }
                .transition(.opacity)
            }
        }
        .confirmationDialog(deletion.map { "Delete “\($0.name)”?" } ?? "", isPresented: Binding(get: { deletion != nil }, set: { if !$0 { deletion = nil } }),
                            titleVisibility: .visible, presenting: deletion) { version in
            Button(sync?.deletionNote(sound: project.id, item: version.id) == nil ? "Delete version" : "Delete everywhere",
                   role: .destructive) { actions.delete(version) }
            Button("Cancel", role: .cancel) {}
        } message: { version in
            Text(deletionMessage(version, draftVersion: draftVersion))
        }
    }

    /// The version a draft of this sound uses on the current model, so its record turns on the shelf.
    private var draftVersionID: UUID? {
        guard let sound = engine.draftSound, sound.id == project.id else { return nil }
        return sound.version(for: engine.currentVariant)?.id ?? sound.versionID
    }

    /// What stands between the musician and hearing the versions made for `models`.
    @ViewBuilder private func listeningNotice(_ models: [DiTVariant]) -> some View {
        if !MusicRenderer.isAvailable {
            Text("Listening and generation require macOS 27 or later. Your versions are saved on this Mac.")
                .font(.callout).foregroundStyle(.secondary)
        } else {
            VStack(alignment: .leading, spacing: 8) {
                ForEach(models, id: \.self) { model in
                    if !engine.isDownloaded(model) {
                        Text("Set up the \(model.modelName) to hear its versions and use them in a draft.")
                            .font(.callout).foregroundStyle(.secondary)
                    } else if engine.packOffer(for: model) == .unavailable {
                        CoreAIPackDownloadButton(variant: model)
                    } else {
                        HStack(spacing: 12) {
                            Text("Download the \(model.modelName)’s Core AI pack to hear its versions.").font(.callout).foregroundStyle(.secondary)
                            CoreAIPackDownloadButton(variant: model, compact: true)
                        }
                    }
                }
            }
        }
    }

    /// A new row opens from above. A deleted row fades and folds up as the rows below close the gap.
    private var rowTransition: AnyTransition {
        if reduceMotion { return .opacity }
        return .asymmetric(insertion: .opacity.combined(with: .offset(y: -10)),
                           removal: .opacity.combined(with: .scale(scale: 0.97, anchor: .top)))
    }

    private func deletionMessage(_ version: SoundVersion, draftVersion: UUID?) -> String {
        var lines = ["This removes the version’s trained weights and its training record from this Mac. Your recordings, other versions and the tracks you made with it stay."]
        if let note = sync?.deletionNote(sound: project.id, item: version.id) { lines.append(note) }
        if draftVersion == version.id { lines.append("Compose will stop using this version.") }
        if let model = version.knownModel, project.activeVersion(for: model)?.id == version.id {
            if let next = project.versions(for: model).first(where: { $0.id != version.id }) {
                lines.append("\(next.name) becomes the active version for \(model.plainName).")
            } else {
                lines.append("\(project.name) will no longer be tuned for \(model.plainName).")
            }
        }
        if settings.advancedStudio { lines.append("Export it first if you may want it back.") }
        return lines.joined(separator: " ")
    }
}

/// A version on its way out through the save dialog: the adapter with its record in the metadata.
struct SoundVersionFile: FileDocument {
    static let type = UTType(filenameExtension: SoundVersionArchive.fileExtension, conformingTo: .data) ?? .data
    static var readableContentTypes: [UTType] { [type] }

    let data: Data
    var versionName = ""
    /// The suggested name, without its extension; the dialog adds it.
    var filename = ""

    init(data: Data, versionName: String, filename: String) {
        self.data = data
        self.versionName = versionName
        self.filename = (filename as NSString).deletingPathExtension
    }

    init(configuration: ReadConfiguration) throws {
        guard let contents = configuration.file.regularFileContents else { throw CocoaError(.fileReadCorruptFile) }
        data = contents
    }

    func fileWrapper(configuration: WriteConfiguration) throws -> FileWrapper {
        FileWrapper(regularFileWithContents: data)
    }
}

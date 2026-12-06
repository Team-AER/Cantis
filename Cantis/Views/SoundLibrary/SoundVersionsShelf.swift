import SwiftUI
import UniformTypeIdentifiers

/// Every version a sound has pressed, newest first, like pressings of one record on a shelf.
struct SoundVersionsShelf: View {
    let project: SoundProject
    let arrival: SoundShelfArrival
    /// Whether the Turbo pack is ready to render with a version.
    let canListen: Bool
    let editable: Bool
    let actions: SoundVersionActions
    let selectTurbo: () -> Void

    @Environment(SettingsViewModel.self) private var settings
    @Environment(NativeInferenceEngine.self) private var engine
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Namespace private var marks
    @State private var deletion: SoundVersion?

    private var shelved: [SoundVersion] { project.versions.filter { !arrival.hides($0.id) } }

    var body: some View {
        let versions = shelved
        let active = arrival.activeID(in: project)
        let draftVersion = engine.draftSound?.id == project.id ? engine.draftSound?.versionID : nil
        let lossRange = LossSparkline.sharedRange(project.versions)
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
                if let version = project.version(active) ?? versions.first, canListen {
                    Button("Compare takes…", systemImage: "headphones") { actions.compare(version) }
                        .buttonStyle(.studioSecondary)
                        .help("Hear a 10-second idea with two versions, or with the original sound")
                }
            }
            if !canListen, !versions.isEmpty { listeningNotice }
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
                                isActive: active == version.id, inDraft: draftVersion == version.id, lossRange: lossRange,
                                canListen: canListen && engine.canBeginModelOperation, editable: editable,
                                arrival: arrival, marks: marks, actions: actions,
                                requestDelete: { deletion = version }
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
            Button("Delete version", role: .destructive) { actions.delete(version) }
            Button("Cancel", role: .cancel) {}
        } message: { version in
            Text(deletionMessage(version, draftVersion: draftVersion))
        }
    }

    /// What stands between the musician and hearing a version.
    @ViewBuilder private var listeningNotice: some View {
        if !engine.isDownloaded(.turbo) {
            Text("Set up the Fast model to listen to your versions and use them in a draft.").font(.callout).foregroundStyle(.secondary)
        } else if MusicRenderer.isAvailable {
            HStack(spacing: 12) {
                Text("Add the Fast model’s Core AI pack to listen and generate.").font(.callout).foregroundStyle(.secondary)
                if settings.ditVariant == .turbo && settings.activeCustomModelID == nil { CoreAIPackInstallButton(replacing: false) }
                else { Button("Use the Fast model") { selectTurbo() }.disabled(!engine.canBeginModelOperation) }
            }
        } else {
            Text("Listening and generation require macOS 27 or later. Your versions are saved on this Mac.")
                .font(.callout).foregroundStyle(.secondary)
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
        if draftVersion == version.id { lines.append("Compose will stop using this sound.") }
        if project.activeVersion?.id == version.id, let next = project.versions.first(where: { $0.id != version.id }) {
            lines.append("\(next.name) becomes the active version.")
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

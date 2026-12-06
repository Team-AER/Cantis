import SwiftUI
import UniformTypeIdentifiers

struct MobileModelsView: View {
    let studio: MobileStudio
    let installer: MobilePackInstaller
    @State private var selectedPack = MobilePack.sft
    @State private var choosingFolder = false
    @State private var readyPacks = Set<MobilePack>()
    @State private var freeBytes: Int64?
    @State private var feedback: String?
    @State private var checks = 0
    @Environment(\.scenePhase) private var phase
    @Environment(\.horizontalSizeClass) private var sizeClass
    @Environment(\.mobileFoldLine) private var foldLine
    @Environment(MobileIntelligence.self) private var intelligence: MobileIntelligence?
    @Environment(StorageCenter.self) private var storage: StorageCenter?

    @Environment(\.dynamicTypeSize) private var typeSize

    private var device: String { MobileSetupFacts.device }
    private var sftReady: Bool { readyPacks.contains(.sft) }

    var body: some View {
        GeometryReader { bounds in
            let columns = bounds.size.width >= 760 && !typeSize.isAccessibilitySize
            ScrollViewReader { reader in
            ScrollView {
                VStack(alignment: .leading, spacing: 28) {
                    MobileStudioHeader(lead: "Studio", accent: "models.") {
                        EmptyView()
                    } artwork: {
                        StudioInstrument(page: .settings)
                    }
                    Divider()
                    if columns {
                        HStack(alignment: .top, spacing: 32) {
                            sftCard.frame(maxWidth: .infinity)
                            sideColumn.frame(width: sideColumnWidth(in: bounds.frame(in: .global)))
                        }
                    } else {
                        sftCard
                        sideColumn
                    }
                }
                .padding(.horizontal, sizeClass == .regular ? 28 : 20)
                .padding(.top, sizeClass == .regular ? 24 : 18)
                .padding(.bottom, 30)
                .frame(maxWidth: 1080)
                .frame(maxWidth: .infinity)
            }
            #if DEBUG
            .task {
                // `--ui-open-storage` (with `--ui-open-models`): scrolls to the Storage panel, for captures.
                guard MobileIntelligence.Debug.flag("--ui-open-storage") else { return }
                try? await Task.sleep(for: .milliseconds(600))
                reader.scrollTo("storage", anchor: .top)
            }
            #endif
            }
        }
        .background(StudioPalette.backdrop.ignoresSafeArea())
        .toolbar(.hidden, for: .navigationBar)
        .accessibilityIdentifier("models-workspace")
        .onAppear { refresh() }
        .onChange(of: phase) { _, next in if next == .active { refresh() } }
        .sensoryFeedback(trigger: installer.outcome) { _, outcome in
            switch outcome {
            case .installed: .success
            case .failed: .error
            case .cancelled, nil: nil
            }
        }
        .sensoryFeedback(.selection, trigger: checks)
        .fileImporter(isPresented: $choosingFolder, allowedContentTypes: [.folder]) { result in
            do {
                let source = try result.get()
                installer.install(selectedPack, from: source, finished: refresh)
            } catch where (error as NSError).code != NSUserCancelledError {
                feedback = error.localizedDescription
            } catch {}
        }
    }

    /// A third of the page, up to 380 pt, or the half beyond a half-open hinge's crease.
    private func sideColumnWidth(in frame: CGRect) -> CGFloat {
        let standard = min(380, frame.width * 0.38)
        let row = min(frame.width, 1080) - 56
        let rowMinX = frame.minX + (frame.width - min(frame.width, 1080)) / 2 + 28
        guard let leading = MobileFold.leadingWidth(foldLine: foldLine, rowMinX: rowMinX, rowWidth: row, gutter: 32,
                                                    minimumLeading: 320, minimumTrailing: 300) else { return standard }
        return row - 32 - leading
    }

    // MARK: Detailed model

    @ViewBuilder private var sftCard: some View {
        if sftReady {
            readyCard
        } else {
            setupCard
        }
    }

    private var setupCard: some View {
        MobileSetupPanel(highlighted: true) {
            MobileSetupTitle(pack: .sft, large: true)
            Text("Makes 15 and 30 second takes on this \(device).")
                .font(.body)
                .foregroundStyle(.secondary)
            storage(for: .sft)
            if !MobileStudio.supportsInference { simulatorNote }
            Divider().overlay(StudioPalette.rule)
            VStack(alignment: .leading, spacing: 18) {
                VStack(alignment: .leading, spacing: 2) {
                    MobileSetupStep(number: 1, total: 3, title: "Get the prepared SFT folder",
                                    detail: "Make it on a Mac with the Cantis model tools. The folder is named SFT.")
                    Link(destination: MobileSetupFacts.preparationGuide) {
                        Label("How to prepare the SFT folder", systemImage: "arrow.up.right.square")
                            .font(.subheadline.weight(.medium))
                            .frame(minHeight: 44, alignment: .leading)
                            .contentShape(Rectangle())
                    }
                    .foregroundStyle(StudioPalette.ink)
                    .padding(.leading, stepIndent)
                    .accessibilityHint("Opens the model preparation guide on GitHub")
                }
                MobileSetupStep(number: 2, total: 3, title: "Copy it into Cantis", detail: copyStep)
                MobileSetupStep(number: 3, total: 3, title: "Let Cantis check it",
                                detail: "Tap Check installed files. If the folder is somewhere else in Files, tap Add the Detailed model and choose the folder. Cantis copies it and checks it.")
            }
            packAction(.sft)
            Divider().overlay(StudioPalette.rule)
            MobileSetupWithoutModel()
        }
    }

    @ScaledMetric(relativeTo: .headline) private var stepIndent = 40.0

    private var copyStep: String {
        guard let location = MobileSetupFacts.filesLocation else {
            return "Put the folder in Cantis’s Documents folder, or tap Add the Detailed model and choose the folder."
        }
        return "Connect this \(device) to the Mac and drag the folder onto Cantis in the \(device)’s Files list in Finder. Or put it in the Files app under \(location)."
    }

    private var readyCard: some View {
        MobileSetupPanel(highlighted: false) {
            HStack(alignment: .top) {
                MobileSetupTitle(pack: .sft, large: true)
                Spacer(minLength: 12)
                Image(systemName: "checkmark.seal.fill")
                    .font(.title)
                    .foregroundStyle(StudioPalette.ink)
                    .accessibilityHidden(true)
            }
            Text("Ready to make 15 and 30 second takes on this \(device).")
                .font(.body)
                .foregroundStyle(.secondary)
            Label("Installed", systemImage: "checkmark.circle.fill")
                .font(.subheadline.weight(.medium))
                .foregroundStyle(StudioPalette.ink)
            storage(for: .sft)
            if !MobileStudio.supportsInference { simulatorNote }
        }
    }

    private var simulatorNote: some View {
        Label("Generate on a physical iPhone or iPad.", systemImage: "iphone")
            .font(.footnote)
            .foregroundStyle(.secondary)
    }

    /// The disk requirement for a missing pack, or what an installed pack uses, with the device's free space.
    private func storage(for pack: MobilePack) -> some View {
        let needed = pack.approximateBytes
        let installed = readyPacks.contains(pack)
        // Turbo needs SFT first, so its shortfall only matters once SFT is in place.
        let relevant = pack == .sft || sftReady
        let short = relevant && !installed && (freeBytes.map { $0 < needed } ?? false)
        var text = installed ? "Uses about \(MobileSetupFacts.size(needed))" : "Needs about \(MobileSetupFacts.size(needed))"
        if let freeBytes { text += " · \(MobileSetupFacts.size(freeBytes)) free on this \(device)" }
        return VStack(alignment: .leading, spacing: 4) {
            Label(text, systemImage: "internaldrive")
                .font(.subheadline)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            if short, let freeBytes {
                Label("Free up about \(MobileSetupFacts.size(needed - freeBytes)) before copying.",
                      systemImage: "exclamationmark.triangle")
                    .font(.footnote)
                    .foregroundStyle(StudioPalette.pink)
            }
            if relevant && !installed {
                // Import copies the chosen folder into Cantis and leaves the original where it was.
                Text("Importing from elsewhere in Files keeps the original too. Delete it afterwards to get that space back.")
                    .font(.footnote)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
    }

    // MARK: File checks and Turbo

    private var sideColumn: some View {
        VStack(alignment: .leading, spacing: 20) {
            filesPanel
            turboPanel
            if let intelligence { MobileIntelligencePanel(intelligence: intelligence) }
            if let storage { MobileStoragePanel(storage: storage).id("storage") }
        }
    }

    private var filesPanel: some View {
        MobileSetupPanel {
            Text("Installed files")
                .font(.headline)
                .accessibilityAddTraits(.isHeader)
            VStack(spacing: 0) {
                ForEach(MobilePack.allCases) { pack in
                    HStack {
                        Text(pack.rawValue).font(.subheadline.weight(.medium))
                        Spacer()
                        Label(readyPacks.contains(pack) ? "Found" : "Not found",
                              systemImage: readyPacks.contains(pack) ? "checkmark.circle.fill" : "circle.dashed")
                            .font(.subheadline)
                            .foregroundStyle(readyPacks.contains(pack) ? StudioPalette.ink : .secondary)
                    }
                    .frame(minHeight: 36)
                    .accessibilityElement(children: .combine)
                    if pack != MobilePack.allCases.last { Divider().overlay(StudioPalette.rule) }
                }
            }
            Text(MobileSetupFacts.filesLocation.map { "Cantis looks for folders named SFT and Turbo in Files › \($0)." }
                 ?? "Cantis looks for folders named SFT and Turbo in its Documents folder.")
                .font(.footnote)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            Button("Check installed files", systemImage: "arrow.clockwise") {
                refresh()
                checks += 1
                feedback = readyPacks.isEmpty ? "No complete mobile pack found." : "Checked installed files."
            }
            .buttonStyle(MobileStudioButtonStyle(.secondary))
            if let feedback {
                Text(feedback).font(.footnote).foregroundStyle(.secondary)
            }
        }
    }

    private var turboPanel: some View {
        MobileSetupPanel {
            MobileSetupTitle(pack: .turbo, large: false)
            Text("Quicker takes for sketching ideas. Uses the text and audio files from the Detailed model.")
                .font(.subheadline)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            storage(for: .turbo)
            if !readyPacks.contains(.turbo) {
                Text(sftReady
                     ? "Prepare a folder named Turbo the same way and copy it next to SFT, or tap Add the Fast model and choose the folder."
                     : "Install the Detailed model first.")
                    .font(.footnote)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            packAction(.turbo)
        }
    }

    // MARK: Import

    @ViewBuilder private func packAction(_ pack: MobilePack) -> some View {
        if installer.pack == pack, let progress = installer.phase {
            HStack(spacing: 12) {
                ProgressView()
                Text(progress)
                    .font(.subheadline)
                    .lineLimit(2)
                    .frame(maxWidth: .infinity, alignment: .leading)
                Button("Cancel") { installer.cancel() }.buttonStyle(MobileStudioButtonStyle(.secondary))
            }
            .padding(12)
            .background(.white.opacity(0.05), in: .rect(cornerRadius: 10))
            .accessibilityElement(children: .contain)
        } else if readyPacks.contains(pack) {
            if pack != .sft {
                Label("Installed", systemImage: "checkmark.circle.fill")
                    .font(.subheadline.weight(.medium)).foregroundStyle(StudioPalette.ink).padding(.vertical, 7)
            }
        } else {
            Button {
                selectedPack = pack
                feedback = nil
                choosingFolder = true
            } label: {
                Label("Add the \(pack.plainName)", systemImage: "folder")
            }
            .accessibilityHint("Choose the \(pack.rawValue) folder in Files. Cantis copies it and checks it.")
            .accessibilityIdentifier("models-import-\(pack.rawValue)")
            .buttonStyle(MobileStudioButtonStyle(pack == .sft ? .primary : .secondary))
            .disabled(installer.isInstalling || studio.active != nil || (pack == .turbo && !sftReady))
        }
        if installer.pack == pack, !installer.isInstalling, let message = installer.message, !readyPacks.contains(pack) {
            Label(message, systemImage: installer.outcome == .failed ? "exclamationmark.circle" : "info.circle")
                .font(.footnote)
                .foregroundStyle(installer.outcome == .failed ? StudioPalette.pink : .secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    private func refresh() {
        readyPacks = Set(MobilePack.allCases.filter { $0.isPresent() })
        freeBytes = MobileSetupFacts.freeBytes()
        studio.refreshModel()
    }
}

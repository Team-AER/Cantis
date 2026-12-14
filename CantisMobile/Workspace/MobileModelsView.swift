import SwiftUI
import UniformTypeIdentifiers

struct MobileModelsView: View {
    let studio: MobileStudio
    let installer: MobilePackInstaller
    var downloads = MobileModelDownloads.shared
    @AppStorage("flash.acceptedRevision") private var acceptedFlashRevision = ""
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
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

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
                            AnyView(mainColumn).frame(maxWidth: .infinity)
                            AnyView(sideColumn).frame(width: sideColumnWidth(in: bounds.frame(in: .global)))
                        }
                    } else {
                        // Type-erased, like Compose's desk: as one nested type the page is too deep for the runtime
                        // to describe on an iPhone's 1 MB main-thread stack.
                        AnyView(mainColumn)
                        AnyView(sideColumn)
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
        // A model shared from a Mac can finish installing while this page is open.
        .onChange(of: installer.outcome) { refresh() }
        .onChange(of: phase) { _, next in if next == .active { refresh() } }
        .onChange(of: downloads.installs) { refresh() }
        .sensoryFeedback(.success, trigger: downloads.installs)
        .sensoryFeedback(.error, trigger: downloads.activity?.stoppedMessage) { _, message in message != nil }
        .animation(reduceMotion ? MobileStudioMotion.fade : MobileStudioMotion.layout, value: readyPacks)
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

    private var mainColumn: some View {
        VStack(alignment: .leading, spacing: 20) {
            if MobileRenderProfile.supportsFlash { flashCard }
            sftCard
        }
    }

    private var flashCard: some View {
        let installed = readyPacks.contains(.flash)
        let agreed = acceptedFlashRevision == FlashCheckpoint.pack.revision
        return MobileSetupPanel(highlighted: studio.profile == .flash) {
            MobileSetupTitle(pack: .flash, large: true)
            Text("Start with words and optional lyrics. Flash makes 15 or 30 seconds of music on this \(device).")
                .foregroundStyle(.secondary)
            storage(for: .flash)
            VStack(alignment: .leading, spacing: 4) {
                Link("Flash license and acceptable use policy", destination: FlashCheckpoint.licenseURL)
                    .font(.callout)
                Link(destination: URL(string: "https://acemusic.ai")!) {
                    Text("Model by \(Text("ACE Music").underline())")
                        .font(.caption)
                        .foregroundStyle(Color(uiColor: .secondaryLabel))
                }
                .accessibilityIdentifier("models-flash-credit")
            }
            if installed {
                Label("Installed", systemImage: "checkmark.circle.fill")
                if studio.profile != .flash && studio.draft.mode == .text2music && studio.sound == nil {
                    Button("Use Flash in Compose") { studio.profile = .flash }
                        .buttonStyle(MobileStudioButtonStyle(.secondary))
                        .disabled(studio.active != nil)
                }
            } else {
                if !agreed {
                    Button("I agree") { acceptedFlashRevision = FlashCheckpoint.pack.revision }
                        .buttonStyle(MobileStudioButtonStyle(.secondary))
                        .accessibilityLabel("I agree to the Flash license and acceptable use policy")
                }
                MobileModelDownloadControl(pack: .flash, downloads: downloads,
                                           disabled: !agreed || installer.isInstalling || studio.active != nil)
            }
        }
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("models-flash-card")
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
        MobileSetupPanel(highlighted: studio.profile == .sft) {
            MobileSetupTitle(pack: .sft, large: true)
            Text("Start with a recording or words. Detailed also works with personal sounds.")
                .font(.body)
                .foregroundStyle(.secondary)
            storage(for: .sft)
            if !MobileStudio.supportsInference { simulatorNote }
            MobileModelDownloadControl(pack: .sft, downloads: downloads,
                                       disabled: installer.isInstalling || studio.active != nil)
            Divider().overlay(StudioPalette.rule)
            importOption(.sft)
            Divider().overlay(StudioPalette.rule)
            MobileSetupWithoutModel()
        }
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("models-setup-card")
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
            if studio.profile != .sft {
                Button("Use Detailed in Compose") { studio.profile = .sft }
                    .buttonStyle(MobileStudioButtonStyle(.secondary))
                    .disabled(studio.active != nil)
            }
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
        let needed = downloads.bytes(for: pack) ?? pack.approximateBytes
        let installed = readyPacks.contains(pack)
        // Turbo needs SFT first, so its shortfall only matters once SFT is in place.
        let relevant = pack != .turbo || sftReady
        let short = relevant && !installed && (freeBytes.map { $0 < needed } ?? false)
        var text = installed ? "Uses about \(MobileSetupFacts.size(needed))" : "Needs about \(MobileSetupFacts.size(needed))"
        if let freeBytes { text += " · \(MobileSetupFacts.size(freeBytes)) free on this \(device)" }
        return VStack(alignment: .leading, spacing: 4) {
            Label(text, systemImage: "internaldrive")
                .font(.subheadline)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            if short, let freeBytes {
                Label("Free up about \(MobileSetupFacts.size(needed - freeBytes)) before downloading.",
                      systemImage: "exclamationmark.triangle")
                    .font(.footnote)
                    .foregroundStyle(StudioPalette.pink)
            }
        }
    }

    // MARK: File checks and Turbo

    private var sideColumn: some View {
        VStack(alignment: .leading, spacing: 20) {
            filesPanel
            if sftReady || readyPacks.contains(.turbo) || downloads.activity?.pack == .turbo {
                turboPanel.transition(reduceMotion ? .opacity : .opacity.combined(with: .move(edge: .top)))
            }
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
                ForEach(MobilePack.available) { pack in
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
                    if pack != MobilePack.available.last { Divider().overlay(StudioPalette.rule) }
                }
            }
            let names = MobilePack.available.map(\.rawValue).formatted(.list(type: .and))
            Text(MobileSetupFacts.filesLocation.map { "Cantis looks for folders named \(names) in Files › \($0)." }
                 ?? "Cantis looks for folders named \(names) in its Documents folder.")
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
            if readyPacks.contains(.turbo) {
                Label("Installed", systemImage: "checkmark.circle.fill")
                    .font(.subheadline.weight(.medium)).foregroundStyle(StudioPalette.ink).padding(.vertical, 7)
            } else {
                MobileModelDownloadControl(pack: .turbo, downloads: downloads, disabled: installer.isInstalling)
                importOption(.turbo)
            }
        }
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("models-fast-card")
    }

    // MARK: Import

    /// The folder import, for a folder prepared on a Mac. It stays beside the download as the second way in.
    private func importOption(_ pack: MobilePack) -> some View {
        MobileModelImportOption(pack: pack, installer: installer, compact: pack == .turbo,
                                disabled: installer.isInstalling || downloads.isActive || studio.active != nil) {
            selectedPack = pack
            feedback = nil
            choosingFolder = true
        }
    }

    private func refresh() {
        readyPacks = Set(MobilePack.available.filter { $0.isPresent() })
        freeBytes = MobileSetupFacts.freeBytes()
        studio.refreshModel()
    }
}

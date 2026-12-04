import SwiftUI
import UniformTypeIdentifiers

struct MobileModelsView: View {
    let studio: MobileStudio
    let installer: MobilePackInstaller
    @State private var selectedPack = MobilePack.sft
    @State private var choosingFolder = false
    @State private var readyPacks = Set<MobilePack>()
    @State private var feedback: String?
    @State private var showFiles = false
    @State private var showTurbo = false
    @Environment(\.scenePhase) private var phase
    @Environment(\.horizontalSizeClass) private var sizeClass

    @Environment(\.dynamicTypeSize) private var typeSize

    var body: some View {
        GeometryReader { bounds in
            let columns = bounds.size.width >= 760 && !typeSize.isAccessibilitySize
            ScrollView {
                VStack(alignment: .leading, spacing: 28) {
                    MobileStudioHeader(lead: "Studio", accent: "models.") {
                        EmptyView()
                    } artwork: {
                        StudioInstrument(page: .settings)
                    }
                    Divider()
                    if columns {
                        HStack(alignment: .top, spacing: 36) {
                            sftPack.frame(maxWidth: .infinity)
                            options.frame(width: min(350, bounds.size.width * 0.37))
                        }
                    } else {
                        sftPack
                        options
                    }
                }
                .padding(.horizontal, sizeClass == .regular ? 28 : 20)
                .padding(.top, sizeClass == .regular ? 24 : 18)
                .padding(.bottom, 30)
                .frame(maxWidth: 1080)
                .frame(maxWidth: .infinity)
            }
        }
        .background(StudioPalette.backdrop.ignoresSafeArea())
        .toolbar(.hidden, for: .navigationBar)
        .accessibilityIdentifier("models-workspace")
        .onAppear { refresh() }
        .onChange(of: phase) { _, next in if next == .active { refresh() } }
        .fileImporter(isPresented: $choosingFolder, allowedContentTypes: [.folder]) { result in
            do {
                let source = try result.get()
                installer.install(selectedPack, from: source, finished: refresh)
            } catch where (error as NSError).code != NSUserCancelledError {
                feedback = error.localizedDescription
            } catch {}
        }
    }

    private var sftPack: some View {
        VStack(alignment: .leading, spacing: 18) {
            Text("SFT")
                .font(.system(.largeTitle, design: .default, weight: .semibold))
                .tracking(-1.4)
                .accessibilityAddTraits(.isHeader)
            Text("Create 15- or 30-second takes on this device.")
                .font(.body).foregroundStyle(.secondary)
            Label("About 9.5 GB on disk", systemImage: "internaldrive")
                .font(.subheadline)
                .foregroundStyle(.secondary)
            packAction(.sft)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(20)
        .background(StudioPalette.panel, in: .rect(cornerRadius: 12))
        .overlay { RoundedRectangle(cornerRadius: 12).strokeBorder(StudioPalette.rule) }
    }

    private var options: some View {
        VStack(alignment: .leading, spacing: 12) {
            DisclosureGroup(isExpanded: $showTurbo) {
                VStack(alignment: .leading, spacing: 8) {
                    Text("About 6.4 GB on disk").font(.subheadline)
                    Text("Turbo uses the text and audio files in SFT.").font(.footnote).foregroundStyle(.secondary)
                    packAction(.turbo)
                }.frame(maxWidth: .infinity, alignment: .leading).padding(.vertical, 8)
            } label: { rowTitle("Turbo", subtitle: readyPacks.contains(.turbo) ? "Optional add-on · Installed" : "Optional add-on") }
            Divider()
            DisclosureGroup(isExpanded: $showFiles) {
                Text("Choose a folder prepared for Cantis Mobile. You can also copy it into Cantis under On My iPhone or On My iPad in Files.")
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .font(.subheadline).foregroundStyle(.secondary).padding(.vertical, 8)
            } label: { Text("Model files").font(.headline).foregroundStyle(Color.white).frame(minHeight: 44) }
            Divider()
            Button("Check installed files", systemImage: "arrow.clockwise") {
                refresh()
                feedback = readyPacks.isEmpty ? "No complete mobile pack found." : "Checked installed files."
            }.buttonStyle(MobileStudioButtonStyle(.secondary))
            if let feedback { Text(feedback).font(.footnote).foregroundStyle(.secondary) }
        }
    }

    private func rowTitle(_ title: String, subtitle: String) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(title).font(.headline).foregroundStyle(Color.white)
            Text(subtitle).font(.subheadline).foregroundStyle(Color.white.opacity(0.67))
        }.frame(minHeight: 44)
    }

    @ViewBuilder private func packAction(_ pack: MobilePack) -> some View {
        if installer.pack == pack, let progress = installer.phase {
            HStack {
                ProgressView()
                Text(progress).font(.subheadline)
                Spacer()
                Button("Cancel") { installer.cancel() }.buttonStyle(MobileStudioButtonStyle(.secondary))
            }
        } else if readyPacks.contains(pack) {
            Label("Installed", systemImage: "checkmark.circle.fill")
                .font(.subheadline.weight(.medium)).foregroundStyle(StudioPalette.ink).padding(.vertical, 7)
        } else {
            Button {
                selectedPack = pack
                feedback = nil
                choosingFolder = true
            } label: {
                Label("Import \(pack.rawValue) folder", systemImage: "folder")
            }
            .buttonStyle(MobileStudioButtonStyle(.primary))
            .disabled(installer.isInstalling || studio.active != nil || (pack == .turbo && !readyPacks.contains(.sft)))
        }
        if installer.pack == pack, !installer.isInstalling, let message = installer.message, !readyPacks.contains(pack) {
            Text(message).font(.footnote).foregroundStyle(.secondary)
        }
    }

    private func refresh() {
        readyPacks = Set(MobilePack.allCases.filter { $0.isPresent() })
        studio.refreshModel()
    }
}

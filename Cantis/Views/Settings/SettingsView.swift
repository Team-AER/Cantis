import AppKit
import SwiftUI

/// The panes of the Settings window. Other windows choose one before opening it.
enum SettingsPane: String {
    case general, models, storage, advanced

    static let storageKey = "settings.pane"
}

/// The macOS Settings window (⌘,). Each pane draws its labels in one
/// trailing-aligned column, so rows line up across panes.
struct SettingsView: View {
    @AppStorage(SettingsPane.storageKey) private var pane = SettingsPane.general

    var body: some View {
        TabView(selection: $pane) {
            GeneralSettingsPane(showModels: { pane = .models })
                .tabItem { Label("General", systemImage: "gearshape") }
                .tag(SettingsPane.general)
            ModelsSettingsPane()
                .tabItem { Label("Models", systemImage: "internaldrive") }
                .tag(SettingsPane.models)
            StorageSettingsPane()
                .tabItem { Label("Storage", systemImage: "externaldrive") }
                .tag(SettingsPane.storage)
            AdvancedSettingsPane()
                .tabItem { Label("Advanced", systemImage: "slider.horizontal.3") }
                .tag(SettingsPane.advanced)
        }
        .background(StudioPalette.backdrop)
        .preferredColorScheme(.dark)
        .tint(StudioPalette.cobalt)
    }
}

private struct GeneralSettingsPane: View {
    let showModels: () -> Void
    @Environment(SettingsViewModel.self) private var viewModel
    @Environment(NativeInferenceEngine.self) private var engine
    @Environment(StudioIntelligence.self) private var intelligence
    @Environment(\.openWindow) private var openWindow
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        ScrollView {
            generalSettings
        }
        .frame(width: settingsWidth, height: 620)
    }

    private var generalSettings: some View {
        SettingsForm {
            SettingsSection("Generation") {
                SettingsRow("Music model") { MusicModelPicker(showsLabel: false) }
                if let modelStep {
                    SettingsRow(nil) {
                        VStack(alignment: .leading, spacing: 6) {
                            Text(modelStep)
                                .font(.callout).foregroundStyle(.secondary)
                                .fixedSize(horizontal: false, vertical: true)
                            if MusicRenderer.isAvailable {
                                Button("Set up in Models", action: showModels)
                                    .buttonStyle(.studioSecondary)
                            }
                        }
                    }
                }
                SettingsRow("Studio controls") { StudioModePicker() }
                SettingsRow("New takes") {
                    VStack(alignment: .leading, spacing: 4) {
                        Toggle("Restore treble", isOn: Bindable(viewModel).restoreTreble)
                            .toggleStyle(.checkbox)
                        Text("Fill in missing high frequencies before saving. Full-range takes pass through unchanged.")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                }
            }
            SettingsSection("Apple Intelligence") {
                SettingsRow("Lyrics") {
                    IntelligenceStatusView(feature: .lyrics, status: .lyrics(intelligence.lyricAvailability))
                }
                SettingsRow("Covers") {
                    IntelligenceStatusView(feature: .covers, status: .covers(intelligence.coverCapability))
                }
                // Only where Apple Intelligence draws unattended: Image Playground's view controller needs you there.
                if intelligence.coverCapability.drawsUnattended {
                    SettingsRow("New takes") {
                        VStack(alignment: .leading, spacing: 4) {
                            Toggle("Make a cover for each new take", isOn: Bindable(viewModel).coverEachTake)
                                .toggleStyle(.checkbox)
                            Text("Apple Intelligence draws the cover while the take renders.")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }
                    }
                }
            }
            .task { await intelligence.refresh() }
            SettingsSection("Export") {
                SettingsRow("Default format") {
                    Picker("Default format", selection: Bindable(viewModel).defaultExportFormat) {
                        ForEach(AudioExportFormat.allCases.filter(\.isAvailable)) { format in
                            Text(format.title).tag(format)
                        }
                    }
                    .labelsHidden()
                    .tint(StudioPalette.ink)
                    .fixedSize()
                }
                if viewModel.defaultExportFormat != .wav {
                    SettingsRow(nil) {
                        Text(viewModel.defaultExportFormat == .stored
                             ? "Copies the take without re-encoding it. M4A takes carry their cover as artwork."
                             : "Takes with a cover carry it as their artwork.")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                }
            }
            SettingsSection("Performance") {
                SettingsRow("Use less memory") {
                    Toggle("Use less memory", isOn: Bindable(viewModel).lowMemoryMode)
                        .labelsHidden()
                        .toggleStyle(.switch)
                        .controlSize(.small)
                        // The model loads the other way for the next take; a render in progress keeps its own.
                        .onChange(of: viewModel.lowMemoryMode) { engine.unloadModels() }
                }
            }
            SettingsSection("Welcome") {
                SettingsRow("Welcome tour") {
                    Button("Replay the tour", action: replayTour)
                        .buttonStyle(.studioSecondary)
                }
            }
        }
    }

    /// What the selected model still needs, if anything.
    private var modelStep: String? {
        guard MusicRenderer.isAvailable else {
            return "Making new music needs macOS 27. Playback, your library and Mix work now."
        }
        guard !engine.selectedCustomModelMissing else { return nil }
        let request = ModelDownloadRequest(variant: viewModel.ditVariant, customModel: engine.activeCustomModel, engine: engine)
        if let name = request.downloadingName {
            return "Downloading " + name + ". Playback, your library and Mix work meanwhile."
        }
        if engine.activeDownloadID != nil {
            return "Another model is downloading. You can set up this one when it finishes."
        }
        if !engine.weightsExist {
            return "Download this model to make new music. Playback, your library and Mix work without it."
        }
        if engine.needsCoreAIPack {
            return engine.missingPackMessage + " Playback, your library and Mix work without it."
        }
        return nil
    }

    /// The tour is a sheet on the studio window, so that window comes forward
    /// (or opens) before the tour starts and Settings closes.
    private func replayTour() {
        let studio = Self.studioWindow { $0.isVisible || $0.isMiniaturized }
        if let studio {
            if studio.isMiniaturized { studio.deminiaturize(nil) }
            studio.makeKeyAndOrderFront(nil)
        } else {
            openWindow(id: CantisApp.studioWindowID)
        }
        engine.isOnboarding = true
        // Close Settings only once a studio window is on screen, or the app would quit with its last window.
        // If none appears, Settings stays open.
        Task { @MainActor in
            for _ in 0..<40 {
                if Self.studioWindow(where: \.isVisible) != nil {
                    dismiss()
                    return
                }
                try? await Task.sleep(for: .milliseconds(50))
            }
        }
    }

    private static func studioWindow(where matches: (NSWindow) -> Bool) -> NSWindow? {
        NSApp.windows.first { $0.identifier?.rawValue.hasPrefix(CantisApp.studioWindowID) == true && matches($0) }
    }
}

private struct ModelsSettingsPane: View {
    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 22) {
                ModelSetupCard()
                VStack(alignment: .leading, spacing: 8) {
                    Text("All models")
                        .font(.headline)
                        .accessibilityAddTraits(.isHeader)
                    ModelSettingsView()
                }
            }
            .padding(24)
        }
        .frame(width: settingsWidth, height: 620)
    }
}

private struct AdvancedSettingsPane: View {
    @Environment(SettingsViewModel.self) private var viewModel

    var body: some View {
        SettingsForm {
            SettingsSection("Generation defaults") {
                SettingsRow("Default starting point") {
                    Picker("Default starting point", selection: Bindable(viewModel).defaultMode) {
                        ForEach(GenerationMode.studioModes) { mode in
                            Text(mode.taskName).tag(mode)
                        }
                    }
                    .labelsHidden()
                    .tint(StudioPalette.ink)
                    .fixedSize()
                }
                SettingsRow("Default steps") {
                    Stepper(
                        "\(viewModel.defaultNumSteps)",
                        value: Bindable(viewModel).defaultNumSteps,
                        in: 1...viewModel.ditVariant.maxNumSteps
                    )
                    .monospacedDigit()
                    .fixedSize()
                }
                SettingsRow("Default schedule shift") {
                    StudioChips(label: "Default schedule shift", options: [1.0, 2.0, 3.0],
                                selection: Bindable(viewModel).defaultScheduleShift) {
                        $0.formatted(.number.precision(.fractionLength(1)))
                    }
                }
                SettingsRow("Default guidance") {
                    VStack(alignment: .leading, spacing: 4) {
                        HStack(spacing: 10) {
                            StudioSlider("Default guidance", value: Bindable(viewModel).defaultCfgScale, in: 1.0...20.0,
                                         valueText: String(format: "%.1f", viewModel.defaultCfgScale))
                                .frame(width: 160)
                            Text(String(format: "%.1f", viewModel.defaultCfgScale))
                                .font(.caption.monospacedDigit())
                                .foregroundStyle(.secondary)
                                .accessibilityHidden(true)
                        }
                        .disabled(!viewModel.ditVariant.respectsCFG)
                        Text(viewModel.ditVariant.respectsCFG
                             ? "How closely to follow the brief."
                             : "The " + viewModel.ditVariant.modelName + " sets its own guidance.")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                }
            }
            SettingsSection("Performance") {
                SettingsRow("Quantization") {
                    Text("FP16").foregroundStyle(.secondary)
                }
            }
        }
    }
}

// MARK: - Form builders

let settingsWidth: CGFloat = 620

/// A pane's column of sections at the Settings window's width.
struct SettingsForm<Content: View>: View {
    @ViewBuilder let content: Content

    var body: some View {
        VStack(alignment: .leading, spacing: 22) { content }
            .padding(24)
            .frame(width: settingsWidth, alignment: .topLeading)
            .fixedSize(horizontal: false, vertical: true)
    }
}

struct SettingsSection<Content: View>: View {
    let title: String
    let content: Content

    init(_ title: String, @ViewBuilder content: () -> Content) {
        self.title = title
        self.content = content()
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(title)
                .font(.headline)
                .accessibilityAddTraits(.isHeader)
            VStack(alignment: .leading, spacing: 12) { content }
                .padding(14)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(StudioPalette.panel, in: .rect(cornerRadius: 10))
                .overlay { RoundedRectangle(cornerRadius: 10).strokeBorder(StudioPalette.rule, lineWidth: 0.7) }
        }
    }
}

/// A label in the shared trailing-aligned column, then its control.
struct SettingsRow<Control: View>: View {
    let label: String?
    let control: Control

    init(_ label: String?, @ViewBuilder control: () -> Control) {
        self.label = label
        self.control = control()
    }

    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: 14) {
            Text(label ?? "")
                .frame(width: 170, alignment: .trailing)
                .accessibilityHidden(label == nil)
            control
                .frame(maxWidth: .infinity, alignment: .leading)
        }
    }
}

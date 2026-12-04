import SwiftUI

/// The panes of the Settings window. Other windows choose one before opening it.
enum SettingsPane: String {
    case general, models, advanced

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

    var body: some View {
        SettingsForm {
            SettingsSection("Generation", systemImage: "waveform") {
                SettingsRow("Music model") { MusicModelPicker(showsLabel: false) }
                if needsModelStep {
                    SettingsRow(nil) {
                        VStack(alignment: .leading, spacing: 6) {
                            Text(MusicRenderer.isAvailable
                                 ? "Needed to make new music. Playback, your library and Mix work without it."
                                 : "Making new music needs macOS 27. Playback, your library and Mix work now.")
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
            }
            SettingsSection("Export", systemImage: "square.and.arrow.up") {
                SettingsRow("Default format") {
                    Picker("Default format", selection: Bindable(viewModel).defaultExportFormat) {
                        ForEach(AudioExportFormat.allCases.filter(\.isAvailable)) { format in
                            Text(format.rawValue.uppercased()).tag(format)
                        }
                    }
                    .labelsHidden()
                    .fixedSize()
                }
            }
            SettingsSection("Performance", systemImage: "gauge.with.dots.needle.50percent") {
                SettingsRow("Use less memory") {
                    Toggle("Use less memory", isOn: Bindable(viewModel).lowMemoryMode)
                        .labelsHidden()
                        .toggleStyle(.switch)
                        .controlSize(.small)
                }
            }
            SettingsSection("Welcome", systemImage: "pianokeys") {
                SettingsRow("Welcome tour") {
                    Button("Replay the tour") { engine.isOnboarding = true }
                        .buttonStyle(.studioSecondary)
                }
            }
        }
    }

    private var needsModelStep: Bool {
        !MusicRenderer.isAvailable
            || (!engine.selectedCustomModelMissing && (!engine.weightsExist || engine.activeDownloadID != nil || !engine.hasCoreAIPack))
    }
}

private struct ModelsSettingsPane: View {
    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 22) {
                ModelSetupCard()
                VStack(alignment: .leading, spacing: 8) {
                    Label("All models", systemImage: "internaldrive")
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
            SettingsSection("Generation defaults", systemImage: "waveform") {
                SettingsRow("Default starting point") {
                    Picker("Default starting point", selection: Bindable(viewModel).defaultMode) {
                        ForEach(GenerationMode.studioModes) { mode in
                            Text(mode.taskName).tag(mode)
                        }
                    }
                    .labelsHidden()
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
                    Picker("Default schedule shift", selection: Bindable(viewModel).defaultScheduleShift) {
                        Text("1.0").tag(1.0)
                        Text("2.0").tag(2.0)
                        Text("3.0").tag(3.0)
                    }
                    .pickerStyle(.segmented)
                    .labelsHidden()
                    .frame(width: 160)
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
                             : "SFT and Base support adjustable guidance.")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                }
            }
            SettingsSection("Performance", systemImage: "gauge.with.dots.needle.50percent") {
                SettingsRow("Quantization") {
                    Text("FP16").foregroundStyle(.secondary)
                }
            }
        }
    }
}

// MARK: - Form builders

private let settingsWidth: CGFloat = 620

/// A pane's column of sections at the Settings window's width.
private struct SettingsForm<Content: View>: View {
    @ViewBuilder let content: Content

    var body: some View {
        VStack(alignment: .leading, spacing: 22) { content }
            .padding(24)
            .frame(width: settingsWidth, alignment: .topLeading)
            .fixedSize(horizontal: false, vertical: true)
    }
}

private struct SettingsSection<Content: View>: View {
    let title: String
    let systemImage: String
    let content: Content

    init(_ title: String, systemImage: String, @ViewBuilder content: () -> Content) {
        self.title = title
        self.systemImage = systemImage
        self.content = content()
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Label(title, systemImage: systemImage)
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
private struct SettingsRow<Control: View>: View {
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

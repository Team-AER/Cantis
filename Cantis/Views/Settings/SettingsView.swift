import SwiftUI

/// One form in the main window. Every label sits in a single right-aligned
/// column, so Easy and Advanced share an edge and Advanced only adds rows.
struct SettingsView: View {
    @Environment(SettingsViewModel.self) private var viewModel
    @Environment(NativeInferenceEngine.self) private var engine

    @State private var showModelSetup = false
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    private let labelWidth: CGFloat = 170

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 24) {
                StudioMasthead(lead: "Studio", accent: "settings.") {
                    Text("Choose a music model, how Cantis saves your tracks, and how much it shows.")
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                    StudioModePicker()
                } artwork: {
                    StudioInstrument(page: .settings)
                }
                Divider()
                VStack(alignment: .leading, spacing: 22) {
                    generationSection
                    exportSection
                    performanceSection
                    welcomeSection
                    if viewModel.advancedStudio {
                        section("Models", systemImage: "internaldrive") {
                            ModelSettingsView()
                        }
                        .transition(.asymmetric(insertion: .opacity.combined(with: .offset(y: -10)), removal: .opacity))
                    }
                }
                .frame(maxWidth: 720, alignment: .leading)
            }
            .animation(reduceMotion ? nil : .easeOut(duration: 0.18), value: viewModel.advancedStudio)
            .padding(.vertical, 24)
            .studioPageWidth()
        }
        .background(StudioPalette.backdrop)
        .sheet(isPresented: $showModelSetup) {
            ModelDownloadSheet(variant: viewModel.ditVariant, customModel: engine.activeCustomModel)
        }
    }

    // MARK: - Sections

    private var generationSection: some View {
        section("Generation", systemImage: "waveform") {
            row("Music model") { MusicModelPicker(showsLabel: false) }
            if needsModelStep {
                row(nil) { modelAction }
            }
            if viewModel.advancedStudio {
                row("Default starting point") {
                    Picker("Default starting point", selection: Bindable(viewModel).defaultMode) {
                        ForEach(GenerationMode.studioModes) { mode in
                            Text(mode.taskName).tag(mode)
                        }
                    }
                    .labelsHidden()
                    .fixedSize()
                }
                row("Default steps") {
                    Stepper(
                        "\(viewModel.defaultNumSteps)",
                        value: Bindable(viewModel).defaultNumSteps,
                        in: 1...viewModel.ditVariant.maxNumSteps
                    )
                    .monospacedDigit()
                    .fixedSize()
                }
                row("Default schedule shift") {
                    Picker("Default schedule shift", selection: Bindable(viewModel).defaultScheduleShift) {
                        Text("1.0").tag(1.0)
                        Text("2.0").tag(2.0)
                        Text("3.0").tag(3.0)
                    }
                    .pickerStyle(.segmented)
                    .labelsHidden()
                    .frame(width: 160)
                }
                row("Default guidance") {
                    VStack(alignment: .leading, spacing: 4) {
                        HStack(spacing: 10) {
                            Slider(value: Bindable(viewModel).defaultCfgScale, in: 1.0...20.0)
                                .frame(width: 160)
                                .accessibilityLabel("Default guidance")
                                .accessibilityValue(String(format: "%.1f", viewModel.defaultCfgScale))
                            Text(String(format: "%.1f", viewModel.defaultCfgScale))
                                .font(.caption.monospacedDigit())
                                .foregroundStyle(.secondary)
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
        }
    }

    private var needsModelStep: Bool {
        !MusicRenderer.isAvailable
            || (!engine.selectedCustomModelMissing && (!engine.weightsExist || engine.activeDownloadID != nil || !engine.hasCoreAIPack))
    }

    /// The next step for the selected model, when it still needs one.
    @ViewBuilder
    private var modelAction: some View {
        if !MusicRenderer.isAvailable {
            Text("Making new music needs macOS 27. Playback, your library and Mix work now.")
                .font(.callout).foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        } else if !engine.weightsExist || engine.activeDownloadID != nil {
            Button("Review model download…") { showModelSetup = true }
                .buttonStyle(.studioSecondary)
        } else {
            VStack(alignment: .leading, spacing: 6) {
                Text("Needed to make new music. Playback, your library and Mix work without it.")
                    .font(.callout).foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
                CoreAIPackInstallButton(replacing: false)
            }
        }
    }

    private var exportSection: some View {
        section("Export", systemImage: "square.and.arrow.up") {
            row("Default format") {
                Picker("Default format", selection: Bindable(viewModel).defaultExportFormat) {
                    ForEach(AudioExportFormat.allCases.filter(\.isAvailable)) { format in
                        Text(format.rawValue.uppercased()).tag(format)
                    }
                }
                .labelsHidden()
                .fixedSize()
            }
        }
    }

    private var performanceSection: some View {
        section("Performance", systemImage: "gauge.with.dots.needle.50percent") {
            if viewModel.advancedStudio {
                row("Quantization") {
                    Text("FP16").foregroundStyle(.secondary)
                }
            }
            row("Use less memory") {
                Toggle("Use less memory", isOn: Bindable(viewModel).lowMemoryMode)
                    .labelsHidden()
                    .toggleStyle(.switch)
                    .controlSize(.small)
            }
        }
    }

    private var welcomeSection: some View {
        section("Welcome", systemImage: "pianokeys") {
            row("Welcome tour") {
                Button("Replay the tour") { engine.isOnboarding = true }
                    .buttonStyle(.studioSecondary)
            }
        }
    }

    // MARK: - Form builders

    private func section<Content: View>(
        _ title: String,
        systemImage: String,
        @ViewBuilder content: () -> Content
    ) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            Label(title, systemImage: systemImage)
                .font(.headline)
                .accessibilityAddTraits(.isHeader)
            VStack(alignment: .leading, spacing: 12) {
                content()
            }
            .padding(14)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(StudioPalette.panel, in: .rect(cornerRadius: 10))
            .overlay { RoundedRectangle(cornerRadius: 10).strokeBorder(StudioPalette.rule, lineWidth: 0.7) }
        }
    }

    /// A label in the shared trailing-aligned column, then its control.
    private func row<Control: View>(_ label: String?, @ViewBuilder control: () -> Control) -> some View {
        HStack(alignment: .firstTextBaseline, spacing: 14) {
            Text(label ?? "")
                .frame(width: labelWidth, alignment: .trailing)
                .accessibilityHidden(label == nil)
            control()
                .frame(maxWidth: .infinity, alignment: .leading)
        }
    }
}

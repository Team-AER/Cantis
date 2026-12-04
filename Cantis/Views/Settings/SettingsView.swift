import SwiftUI

struct SettingsView: View {
    @Environment(SettingsViewModel.self) private var viewModel
    @Environment(NativeInferenceEngine.self) private var engine

    @State private var showModelSetup = false
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 20) {
                HStack {
                    StudioTitle(lead: "Studio", accent: "settings.", size: 32)
                    StudioInstrument(page: .settings).frame(width: 68, height: 36)
                    Spacer()
                    StudioModePicker()
                }
                Divider()
                Button("Replay the welcome tour", systemImage: "pianokeys") { engine.isOnboarding = true }
                    .buttonStyle(.borderless)
                if viewModel.advancedStudio {
                    ViewThatFits(in: .horizontal) {
                        HStack(alignment: .top, spacing: 24) {
                            leftColumn.frame(width: 370)
                            rightColumn.frame(minWidth: 330)
                        }
                        VStack(alignment: .leading, spacing: 22) { leftColumn; rightColumn }
                    }
                    .transition(.opacity)
                } else {
                    settingsCard("Generation", systemImage: "waveform") {
                        VStack(alignment: .leading, spacing: 12) {
                            MusicModelPicker()
                            if !MusicRenderer.isAvailable {
                                Text("Music generation needs macOS 27 and Core AI.")
                                    .font(.callout).foregroundStyle(.secondary)
                            } else if !engine.selectedCustomModelMissing && (!engine.weightsExist || engine.activeDownloadID != nil) {
                                Button("Review model download…") { showModelSetup = true }
                            } else if !engine.selectedCustomModelMissing && !engine.hasCoreAIPack {
                                CoreAIPackInstallButton(replacing: false)
                            }
                        }
                    }
                    exportCard
                    Toggle("Use less memory", isOn: Bindable(viewModel).lowMemoryMode)
                }
            }
            .animation(reduceMotion ? nil : .smooth(duration: 0.22), value: viewModel.advancedStudio)
            .frame(maxWidth: 900)
            .padding(28)
            .frame(maxWidth: .infinity)
        }
        .background(StudioPalette.backdrop)
        .sheet(isPresented: $showModelSetup) {
            ModelDownloadSheet(variant: viewModel.ditVariant, customModel: engine.activeCustomModel)
        }
    }

    // MARK: - Left Column

    private var leftColumn: some View {
        VStack(alignment: .leading, spacing: 16) {
            settingsCard("Performance", systemImage: "gauge.with.dots.needle.50percent") {
                VStack(spacing: 10) {
                    LabeledContent("Quantization") {
                        Text("FP16")
                            .foregroundStyle(.secondary)
                    }
                    Divider()
                    LabeledContent("Low-memory mode") {
                        Toggle("", isOn: Bindable(viewModel).lowMemoryMode)
                            .labelsHidden()
                    }

                }
            }

            settingsCard("Generation", systemImage: "waveform") {
                VStack(spacing: 10) {
                    LabeledContent("Default mode") {
                        Picker("", selection: Bindable(viewModel).defaultMode) {
                            ForEach(GenerationMode.studioModes) { mode in
                                Text(mode.displayName)
                                    .tag(mode)
                            }
                        }
                        .labelsHidden()
                        .frame(width: 220)
                    }
                    Divider()
                    LabeledContent("Default steps") {
                        Stepper(
                            "\(viewModel.defaultNumSteps)",
                            value: Bindable(viewModel).defaultNumSteps,
                            in: 1...viewModel.ditVariant.maxNumSteps
                        )
                        .fixedSize()
                    }
                    Divider()
                    LabeledContent("Default shift") {
                        Picker("", selection: Bindable(viewModel).defaultScheduleShift) {
                            Text("1.0").tag(1.0)
                            Text("2.0").tag(2.0)
                            Text("3.0").tag(3.0)
                        }
                        .pickerStyle(.segmented)
                        .labelsHidden()
                        .frame(width: 160)
                    }
                    Divider()
                    VStack(alignment: .leading, spacing: 4) {
                        LabeledContent("Default CFG scale") {
                            Slider(
                                value: Bindable(viewModel).defaultCfgScale,
                                in: 1.0...20.0
                            )
                            .frame(width: 160)
                            .disabled(!viewModel.ditVariant.respectsCFG)
                            Text(String(format: "%.1f", viewModel.defaultCfgScale))
                                .font(.caption.monospacedDigit())
                                .foregroundStyle(.secondary)
                                .frame(width: 32, alignment: .trailing)
                        }
                        if !viewModel.ditVariant.respectsCFG {
                            Text("SFT and Base support adjustable guidance.")
                                .font(.caption2)
                                .foregroundStyle(.secondary)
                        }
                    }
                }
            }

            exportCard

        }
    }

    private var exportCard: some View {
        settingsCard("Export", systemImage: "square.and.arrow.up") {
            LabeledContent("Default format") {
                Picker("", selection: Bindable(viewModel).defaultExportFormat) {
                    ForEach(AudioExportFormat.allCases.filter(\.isAvailable)) { format in
                        Text(format.rawValue.uppercased()).tag(format)
                    }
                }
                .labelsHidden()
                .frame(width: 100)
            }
        }
    }

    // MARK: - Right Column

    private var rightColumn: some View {
        VStack(alignment: .leading, spacing: 16) {
            GroupBox {
                ModelSettingsView()
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    // MARK: - Card Builder

    @ViewBuilder
    private func settingsCard<Content: View>(
        _ title: String,
        systemImage: String,
        @ViewBuilder content: () -> Content
    ) -> some View {
        GroupBox(
            label: Label(title, systemImage: systemImage)
                .font(.headline)
                .padding(.bottom, 4)
        ) {
            content()
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}

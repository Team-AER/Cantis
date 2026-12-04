import SwiftUI

struct ParameterControlsView: View {
    @Environment(GenerationViewModel.self) private var viewModel
    @Environment(SettingsViewModel.self) private var settings

    var body: some View {
        @Bindable var draft = viewModel
        let isLayer = draft.mode == .instrumentLayer
        let variant = isLayer ? .base : settings.ditVariant
        VStack(alignment: .leading, spacing: 15) {
            HStack {
                Text("Sampling controls")
                    .font(.title3.weight(.semibold))
                    .accessibilityAddTraits(.isHeader)
                Spacer()
                Button {
                    draft.resetParameters(using: settings)
                } label: {
                    Label("Reset", systemImage: "arrow.counterclockwise")
                }
                .buttonStyle(.borderless)
                .foregroundStyle(StudioPalette.ink)
                .help("Restore the default duration and sampling settings for the current model and mode.")
            }
            if !isLayer { MusicModelPicker() }
            LazyVGrid(columns: [GridItem(.adaptive(minimum: 205), spacing: 24, alignment: .leading)],
                      alignment: .leading, spacing: 18) {
                SliderControl(label: "Variation", value: $draft.variance, range: 0...1, unit: "")
                SliderControl(label: "Steps", value: Binding(
                    get: { Double(draft.numSteps) },
                    set: { draft.numSteps = Int($0.rounded()) }
                ), range: 1...Double(variant.maxNumSteps), unit: "", step: 1)
                if variant.respectsCFG {
                    SliderControl(label: "CFG scale", value: $draft.cfgScale, range: 1...20, unit: "")
                }
                VStack(alignment: .leading, spacing: 6) {
                    Text("Shift").font(.callout)
                    Picker("Schedule shift", selection: $draft.scheduleShift) {
                        ForEach([1.0, 2.0, 3.0], id: \.self) { shift in
                            Text(shift, format: .number.precision(.fractionLength(1))).tag(shift)
                        }
                    }
                    .pickerStyle(.segmented).labelsHidden()
                }
                VStack(alignment: .leading, spacing: 6) {
                    Text("Seed").font(.callout)
                    HStack {
                        TextField("Random", text: $draft.seedText)
                            .accessibilityLabel("Seed")
                            .textFieldStyle(.roundedBorder)
                            .onChange(of: draft.seedText) { _, newValue in
                                let digits = newValue.filter(\.isNumber)
                                if digits != newValue { draft.seedText = digits }
                            }
                        Button {
                            draft.randomizeSeed()
                        } label: {
                            Image(systemName: "dice")
                        }
                        .buttonStyle(.borderless)
                        .accessibilityLabel("Choose a random seed")
                        .help("Choose a random seed")
                    }
                }
            }
        }
        .padding(.vertical, 14)
        .overlay(alignment: .top) { Rectangle().fill(StudioPalette.rule).frame(height: 1) }
    }
}

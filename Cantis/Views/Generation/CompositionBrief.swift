import SwiftUI

struct CompositionBrief: View {
    let action: StudioAction
    var redraw = false
    let showSetup: () -> Void
    /// What the render is doing, set on the Length row between the chips and Generate so a render starting or
    /// ending never adds a row.
    var status: AnyView? = nil

    @Environment(GenerationViewModel.self) private var draft

    var body: some View {
        @Bindable var draft = draft
        VStack(alignment: .leading, spacing: 12) {
            ViewThatFits(in: .horizontal) {
                HStack(spacing: 12) {
                    heading
                    Spacer()
                    if !redraw { modePicker }
                }
                VStack(alignment: .leading, spacing: 8) {
                    heading
                    if !redraw { modePicker }
                }
            }
            StudioWritingField(
                label: promptCopy.label, placeholder: promptCopy.example,
                text: $draft.prompt, height: 84
            )
            .accessibilityIdentifier("prompt-editor")

            if !redraw && (draft.mode.requiresSourceAudio || draft.mode.requiresReferAudio) {
                AudioImportView()
            }
            ViewThatFits(in: .horizontal) {
                HStack(alignment: .center, spacing: 18) {
                    // The chips keep their one-line layout; the status takes what is left.
                    lengthControl.fixedSize(horizontal: true, vertical: false)
                    statusSlot(minimum: 120)
                    renderAction
                }
                VStack(alignment: .leading, spacing: 8) {
                    lengthControl
                    HStack(alignment: .center, spacing: 18) {
                        statusSlot(minimum: 0)
                        renderAction
                    }
                }
            }
            if !draft.mode.requiresSourceAudio && draft.duration > 240 {
                Text("Long tracks use more memory on your Mac.")
                    .font(.callout).foregroundStyle(.secondary)
            }
        }
    }

    /// The status takes the room between the chips and the action, or is a spacer when there is none.
    private func statusSlot(minimum: CGFloat) -> some View {
        Group {
            if let status { status } else { Color.clear.frame(height: 1) }
        }
        .frame(minWidth: status == nil ? 0 : minimum, maxWidth: .infinity, alignment: .leading)
    }

    private var renderAction: some View {
        StudioToolbarAction(action: action, generateTitle: redraw ? "Redraw" : "Generate", showSetup: showSetup)
            .buttonStyle(MacStudioButtonStyle(action == .cancel ? .secondary : .primary))
            .fixedSize()
    }

    private var promptCopy: (label: String, example: String) {
        switch draft.mode {
        case .text2music, .text2musicLM:
            ("Describe your music", "A gentle solo piano melody, slow and warm…")
        case .cover:
            ("How should your clip sound?", "Turn the melody into a slow jazz trio with upright bass…")
        case .repaint:
            ("Describe the change", redraw ? "Add a warm upright bass that follows the piano’s chords…" : "Let the drums drop away, then bring the bass back in…")
        case .instrumentLayer:
            ("Describe the part", draft.instrumentLayer == .bass
             ? "Warm plucked upright bass with soft, short notes…" : "Describe how the part should play with the original clip…")
        case .extract:
            ("Describe your new track", "A quiet instrumental with the warm tape texture of the reference…")
        }
    }

    private var heading: some View {
        Text(promptCopy.label).font(.title3.weight(.semibold)).fixedSize()
            .accessibilityAddTraits(.isHeader)
    }

    private var modePicker: some View {
        Picker("Starting point", selection: Bindable(draft).mode) {
            ForEach(GenerationMode.studioModes) { mode in
                Text(mode.taskName).tag(mode)
            }
        }
        .labelsHidden()
        .controlSize(.small)
        .fixedSize()
    }

    /// Length and model side by side, or stacked where the row is narrow.
    private var lengthControl: some View {
        ViewThatFits(in: .horizontal) {
            HStack(alignment: .center, spacing: 18) {
                length
                model
            }
            VStack(alignment: .leading, spacing: 8) {
                length
                model
            }
        }
    }

    @ViewBuilder private var length: some View {
        if draft.mode.requiresSourceAudio {
            Label(draft.sourceDuration.map { "Clip length · \(Int($0)) sec" } ?? "Length follows your clip", systemImage: "clock")
                .foregroundStyle(.secondary)
        } else {
            DurationSelector(duration: Bindable(draft).duration)
        }
    }

    /// An instrument layer always uses the Exploratory model, so there is nothing to choose.
    @ViewBuilder private var model: some View {
        if draft.mode != .instrumentLayer { ModelSelector() }
    }

}

/// The brief and lyric sheet use the same native editor and keyboard focus treatment.
/// Lyric ink (`lyricInk(_:phase:)`) can lie over the field; its text and placeholder step aside while it does.
struct StudioWritingField: View {
    let label: String
    let placeholder: String
    @Binding var text: String
    let height: CGFloat
    @FocusState private var focused: Bool
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.lyricInkCovers) private var inkCovers

    var body: some View {
        TextEditor(text: $text)
            .font(.system(size: 16))
            .scrollContentBackground(.hidden)
            // Apple's Writing Tools proofread and rewrite the brief and the lyrics; the lyric pen adds music's own.
            .writingToolsBehavior(.complete)
            .lyricInkConceals()
            .focused($focused)
            .accessibilityLabel(label)
            .padding(.horizontal, 11)
            .padding(.vertical, 12)
            .frame(maxWidth: .infinity, minHeight: height, maxHeight: height)
            .overlay(alignment: .topLeading) {
                if text.isEmpty && !inkCovers {
                    Text(placeholder)
                        .font(.system(size: 18, design: .serif).italic())
                        .foregroundStyle(.white.opacity(0.59))
                        .padding(.horizontal, 16).padding(.vertical, 12)
                        .allowsHitTesting(false)
                        .accessibilityHidden(true)
                }
            }
            .background {
                RoundedRectangle(cornerRadius: 11)
                    .fill(StudioPalette.panel)
            }
            .overlay {
                RoundedRectangle(cornerRadius: 11)
                    .strokeBorder(focused ? StudioPalette.ink : StudioPalette.rule,
                                  lineWidth: focused ? 1.5 : 1)
                    .allowsHitTesting(false)
            }
            .animation(reduceMotion ? nil : StudioMotion.hover, value: focused)
    }
}

/// The music model as chips beside Length: the same choice as Settings and the toolbar's model menu.
private struct ModelSelector: View {
    @Environment(SettingsViewModel.self) private var settings
    @Environment(NativeInferenceEngine.self) private var engine
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Namespace private var selection

    private var customModel: CustomModel? {
        settings.activeCustomModelID.flatMap { engine.customModels.model(id: $0) }
    }

    var body: some View {
        ViewThatFits(in: .horizontal) {
            HStack(spacing: 9) {
                title
                choices
            }
            VStack(alignment: .leading, spacing: 5) {
                title
                choices
            }
        }
        .accessibilityElement(children: .contain)
        .accessibilityLabel("Music model")
    }

    private var title: some View {
        Label("Model", systemImage: "dial.medium").font(.callout).foregroundStyle(.secondary).fixedSize()
    }

    private var choices: some View {
        StudioChipTray {
            ForEach(DiTVariant.studioChoices) { variant in
                StudioChip(selected: settings.activeCustomModelID == nil && settings.ditVariant == variant, highlight: selection) {
                    settings.selectModel(variant, engine: engine)
                } label: {
                    Text(variant.plainName).padding(.horizontal, 7)
                }
                .help(variant.summary)
            }
            if let customModel {
                StudioChip(selected: true, highlight: selection) {} label: {
                    Text(customModel.displayName).lineLimit(1).padding(.horizontal, 7)
                }
                .help("A custom model based on the " + customModel.baseVariant.modelName + ". Choose it again in Settings.")
            }
        }
        .disabled(!engine.canBeginModelOperation)
        .animation(reduceMotion ? nil : StudioMotion.select, value: settings.ditVariant)
        .accessibilityIdentifier("compose-model-chips")
    }
}

private struct DurationSelector: View {
    @Binding var duration: Double
    @State private var showExact = false
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Namespace private var selection

    private let options = [15, 30, 60, 120]
    private var isCustom: Bool { !options.contains(where: { Double($0) == duration }) }

    var body: some View {
        ViewThatFits(in: .horizontal) {
            HStack(spacing: 9) {
                title
                choices
            }
            VStack(alignment: .leading, spacing: 5) {
                title
                choices
            }
        }
        .accessibilityElement(children: .contain)
    }

    private var title: some View {
        Label("Length", systemImage: "clock").font(.callout).foregroundStyle(.secondary).fixedSize()
    }

    private var choices: some View {
        StudioChipTray {
            ForEach(options, id: \.self) { seconds in
                StudioChip(selected: Double(seconds) == duration, highlight: selection) {
                    duration = Double(seconds)
                } label: {
                    Text(seconds < 60 ? "\(seconds)s" : "\(seconds / 60)m")
                        .frame(minWidth: 28).padding(.horizontal, 3)
                }
                .accessibilityLabel("\(seconds) seconds")
            }
            StudioChip(selected: isCustom, highlight: selection) {
                showExact = true
            } label: {
                HStack(spacing: 3) {
                    Text(isCustom ? "\(Int(duration))s" : "Custom")
                    Image(systemName: "chevron.down").font(.system(size: 8, weight: .semibold))
                }
                .padding(.horizontal, 7)
            }
            .accessibilityLabel("Set exact length")
            .accessibilityValue("\(Int(duration)) seconds")
            .popover(isPresented: $showExact) {
                ExactDurationEditor(duration: $duration)
            }
        }
        .animation(reduceMotion ? nil : StudioMotion.select, value: duration)
    }
}

private struct ExactDurationEditor: View {
    @Binding var duration: Double
    @Environment(\.dismiss) private var dismiss
    @State private var seconds: String
    @FocusState private var editingLength: Bool

    init(duration: Binding<Double>) {
        self._duration = duration
        self._seconds = State(initialValue: String(Int(duration.wrappedValue)))
    }

    private var validDuration: Int? {
        guard let value = Int(seconds), (10...600).contains(value) else { return nil }
        return value
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 9) {
            Text("Track length").font(.headline)
            HStack {
                TextField("Seconds", text: $seconds)
                    .frame(width: 64)
                    .accessibilityLabel("Track length in seconds")
                    .focused($editingLength)
                    .onSubmit(apply)
                Stepper("Seconds", value: Binding(
                    get: { validDuration ?? Int(duration) },
                    set: { seconds = String($0) }
                ), in: 10...600)
                .labelsHidden()
                Text("seconds").foregroundStyle(.secondary)
            }
            HStack {
                Text("10–600 sec").font(.caption).foregroundStyle(.secondary)
                Spacer()
                Button("Apply", action: apply)
                    .keyboardShortcut(.defaultAction).disabled(validDuration == nil)
            }
        }
        .padding(14).frame(width: 190)
        .onAppear { editingLength = true }
    }

    private func apply() {
        guard let validDuration else { return }
        duration = Double(validDuration)
        dismiss()
    }
}

import SwiftUI

struct CompositionBrief: View {
    let action: StudioAction
    var redraw = false
    let showSetup: () -> Void

    @Environment(GenerationViewModel.self) private var draft
    @Environment(SettingsViewModel.self) private var settings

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
                HStack(spacing: 12) {
                    lengthControl
                    Spacer(minLength: 0)
                    renderAction
                }
                VStack(alignment: .leading, spacing: 8) {
                    lengthControl
                    renderAction.frame(maxWidth: .infinity, alignment: .trailing)
                }
            }
            if !draft.mode.requiresSourceAudio && draft.duration > 240 {
                Text("Long tracks use more memory on your Mac.")
                    .font(.callout).foregroundStyle(.secondary)
            }
        }
    }

    private var renderAction: some View {
        StudioToolbarAction(action: action, generateTitle: redraw ? "Redraw" : "Generate", showSetup: showSetup)
            .buttonStyle(.borderedProminent)
            .fixedSize()
    }

    private var promptCopy: (label: String, example: String) {
        switch draft.mode {
        case .text2music, .text2musicLM:
            ("Describe your music", "Warm piano, a brushed snare, a rainy Sunday afternoon…")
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
                Text(settings.advancedStudio ? mode.displayName : mode.taskName).tag(mode)
            }
        }
        .labelsHidden()
        .controlSize(.small)
        .fixedSize()
    }

    @ViewBuilder private var lengthControl: some View {
        if draft.mode.requiresSourceAudio {
            Label(draft.sourceDuration.map { "Clip length · \(Int($0)) sec" } ?? "Length follows your clip", systemImage: "clock")
                .foregroundStyle(.secondary)
        } else {
            DurationSelector(duration: Bindable(draft).duration)
        }
    }

}

/// The brief and lyric sheet use the same native editor and keyboard focus treatment.
struct StudioWritingField: View {
    let label: String
    let placeholder: String
    @Binding var text: String
    let height: CGFloat
    @FocusState private var focused: Bool
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        TextEditor(text: $text)
            .font(.system(size: 16))
            .scrollContentBackground(.hidden)
            .focused($focused)
            .accessibilityLabel(label)
            .padding(.horizontal, 11)
            .padding(.vertical, 12)
            .frame(maxWidth: .infinity, minHeight: height, maxHeight: height)
            .overlay(alignment: .topLeading) {
                if text.isEmpty {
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
                    .fill(LinearGradient(colors: [Color(white: 0.10), StudioPalette.panel],
                                         startPoint: .topLeading, endPoint: .bottomTrailing))
            }
            .overlay {
                RoundedRectangle(cornerRadius: 11)
                    .strokeBorder(focused ? StudioPalette.ink : StudioPalette.rule,
                                  lineWidth: focused ? 1.5 : 1)
                    .allowsHitTesting(false)
            }
            .animation(reduceMotion ? nil : .easeOut(duration: 0.16), value: focused)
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
        HStack(spacing: 1) {
            ForEach(options, id: \.self) { seconds in
                Button {
                    duration = Double(seconds)
                } label: {
                    Text(seconds < 60 ? "\(seconds)s" : "\(seconds / 60)m")
                        .frame(minWidth: 28).padding(.horizontal, 3)
                        .frame(height: 25)
                        .background { if Double(seconds) == duration { highlight } }
                        .contentShape(.rect)
                }
                .accessibilityLabel("\(seconds) seconds")
                .accessibilityAddTraits(Double(seconds) == duration ? .isSelected : [])
            }
            Button { showExact = true } label: {
                HStack(spacing: 3) {
                    Text(isCustom ? "\(Int(duration))s" : "Custom")
                    Image(systemName: "chevron.down").font(.system(size: 8, weight: .semibold))
                }
                .padding(.horizontal, 7).frame(height: 25)
                .background { if isCustom { highlight } }
                .contentShape(.rect)
            }
            .accessibilityLabel("Set exact length")
            .accessibilityValue("\(Int(duration)) seconds")
            .popover(isPresented: $showExact) {
                ExactDurationEditor(duration: $duration)
            }
        }
        .font(.caption.weight(.medium).monospacedDigit())
        .buttonStyle(.plain)
        .padding(2)
        .background(RoundedRectangle(cornerRadius: 7).fill(.white.opacity(0.06)))
        .fixedSize()
        .animation(reduceMotion ? nil : .smooth(duration: 0.21), value: duration)
    }

    private var highlight: some View {
        RoundedRectangle(cornerRadius: 5)
            .fill(StudioPalette.cobalt.opacity(0.52))
            .matchedGeometryEffect(id: "length", in: selection)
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

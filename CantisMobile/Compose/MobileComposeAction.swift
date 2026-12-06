import SwiftUI

/// The one next step Compose offers. The inline button, the dock and the ⌘↩ shortcut share it,
/// so they always agree on the title, the enabled state and what happens.
@MainActor
struct MobileComposeAction {
    let studio: MobileStudio

    private var mode: GenerationMode { studio.draft.mode }
    var isAudio: Bool { mode != .text2music }

    /// An audio mode without a usable recording. Choosing one comes before setting up a model.
    var missingAudio: Bool {
        guard mode.usesAudio else { return false }
        return !(studio.draft.selectedAudio?.isAvailable ?? false)
    }

    var needsSetup: Bool { !studio.installed && !missingAudio }

    var taskTitle: String {
        switch mode {
        case .repaint: "Redraw"
        case .cover: "Reimagine"
        case .extract: "Match sound"
        default: "Generate"
        }
    }

    var title: String { needsSetup ? "Set up model" : taskTitle }

    var symbol: String {
        if needsSetup { return "shippingbox" }
        return mode == .repaint ? "arrow.clockwise" : "waveform.badge.plus"
    }

    var accessibilityLabel: String {
        if needsSetup { return "Set up model" }
        return isAudio ? taskTitle : "Generate music"
    }

    var accessibilityHint: String {
        if waitsForLyrics { return "Available once the lyrics are written." }
        return needsSetup ? "Opens Models to install the required pack. Your draft is saved." : ""
    }

    /// Lyrics are being written into the draft: Generate waits until they are in, so the take sings them.
    var waitsForLyrics: Bool { studio.lyricsAreWriting?() == true }

    var isEnabled: Bool {
        guard studio.active == nil, !studio.importingAudio, !waitsForLyrics else { return false }
        return needsSetup || studio.canGenerate
    }

    /// The model the draft will use, for the dock and the masthead status.
    var modelName: String { studio.profile.variant.plainName }

    func perform(openModels: () -> Void) {
        guard isEnabled else { return }
        // A tag still being typed belongs to the brief that is about to render.
        studio.commitPendingTag()
        if needsSetup { openModels() } else { studio.start() }
    }
}

/// Primary capsule for the Compose next step.
struct MobileComposeActionButton: View {
    let action: MobileComposeAction
    var fullWidth = false
    /// Whether this copy answers ⌘↩. Only the live copy does, so the shortcut never needs a hidden button
    /// of its own, which the accessibility tree would expose as a second primary action.
    var takesShortcut = false
    let run: () -> Void

    var body: some View {
        Button(action: run) {
            Label(action.title, systemImage: action.symbol)
                .frame(maxWidth: fullWidth ? .infinity : nil)
        }
        .buttonStyle(MobileStudioButtonStyle(.primary))
        .disabled(!action.isEnabled)
        .keyboardShortcut(takesShortcut ? KeyboardShortcut(.return, modifiers: .command) : nil)
        .accessibilityLabel(action.accessibilityLabel)
        .accessibilityHint(action.accessibilityHint)
    }
}

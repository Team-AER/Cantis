import SwiftUI

/// The take's length and model beside Reimagine, which offers to set up the model when none is installed, as
/// Compose's Generate does.
struct MobileRecordReimagineBar: View {
    let room: MobileRecordRoom
    let openModels: () -> Void
    /// Whether this copy answers ⌘↩.
    var takesShortcut = true

    @Environment(\.dynamicTypeSize) private var typeSize

    private var note: (text: String, fault: Bool)? {
        if let message = room.message ?? room.studio.recordMessage { return (message, true) }
        if room.needsSetup || room.recording == nil { return nil }
        if room.studio.installed && !MobileStudio.supportsInference { return ("Generate on a physical iPhone or iPad.", false) }
        return room.validationIssue.map { ($0, false) }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            if let note {
                Text(note.text)
                    .font(.footnote)
                    .foregroundStyle(note.fault ? AnyShapeStyle(StudioPalette.pink) : AnyShapeStyle(.secondary))
                    .fixedSize(horizontal: false, vertical: true)
                    .accessibilityIdentifier("record-note")
            }
            if typeSize.isAccessibilitySize {
                VStack(alignment: .leading, spacing: 10) {
                    summary
                    button(fullWidth: true)
                }
            } else {
                ViewThatFits(in: .horizontal) {
                    HStack(spacing: 12) {
                        summary
                        Spacer(minLength: 8)
                        button(fullWidth: false)
                    }
                    VStack(alignment: .leading, spacing: 10) {
                        summary
                        button(fullWidth: true)
                    }
                }
            }
        }
    }

    private var summary: some View {
        VStack(alignment: .leading, spacing: 2) {
            Text("Take length \(MobileRecordRoom.clock(room.takeSeconds))").monospacedDigit()
            // Without a model the button beside it says so.
            Text("\(room.modelName) model")
        }
        .font(.subheadline)
        .foregroundStyle(.secondary)
        .accessibilityElement(children: .combine)
    }

    private func button(fullWidth: Bool) -> some View {
        Button {
            Task { await room.reimagine(openModels: openModels) }
        } label: {
            HStack(spacing: 8) {
                if room.preparing {
                    ProgressView().tint(.white)
                } else {
                    Image(systemName: room.needsSetup ? "shippingbox" : "waveform.badge.plus")
                }
                Text(room.needsSetup ? "Set up model" : "Reimagine")
            }
            .padding(.horizontal, 10)
            .frame(maxWidth: fullWidth ? .infinity : nil)
            .frame(minHeight: 34)
        }
        .buttonStyle(MobileStudioButtonStyle(.primary))
        .disabled(!room.canReimagine)
        .keyboardShortcut(takesShortcut ? KeyboardShortcut(.return, modifiers: .command) : nil)
        .accessibilityHint(room.needsSetup ? "Opens Models to install the model. Your brief is kept." : "")
        .accessibilityIdentifier("record-reimagine")
    }
}


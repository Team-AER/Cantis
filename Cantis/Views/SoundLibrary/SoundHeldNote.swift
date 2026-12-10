import SwiftUI

/// Says why a sound stays on this Mac when the musician didn't ask it to: it came with the previous iCloud account,
/// or another device deleted it while this Mac had work iCloud never got. One action lets it sync again.
struct SoundHeldNote: View {
    let reason: SoundHeldReason
    var editable = true
    let letSync: () -> Void

    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: 12) {
            Image(systemName: glyph)
                .font(.body.weight(.medium))
                .foregroundStyle(StudioPalette.ink)
                .accessibilityHidden(true)
            Text(reason.explanation)
                .font(.callout).foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
                .frame(maxWidth: .infinity, alignment: .leading)
            Button(reason.action, systemImage: "icloud.and.arrow.up", action: letSync)
                .buttonStyle(.studioSecondary)
                .fixedSize()
                .disabled(!editable)
        }
        .padding(.horizontal, 16).padding(.vertical, 12)
        .background(StudioPalette.ink.opacity(0.08), in: .rect(cornerRadius: 12))
        .accessibilityElement(children: .contain)
    }

    private var glyph: String {
        switch reason {
        case .fromAnotherAccount: "person.crop.circle"
        case .keptAfterDeleteElsewhere: "laptopcomputer"
        }
    }
}

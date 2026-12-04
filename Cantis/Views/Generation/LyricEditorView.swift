import SwiftUI

struct LyricEditorView: View {
    @Binding var lyrics: String
    @Environment(SettingsViewModel.self) private var settings

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            StudioWritingField(label: "Lyrics", placeholder: "[Verse]\nWrite your lyrics here…",
                               text: $lyrics, height: 155)
            if settings.ditVariant.usesCFGDistillation && !lyrics.isEmpty {
                Text("For longer lyrics, the SFT model follows verses more closely.")
                    .font(.callout)
                    .foregroundStyle(.secondary)
            }
        }
    }
}

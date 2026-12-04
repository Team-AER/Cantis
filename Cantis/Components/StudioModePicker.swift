import SwiftUI

struct StudioModePicker: View {
    @Environment(SettingsViewModel.self) private var settings
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Namespace private var selection

    var body: some View {
        HStack(spacing: 1) {
            segment("Easy", icon: "waveform", advanced: false)
            segment("Advanced", icon: "slider.horizontal.3", advanced: true)
        }
        .padding(3)
        .background(Color(white: 0.1), in: Capsule())
        .overlay { Capsule().strokeBorder(StudioPalette.rule, lineWidth: 0.7) }
        .fixedSize()
        .animation(reduceMotion ? nil : .spring(duration: 0.32, bounce: 0.08), value: settings.advancedStudio)
        .accessibilityElement(children: .contain)
        .accessibilityLabel("Studio controls")
        .accessibilityIdentifier("studio-mode")
    }

    private func segment(_ title: String, icon: String, advanced: Bool) -> some View {
        let selected = advanced == settings.advancedStudio
        return Button {
            settings.advancedStudio = advanced
        } label: {
            Label(title, systemImage: icon)
                .font(.system(size: 11, weight: .semibold))
                .foregroundStyle(selected ? Color.black : Color(white: 0.77))
                .padding(.horizontal, 10)
                .frame(height: 23)
                .background {
                    if selected {
                        Capsule().fill(Color(white: 0.93)).matchedGeometryEffect(id: "selectedMode", in: selection)
                    }
                }
                .contentShape(Capsule())
        }
        .buttonStyle(.plain)
        .accessibilityAddTraits(selected ? .isSelected : [])
    }
}

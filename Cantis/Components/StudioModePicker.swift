import SwiftUI

struct StudioModePicker: View {
    @Environment(SettingsViewModel.self) private var settings

    var body: some View {
        StudioSwitch(label: "Studio controls", options: [
            .init(value: false, title: "Easy", icon: "waveform"),
            .init(value: true, title: "Advanced", icon: "slider.horizontal.3"),
        ], selection: Bindable(settings).advancedStudio, fontSize: 11)
        .accessibilityIdentifier("studio-mode")
    }
}

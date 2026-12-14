import SwiftUI

struct FlashAgreementButton: View {
    @Environment(SettingsViewModel.self) private var settings

    var body: some View {
        Button("I agree", action: settings.acceptFlashTerms)
            .accessibilityLabel("I agree to the Flash license and acceptable use policy")
            .accessibilityIdentifier("accept-flash-terms")
    }
}

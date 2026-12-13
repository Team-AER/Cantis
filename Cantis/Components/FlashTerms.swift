import SwiftUI

struct FlashTerms: View {
    @Environment(SettingsViewModel.self) private var settings

    var body: some View {
        HStack(spacing: 10) {
            Link("Flash license and acceptable use policy", destination: FlashCheckpoint.licenseURL)
                .font(.callout)
                .fixedSize(horizontal: false, vertical: true)
            if settings.needsFlashAgreement {
                Button("I agree", action: settings.acceptFlashTerms)
                    .accessibilityLabel("I agree to the Flash license and acceptable use policy")
                    .accessibilityIdentifier("accept-flash-terms")
            }
        }
    }
}

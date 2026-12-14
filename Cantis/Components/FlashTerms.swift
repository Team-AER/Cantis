import SwiftUI

struct FlashTerms: View {
    var body: some View {
        Link("Flash license and acceptable use policy", destination: FlashCheckpoint.licenseURL)
            .font(.callout)
            .fixedSize(horizontal: false, vertical: true)
    }
}

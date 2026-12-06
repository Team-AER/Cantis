import AppKit
import SwiftUI
import UniformTypeIdentifiers

/// A take's cover choices, for the player's Cover menu and Library's sleeve menu: make one with Apple Intelligence,
/// choose an image of your own, share the cover with the system share sheet, or go back to the printed sleeve.
struct TakeCoverMenuItems: View {
    let track: GeneratedTrack
    let actions: [TakeCoverAction]
    let perform: (TakeCoverAction) -> Void

    var body: some View {
        let made = actions.filter(\.usesIntelligence)
        let own = actions.filter { $0 == .chooseImage || $0 == .choosePhoto }
        ForEach(made, id: \.self) { item($0) }
        if !made.isEmpty && !own.isEmpty { Divider() }
        ForEach(own, id: \.self) { item($0) }
        if let cover = track.coverURL {
            Divider()
            ShareLink(item: cover, preview: SharePreview("\(track.title) cover", image: CoverPreview(url: cover))) {
                Label("Share Cover…", systemImage: "square.and.arrow.up")
            }
        }
        if actions.contains(.remove) {
            Divider()
            item(.remove)
        }
    }

    private func item(_ action: TakeCoverAction) -> some View {
        Button(action.title, systemImage: action.systemImage) { perform(action) }
    }
}

/// A cover file as the share sheet's preview image.
private struct CoverPreview: Transferable {
    let url: URL

    static var transferRepresentation: some TransferRepresentation {
        FileRepresentation(exportedContentType: .jpeg) { SentTransferredFile($0.url) }
    }
}

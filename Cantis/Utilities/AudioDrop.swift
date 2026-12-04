import SwiftUI
import UniformTypeIdentifiers

/// Audio files moving between Finder, Library and Mix.
enum AudioDrop {
    /// The file URLs whose content type is audio, in their original order.
    static func audioFiles(_ urls: [URL]) -> [URL] {
        urls.filter { url in
            guard url.isFileURL else { return false }
            let type = (try? url.resourceValues(forKeys: [.contentTypeKey]))?.contentType
                ?? UTType(filenameExtension: url.pathExtension)
            return type?.conforms(to: .audio) == true
        }
    }
}

extension View {
    /// Offers the audio file to drop targets such as Mix and Finder. Views without playable audio stay put.
    @ViewBuilder func audioDraggable<Preview: View>(_ url: URL?, @ViewBuilder preview: () -> Preview) -> some View {
        if let url {
            draggable(url, preview: preview)
        } else {
            self
        }
    }
}

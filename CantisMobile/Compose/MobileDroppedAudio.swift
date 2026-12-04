import CoreTransferable
import Foundation
import UniformTypeIdentifiers

/// Audio dropped on a Compose recording slot.
struct MobileDroppedAudio: Transferable {
    let url: URL
    /// A private copy that can go once Library has imported it.
    var isTemporaryCopy = false

    static var transferRepresentation: some TransferRepresentation {
        // Files and other apps hand over the audio itself, readable only while the import runs, so keep a copy.
        FileRepresentation(importedContentType: .audio) { received in
            let folder = URL.temporaryDirectory.appending(path: "Dropped audio", directoryHint: .isDirectory)
                .appending(path: UUID().uuidString, directoryHint: .isDirectory)
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            let copy = folder.appending(component: received.file.lastPathComponent, directoryHint: .notDirectory)
            try FileManager.default.copyItem(at: received.file, to: copy)
            return Self(url: copy, isTemporaryCopy: true)
        }
        // Library sleeves offer the file URL of a take or recording already in the app.
        DataRepresentation(importedContentType: .fileURL) { data in
            guard let url = URL(dataRepresentation: data, relativeTo: nil), url.isFileURL,
                  UTType(filenameExtension: url.pathExtension)?.conforms(to: .audio) == true
            else { throw CocoaError(.fileReadUnsupportedScheme) }
            return Self(url: url)
        }
    }
}

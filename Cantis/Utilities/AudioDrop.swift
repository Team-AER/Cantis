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

    /// Whether a dragged item can be audio. A bare URL doesn't say what it points to, so it may be;
    /// an item that also declares images, movies or other content is audio only if it says so.
    static func mayBeAudio(_ provider: NSItemProvider) -> Bool {
        let types = provider.registeredContentTypes
        if types.contains(where: { $0.conforms(to: .audio) }) { return true }
        guard types.contains(where: { $0.conforms(to: .url) }) else { return false }
        return !types.contains { $0.conforms(to: .content) && !$0.conforms(to: .text) }
    }
}

extension UTType {
    /// Marks a recording dragged out of Library's own list.
    static let libraryRecording = UTType(exportedAs: "app.aer.cantis.library-recording")
}

/// A drop target for audio files. Drags that declare another kind of content are refused before
/// they highlight anything, and only the audio among the dropped files reaches `perform`. Takes and
/// recordings dragged from Library arrive as the library file itself, through a type only Cantis reads.
struct AudioDropDelegate: DropDelegate {
    /// What a drop target registers for: Library's own items and file URLs from Finder or elsewhere.
    static let types: [UTType] = [.libraryItem, .url]

    var enabled = true
    /// Recordings dragged from Library's list, which that list already holds.
    var refusesLibraryRecordings = false
    var targeted: (Bool) -> Void = { _ in }
    var hover: (CGPoint?) -> Void = { _ in }
    let perform: ([URL], CGPoint) -> Void

    func validateDrop(info: DropInfo) -> Bool {
        let valid = enabled && info.itemProviders(for: Self.types).contains(where: accepts)
        #if DEBUG
        DemoMouse.noteDrop(valid ? "validated" : "refused")
        #endif
        return valid
    }

    func accepts(_ provider: NSItemProvider) -> Bool {
        let types = provider.registeredContentTypes
        if refusesLibraryRecordings && types.contains(.libraryRecording) { return false }
        return types.contains(.libraryItem) || AudioDrop.mayBeAudio(provider)
    }

    func dropEntered(info: DropInfo) {
        #if DEBUG
        DemoMouse.noteDrop("entered")
        #endif
        targeted(true)
        hover(info.location)
    }

    func dropUpdated(info: DropInfo) -> DropProposal? {
        hover(info.location)
        return DropProposal(operation: .copy)
    }

    func dropExited(info: DropInfo) {
        targeted(false)
        hover(nil)
    }

    func performDrop(info: DropInfo) -> Bool {
        #if DEBUG
        DemoMouse.noteDrop("performed")
        #endif
        targeted(false)
        hover(nil)
        return deliver(info.itemProviders(for: Self.types), at: info.location)
    }

    /// The drop itself: the accepted items' files, filtered to audio, reach `perform`. Shared by `performDrop` and
    /// the Debug drop check, which hands it the same items a drag from Library puts on the pasteboard.
    @discardableResult
    func deliver(_ items: [NSItemProvider], at location: CGPoint) -> Bool {
        let providers = items.filter(accepts)
        guard enabled, !providers.isEmpty else { return false }
        Task { @MainActor in
            var urls: [URL] = []
            for provider in providers {
                if let url = await Self.fileURL(from: provider) { urls.append(url) }
            }
            let audio = AudioDrop.audioFiles(urls)
            if !audio.isEmpty { perform(audio, location) }
        }
        return true
    }

    /// The file a dropped item stands for: Library's own file for a Library item, or the item's file URL.
    @MainActor static func fileURL(from provider: NSItemProvider) async -> URL? {
        if provider.registeredContentTypes.contains(.libraryItem) {
            return await withCheckedContinuation { continuation in
                _ = provider.loadDataRepresentation(for: .libraryItem) { data, _ in
                    continuation.resume(returning: data.flatMap(LibraryDrag.libraryURL(from:)))
                }
            }
        }
        return await withCheckedContinuation { continuation in
            _ = provider.loadObject(ofClass: URL.self) { url, _ in continuation.resume(returning: url) }
        }
    }
}


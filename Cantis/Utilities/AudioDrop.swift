import AppKit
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
///
/// A Library drag is read from the drag pasteboard, not from `DropInfo`'s item providers. Its pasteboard item also
/// carries a file promise for Finder, and SwiftUI hands a drop target such an item as a provider that has no types
/// and cannot load the private one, so a provider-based check refuses every Library drag. `DropInfo` still reports
/// the private type, and during a drag session AppKit's dragging pasteboard is the system drag pasteboard, which
/// holds the item as Library wrote it.
struct AudioDropDelegate: DropDelegate {
    /// What a drop target registers for: Library's own items and file URLs from Finder or elsewhere.
    static let types: [UTType] = [.libraryItem, .url]

    var enabled = true
    /// Recordings dragged from Library's list, which that list already holds.
    var refusesLibraryRecordings = false
    /// Whether a drop here does anything. A target that only marks itself, such as a spring-loaded tab whose page
    /// holds the real targets, offers no operation, so the pointer promises nothing and letting go returns the sleeve.
    var takesDrops = true
    var targeted: (Bool) -> Void = { _ in }
    var hover: (CGPoint?) -> Void = { _ in }
    let perform: ([URL], CGPoint) -> Void

    func validateDrop(info: DropInfo) -> Bool {
        let valid = enabled && (info.hasItemsConforming(to: [.libraryItem])
            ? !libraryFiles(on: NSPasteboard(name: .drag)).isEmpty
            : info.itemProviders(for: Self.types).contains(where: accepts))
        #if DEBUG
        DemoMouse.noteDrop(valid ? "validated" : "refused")
        #endif
        return valid
    }

    /// The Library files on `pasteboard` this target takes: all of them, less recordings if it refuses those.
    func libraryFiles(on pasteboard: NSPasteboard) -> [URL] {
        LibraryDrag.items(on: pasteboard).filter { !(refusesLibraryRecordings && $0.isRecording) }.map(\.url)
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
        return DropProposal(operation: takesDrops ? .copy : .cancel)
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
        guard takesDrops else { return false }
        if info.hasItemsConforming(to: [.libraryItem]) {
            return deliverLibraryDrag(on: NSPasteboard(name: .drag), at: info.location)
        }
        return deliver(info.itemProviders(for: Self.types), at: info.location)
    }

    /// A Library drag let go here: the library files on `pasteboard`, filtered to audio, reach `perform`. Shared by
    /// `performDrop` and the Debug drop checks, which hand it a pasteboard holding what a Library drag writes.
    @discardableResult
    func deliverLibraryDrag(on pasteboard: NSPasteboard, at location: CGPoint) -> Bool {
        let audio = AudioDrop.audioFiles(libraryFiles(on: pasteboard))
        guard enabled, !audio.isEmpty else { return false }
        // After AppKit's drop callback returns, as a drop from Finder arrives.
        Task { @MainActor in perform(audio, location) }
        return true
    }

    /// A drop from Finder or another app: the accepted items' files, filtered to audio, reach `perform`.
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


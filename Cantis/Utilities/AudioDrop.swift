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

/// A drop target for audio files. Drags that declare another kind of content are refused before
/// they highlight anything, and only the audio among the dropped files reaches `perform`.
struct AudioDropDelegate: DropDelegate {
    var enabled = true
    var targeted: (Bool) -> Void = { _ in }
    var hover: (CGPoint?) -> Void = { _ in }
    let perform: ([URL], CGPoint) -> Void

    func validateDrop(info: DropInfo) -> Bool {
        enabled && info.itemProviders(for: [.url]).contains(where: AudioDrop.mayBeAudio)
    }

    func dropEntered(info: DropInfo) {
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
        targeted(false)
        hover(nil)
        let providers = info.itemProviders(for: [.url]).filter(AudioDrop.mayBeAudio)
        guard enabled, !providers.isEmpty else { return false }
        let location = info.location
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

    @MainActor private static func fileURL(from provider: NSItemProvider) async -> URL? {
        await withCheckedContinuation { continuation in
            _ = provider.loadObject(ofClass: URL.self) { url, _ in continuation.resume(returning: url) }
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

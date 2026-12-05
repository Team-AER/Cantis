import Foundation
import MediaPlayer
import SwiftUI
#if canImport(UIKit)
import UIKit
#else
import AppKit
#endif

/// Publishes one transport to the system's Now Playing surfaces (Control Centre, media keys, headphone
/// controls, and the Lock Screen for as long as the app keeps playing) and routes remote commands back to it.
///
/// Each transport owns a session. Starting playback claims the shared command centre for that session;
/// paused updates from a session that does not hold it are ignored, and `clear()` releases it.
@MainActor
final class NowPlayingSession {
    struct Item: Equatable {
        var title: String
        var artist: String?
        var duration: TimeInterval
        var elapsed: TimeInterval
        var isPlaying: Bool
    }

    /// Handlers return false when there is nothing to act on.
    struct Commands {
        var play: @MainActor () -> Bool
        var pause: @MainActor () -> Bool
        var toggle: @MainActor () -> Bool
        var seek: @MainActor (TimeInterval) -> Bool
    }

    private static weak var owner: NowPlayingSession?

    private let commands: Commands
    private var targets: [(command: MPRemoteCommand, token: Any)] = []
    private var artworkKey: String?
    private var artwork: MPMediaItemArtwork?
    private var published: Item?

    init(commands: Commands) {
        self.commands = commands
    }

    /// A transport that goes away while holding the system controls must not leave targets behind.
    isolated deinit {
        guard !targets.isEmpty else { return }
        release()
        MPNowPlayingInfoCenter.default().nowPlayingInfo = nil
    }

    var isActive: Bool { Self.owner === self }

    /// - Parameters:
    ///   - claim: Take the system controls from another session. Defaults to whether the item is playing.
    ///   - artworkKey: Identifies the artwork; `makeArtwork` runs only when the key changes.
    func update(_ item: Item, claim: Bool? = nil, artworkKey: String? = nil,
                makeArtwork: () -> MPMediaItemArtwork? = { nil }) {
        if !isActive {
            guard claim ?? item.isPlaying else { return }
            Self.owner?.release()
            Self.owner = self
            register()
        }
        let artworkChanged = artworkKey != self.artworkKey || (artworkKey != nil && artwork == nil)
        guard item != published || artworkChanged else { return }
        if artworkChanged {
            self.artworkKey = artworkKey
            artwork = artworkKey == nil ? nil : makeArtwork()
        }
        published = item
        var info = Self.info(for: item)
        if let artwork { info[MPMediaItemPropertyArtwork] = artwork }
        let center = MPNowPlayingInfoCenter.default()
        center.nowPlayingInfo = info
        #if os(macOS)
        center.playbackState = item.isPlaying ? .playing : .paused
        #endif
    }

    /// Nothing is loaded: drop the metadata and disable the remote commands this session registered.
    func clear() {
        guard isActive else { return }
        release()
        Self.owner = nil
        let center = MPNowPlayingInfoCenter.default()
        center.nowPlayingInfo = nil
        #if os(macOS)
        center.playbackState = .stopped
        #endif
    }

    static func info(for item: Item) -> [String: Any] {
        let duration = item.duration.isFinite ? max(0, item.duration) : 0
        let elapsed = item.elapsed.isFinite ? min(duration, max(0, item.elapsed)) : 0
        var info: [String: Any] = [
            MPMediaItemPropertyTitle: item.title,
            MPMediaItemPropertyPlaybackDuration: duration,
            MPNowPlayingInfoPropertyElapsedPlaybackTime: elapsed,
            MPNowPlayingInfoPropertyPlaybackRate: item.isPlaying ? 1.0 : 0.0,
            MPNowPlayingInfoPropertyDefaultPlaybackRate: 1.0,
            MPNowPlayingInfoPropertyMediaType: MPNowPlayingInfoMediaType.audio.rawValue
        ]
        if let artist = item.artist { info[MPMediaItemPropertyArtist] = artist }
        return info
    }

    /// Renders a SwiftUI print, such as a take's sleeve, as square artwork.
    static func artwork<Content: View>(side: CGFloat = 600, @ViewBuilder _ content: () -> Content) -> MPMediaItemArtwork? {
        let renderer = ImageRenderer(content: content().frame(width: side, height: side))
        renderer.scale = 1
        #if canImport(UIKit)
        guard let image = renderer.uiImage else { return nil }
        #else
        guard let image = renderer.nsImage else { return nil }
        #endif
        return artwork(image)
    }

    /// A take's generated cover file as artwork, or nil if it can't be read.
    static func artwork(contentsOf url: URL) -> MPMediaItemArtwork? {
        #if canImport(UIKit)
        guard let image = UIImage(contentsOfFile: url.path) else { return nil }
        #else
        guard let image = NSImage(contentsOf: url) else { return nil }
        #endif
        return artwork(image)
    }

    static func appIconArtwork() -> MPMediaItemArtwork? {
        #if canImport(UIKit)
        let icons = Bundle.main.object(forInfoDictionaryKey: "CFBundleIcons") as? [String: Any]
        let primary = icons?["CFBundlePrimaryIcon"] as? [String: Any]
        let names = [primary?["CFBundleIconName"] as? String].compactMap { $0 }
            + ((primary?["CFBundleIconFiles"] as? [String])?.reversed() ?? [])
        guard let image = names.lazy.compactMap({ UIImage(named: $0) }).first else { return nil }
        return artwork(image)
        #else
        return artwork(NSApplication.shared.applicationIconImage)
        #endif
    }

    #if canImport(UIKit)
    private static func artwork(_ image: UIImage) -> MPMediaItemArtwork {
        makeArtwork(ImageBox(image: image), size: image.size)
    }
    #else
    private static func artwork(_ image: NSImage) -> MPMediaItemArtwork {
        makeArtwork(ImageBox(image: image), size: image.size)
    }
    #endif

    /// MediaPlayer asks for the image on its own queue, so the handler must not inherit main-actor isolation.
    nonisolated private static func makeArtwork(_ box: ImageBox, size: CGSize) -> MPMediaItemArtwork {
        MPMediaItemArtwork(boundsSize: size) { @Sendable _ in box.image }
    }

    private func register() {
        let center = MPRemoteCommandCenter.shared()
        add(center.playCommand) { [weak self] in self?.commands.play() ?? false }
        add(center.pauseCommand) { [weak self] in self?.commands.pause() ?? false }
        add(center.togglePlayPauseCommand) { [weak self] in self?.commands.toggle() ?? false }
        let position = center.changePlaybackPositionCommand
        position.isEnabled = true
        let token = position.addTarget { @Sendable [weak self] event in
            guard let event = event as? MPChangePlaybackPositionCommandEvent else { return .commandFailed }
            let time = event.positionTime
            return Self.onMain { [weak self] in self?.commands.seek(time) ?? false }
        }
        targets.append((position, token))
    }

    private func add(_ command: MPRemoteCommand, _ handler: @escaping @MainActor @Sendable () -> Bool) {
        command.isEnabled = true
        let token = command.addTarget { @Sendable _ in Self.onMain(handler) }
        targets.append((command, token))
    }

    private func release() {
        published = nil
        for target in targets {
            target.command.removeTarget(target.token)
            target.command.isEnabled = false
        }
        targets.removeAll()
    }

    /// Remote commands arrive on the main thread in practice; hop there if they ever do not.
    nonisolated private static func onMain(_ body: @escaping @MainActor @Sendable () -> Bool) -> MPRemoteCommandHandlerStatus {
        if Thread.isMainThread {
            return MainActor.assumeIsolated { body() } ? .success : .noActionableNowPlayingItem
        }
        Task { @MainActor in _ = body() }
        return .success
    }
}

/// MPMediaItemArtwork may ask for its image off the main thread. The image is immutable once rendered.
private final class ImageBox: @unchecked Sendable {
    #if canImport(UIKit)
    let image: UIImage
    init(image: UIImage) { self.image = image }
    #else
    let image: NSImage
    init(image: NSImage) { self.image = image }
    #endif
}

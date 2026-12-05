import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers

/// A take whose album cover may be on disk. Mac takes (`GeneratedTrack`) and iPhone and iPad takes
/// (`RenderMeasurement`) both adopt it, so jackets, Now Playing and the cover tools share one notion of a take's cover.
protocol TakeCoverHolding {
    /// The cover image file, or nil when the take shows its procedural print.
    var coverURL: URL? { get }
}

/// A take's cover as a file kept beside the take's audio, never as data in a store.
///
/// - Mac: beside the take's audio file, named after it: `generated-<id>.cover-<token>.heic`. `GeneratedTrack` stores
///   the path the same way it stores its audio path (relative to the Generated folder, or absolute for older takes).
/// - iPhone and iPad: inside the take's folder, `cover-<token>.heic`; the folder goes when the take is deleted.
///
/// Covers are HEIC, encoded by ImageIO at the musician's Storage choice (`CoverQuality`). Where the system has no
/// HEIC encoder they are JPEG, and the name says which. Each new cover gets a fresh token, so caches and Now
/// Playing keyed by the URL never show the old image, and the previous file is removed only once the new one is
/// safely written.
enum TakeCoverFile {
    /// The largest a cover is ever stored, at High quality. Readers that want the full image ask for this.
    static let maximumSide = CoverQuality.high.maximumSide

    /// The image formats a cover file can be, by extension.
    static let extensions = ["heic", "jpg"]

    /// The name a new cover takes beside audio named `audioName` (or in a take folder when nil).
    static func newName(besideAudioNamed audioName: String?, token: String = randomToken(), fileExtension: String = "heic") -> String {
        guard let audioName, !audioName.isEmpty else { return "cover-\(token).\(fileExtension)" }
        let stem = (audioName as NSString).deletingPathExtension
        return "\(stem).cover-\(token).\(fileExtension)"
    }

    /// Whether `name` is a cover file this type wrote.
    static func isCover(named name: String) -> Bool {
        extensions.contains((name as NSString).pathExtension) && (name.hasPrefix("cover-") || name.contains(".cover-"))
    }

    /// The stored path for a cover named `coverName` that sits beside the audio stored as `audioPath`: relative when
    /// the audio's is, absolute when the audio's is.
    static func storedPath(forCoverNamed coverName: String, besideStoredAudioPath audioPath: String) -> String {
        let folder = (audioPath as NSString).deletingLastPathComponent
        return folder.isEmpty ? coverName : (folder as NSString).appendingPathComponent(coverName)
    }

    /// Writes `image` into `folder` under a new name and removes `replacing` once it is in place.
    @discardableResult
    static func write(_ image: CGImage, in folder: URL, besideAudioNamed audioName: String? = nil,
                      replacing old: URL? = nil, quality: CoverQuality = StoragePreferences.current.covers) throws -> URL {
        guard let data = encoded(image, quality: quality) else { throw CocoaError(.fileWriteUnknown) }
        return try write(data, in: folder, besideAudioNamed: audioName, replacing: old)
    }

    /// Writes an encoded cover's bytes as they are, as when undo puts an earlier cover back without re-encoding it.
    /// The name's extension follows the bytes: HEIC or JPEG.
    @discardableResult
    static func write(_ data: Data, in folder: URL, besideAudioNamed audioName: String? = nil,
                      replacing old: URL? = nil) throws -> URL {
        guard let kind = fileExtension(of: data) else { throw CocoaError(.fileWriteUnknown) }
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let destination = folder.appending(path: newName(besideAudioNamed: audioName, fileExtension: kind),
                                           directoryHint: .notDirectory)
        let staging = folder.appending(path: ".\(destination.lastPathComponent).partial", directoryHint: .notDirectory)
        defer { try? FileManager.default.removeItem(at: staging) }
        try data.write(to: staging, options: .atomic)
        try FileManager.default.moveItem(at: staging, to: destination)
        if let old, old.standardizedFileURL != destination.standardizedFileURL { remove(old) }
        return destination
    }

    /// Whether ImageIO can write HEIC here. Every Apple silicon Mac and recent iPhone and iPad can; a Simulator
    /// without a hardware HEVC encoder may not.
    static let canEncodeHEIC: Bool = {
        let types = CGImageDestinationCopyTypeIdentifiers() as? [String] ?? []
        guard types.contains(UTType.heic.identifier) else { return false }
        // The type can be listed without a working encoder; one tiny image proves it.
        guard let space = CGColorSpace(name: CGColorSpace.sRGB),
              let context = CGContext(data: nil, width: 16, height: 16, bitsPerComponent: 8, bytesPerRow: 0, space: space,
                                      bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue),
              let probe = context.makeImage() else { return false }
        return encode(probe, type: .heic, compression: 0.7) != nil
    }()

    /// A cover's bytes at `quality`: HEIC where ImageIO can encode it, JPEG otherwise, scaled to at most the
    /// quality's side.
    static func encoded(_ image: CGImage, quality: CoverQuality = StoragePreferences.current.covers) -> Data? {
        let scaled = downscaled(image, to: quality.maximumSide)
        if canEncodeHEIC, let heic = encode(scaled, type: .heic, compression: quality.compression) { return heic }
        // JPEG needs a little more quality than HEIC for the same look.
        return encode(scaled, type: .jpeg, compression: min(0.92, quality.compression + 0.1))
    }

    /// JPEG bytes of a cover file, for places that only take JPEG or PNG (an M4A's artwork). A JPEG cover's own
    /// bytes are returned unchanged.
    static func jpegData(of url: URL) -> Data? {
        guard let data = try? Data(contentsOf: url) else { return nil }
        if fileExtension(of: data) == "jpg" { return data }
        guard let image = load(url) else { return nil }
        return encode(image, type: .jpeg, compression: 0.9)
    }

    /// `heic` or `jpg` for cover bytes, read from their signature; nil for anything else.
    static func fileExtension(of data: Data) -> String? {
        if data.starts(with: [0xFF, 0xD8, 0xFF]) { return "jpg" }
        guard data.count >= 12 else { return nil }
        let box = String(decoding: data[data.startIndex + 4 ..< data.startIndex + 8], as: UTF8.self)
        let brand = String(decoding: data[data.startIndex + 8 ..< data.startIndex + 12], as: UTF8.self)
        return box == "ftyp" && ["heic", "heix", "mif1", "msf1", "heim", "heis"].contains(brand) ? "heic" : nil
    }

    private static func encode(_ image: CGImage, type: UTType, compression: Double) -> Data? {
        let data = NSMutableData()
        guard let output = CGImageDestinationCreateWithData(data, type.identifier as CFString, 1, nil) else { return nil }
        CGImageDestinationAddImage(output, image, [kCGImageDestinationLossyCompressionQuality: compression] as CFDictionary)
        return CGImageDestinationFinalize(output) ? data as Data : nil
    }

    /// Removes a cover file. A missing file is fine.
    static func remove(_ url: URL?) {
        guard let url, isCover(named: url.lastPathComponent) else { return }
        try? FileManager.default.removeItem(at: url)
    }

    /// Reads a cover, downsampled so its longer side is at most `maxPixelSize` when given.
    static func load(_ url: URL, maxPixelSize: Int? = nil) -> CGImage? {
        guard let source = CGImageSourceCreateWithURL(url as CFURL, [kCGImageSourceShouldCache: false] as CFDictionary) else {
            return nil
        }
        guard let maxPixelSize else { return CGImageSourceCreateImageAtIndex(source, 0, nil) }
        let options: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceShouldCacheImmediately: true,
            kCGImageSourceThumbnailMaxPixelSize: maxPixelSize,
        ]
        return CGImageSourceCreateThumbnailAtIndex(source, 0, options as CFDictionary)
    }

    static func randomToken() -> String {
        String(UUID().uuidString.replacing("-", with: "").prefix(8)).lowercased()
    }

    private static func downscaled(_ image: CGImage, to side: Int) -> CGImage {
        let longer = max(image.width, image.height)
        guard longer > side else { return image }
        let scale = Double(side) / Double(longer)
        let width = max(1, Int((Double(image.width) * scale).rounded()))
        let height = max(1, Int((Double(image.height) * scale).rounded()))
        guard let space = CGColorSpace(name: CGColorSpace.sRGB),
              let context = CGContext(data: nil, width: width, height: height, bitsPerComponent: 8, bytesPerRow: 0,
                                      space: space, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else { return image }
        context.interpolationQuality = .high
        context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
        return context.makeImage() ?? image
    }
}

/// Decoded covers for jackets, keyed by file URL. Cover files never change in place (each new cover has a new
/// name), so an entry stays valid for as long as its file exists.
final class TakeCoverImages: @unchecked Sendable {
    static let shared = TakeCoverImages()

    private let cache = NSCache<NSString, CGImage>()

    init() {
        cache.countLimit = 96
    }

    /// Forgets every decoded cover, for Clear caches.
    func removeAll() { cache.removeAllObjects() }

    /// A decoded image already in the cache, for drawing without a flash.
    func cached(_ url: URL, side: Int) -> CGImage? {
        cache.object(forKey: key(url, side))
    }

    /// Decodes a cover off the main thread at a size fit for `side` pixels.
    func image(_ url: URL, side: Int) async -> CGImage? {
        if let hit = cached(url, side: side) { return hit }
        let bucket = Self.bucket(side)
        let image = await Task.detached(priority: .userInitiated) {
            TakeCoverFile.load(url, maxPixelSize: bucket).map(Box.init)
        }.value?.image
        if let image { cache.setObject(image, forKey: key(url, side)) }
        return image
    }

    /// Sizes are rounded up to a few buckets so a list of jackets shares decodes.
    static func bucket(_ side: Int) -> Int {
        [128, 256, 512, 1024, 1536].first { $0 >= side } ?? 1536
    }

    private func key(_ url: URL, _ side: Int) -> NSString {
        "\(url.standardizedFileURL.path)#\(Self.bucket(side))" as NSString
    }

    private struct Box: @unchecked Sendable {
        let image: CGImage
    }
}

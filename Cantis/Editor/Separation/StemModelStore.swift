import CryptoKit
import Foundation

/// ArrayPress's MIT-licensed conversion of Meta's MIT-licensed HTDemucs.
/// https://huggingface.co/arraypress/stems-demucs (revision pinned below).
enum StemModelStore {
    static let asset = "stems-htdemucs-float32.aimodel"
    private static let revision = "fa4fdc9a42f22056055a046cf12c483f7558ca47"
    private static let manifest: [(name: String, bytes: Int, digest: String)] = [
        ("main.mlirb", 168_496_319, "aaa4ae78898df49d1e233c34aed076d475bcd97325f51418bb283fa64f042478"),
        ("main.hash", 32, "5ac006f582afa455547c8473b267f03309da03cc7db8e3d97bdd2d36ac3c3322"),
        ("metadata.json", 501, "abe4cdadeb06e49ca039bc58fe699c986620e30051e9c5d2f7c78fff66d2adb1")
    ]
    private static var bundled: URL? { Bundle.main.resourceURL?.appending(path: "Separation/" + asset) }
    private static var cached: URL { FileUtilities.modelDirectory.appending(path: "Separation/" + revision + "/" + asset) }

    private static var candidates: [URL] {
        [cached, bundled].compactMap { $0 }.filter { directory in
            manifest.allSatisfy { file in
                (try? directory.appending(path: file.name).resourceValues(forKeys: [.fileSizeKey]).fileSize) == file.bytes
            }
        }
    }

    static var installed: URL? { candidates.first }

    static func validate(_ directory: URL) throws {
        for file in manifest {
            let handle = try FileHandle(forReadingFrom: directory.appending(path: file.name))
            defer { try? handle.close() }
            var hash = SHA256()
            var count = 0
            while let bytes = try handle.read(upToCount: 1024 * 1024), !bytes.isEmpty {
                try Task.checkCancellation()
                hash.update(data: bytes)
                count += bytes.count
            }
            guard count == file.bytes,
                  hash.finalize().map({ String(format: "%02x", $0) }).joined() == file.digest else {
                throw StemSeparationError.invalidModel
            }
        }
    }

    /// Only called after the user chooses instrument separation. Keep a
    /// working model visible until its completed, verified replacement exists.
    static func prepare(progress: @escaping @Sendable (Double) -> Void) async throws -> URL {
        for directory in candidates {
            do { try validate(directory); return directory }
            catch is CancellationError { throw CancellationError() }
            catch { /* Repair an interrupted or damaged installation from its pinned revision. */ }
        }
        let manager = FileManager.default
        let destination = cached
        let parent = destination.deletingLastPathComponent()
        let staging = parent.appending(path: UUID().uuidString + ".aimodel")
        try manager.createDirectory(at: staging, withIntermediateDirectories: true)
        defer { try? manager.removeItem(at: staging) }
        let base = URL(string: "https://huggingface.co/arraypress/stems-demucs/resolve/" + revision + "/" + asset)!
        let total = manifest.reduce(0) { $0 + $1.bytes }
        var complete = 0
        for entry in manifest {
            try Task.checkCancellation()
            let start = complete
            let observer = DownloadProgress { bytes in progress(Double(start + min(entry.bytes, Int(bytes))) / Double(total)) }
            let (temporary, response) = try await URLSession.shared.download(from: base.appending(path: entry.name), delegate: observer)
            defer { try? manager.removeItem(at: temporary) }
            guard let http = response as? HTTPURLResponse, (200..<300).contains(http.statusCode) else {
                throw StemSeparationError.downloadFailed
            }
            try manager.moveItem(at: temporary, to: staging.appending(path: entry.name))
            complete += entry.bytes
        }
        try validate(staging)
        try Task.checkCancellation()
        if manager.fileExists(atPath: destination.path) {
            if (try? validate(destination)) != nil { return destination }
            _ = try manager.replaceItemAt(destination, withItemAt: staging)
        } else {
            do { try manager.moveItem(at: staging, to: destination) }
            catch { try validate(destination) } // A concurrent install may have finished first.
        }
        return destination
    }

    private final class DownloadProgress: NSObject, URLSessionDownloadDelegate {
        let report: @Sendable (Int64) -> Void
        init(_ report: @escaping @Sendable (Int64) -> Void) { self.report = report }
        func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask, didFinishDownloadingTo location: URL) {}
        func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask, didWriteData bytesWritten: Int64,
                        totalBytesWritten: Int64, totalBytesExpectedToWrite: Int64) { report(totalBytesWritten) }
    }
}

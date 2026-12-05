import Darwin
import Foundation

/// What Cantis keeps on disk, by kind, for the Storage settings. Shared by the Mac and the iPhone and iPad apps,
/// which each say where their kinds live.
enum StorageKind: String, CaseIterable, Identifiable, Sendable {
    case takes, covers, mixes, stems, recordings, soundVersions, soundTraining, caches, models

    var id: String { rawValue }

    var title: String {
        switch self {
        case .takes: "Takes"
        case .covers: "Covers"
        case .mixes: "Mixes"
        case .stems: "Stems"
        case .recordings: "Recordings"
        case .soundVersions: "Sound versions"
        case .soundTraining: "Sound training clips"
        case .caches: "Caches and logs"
        case .models: "Models"
        }
    }

    var systemImage: String {
        switch self {
        case .takes: "waveform"
        case .covers: "photo"
        case .mixes: "slider.horizontal.3"
        case .stems: "square.3.layers.3d.down.right"
        case .recordings: "mic"
        case .soundVersions: "tuningfork"
        case .soundTraining: "music.note.list"
        case .caches: "arrow.triangle.2.circlepath"
        case .models: "cpu"
        }
    }

    /// Models are large, fixed and managed in their own settings, so usage shows them apart from what the
    /// musician makes.
    var isModel: Bool { self == .models }
}

/// One kind's measured size.
struct StorageUsage: Identifiable, Equatable, Sendable {
    let kind: StorageKind
    let bytes: Int64
    var id: StorageKind { kind }
}

/// A file or folder Cantis no longer needs, found by a sweep, with why it can go.
struct StorageLeftover: Identifiable, Hashable, Sendable {
    let url: URL
    let bytes: Int64
    let reason: String
    var id: URL { url }
    var name: String { url.lastPathComponent }
}

/// Disk measurements with first-party `FileManager` resource values. Run them off the main thread: a large library
/// takes a moment to walk.
enum StorageMeter {
    private static let keys: Set<URLResourceKey> = [.isRegularFileKey, .totalFileAllocatedSizeKey, .fileAllocatedSizeKey]

    /// The space a file or folder actually takes on disk (`totalFileAllocatedSize`), its contents included.
    static func allocatedSize(of url: URL, excluding excluded: [URL] = [], where include: (URL) -> Bool = { _ in true }) -> Int64 {
        guard let values = try? url.resourceValues(forKeys: keys.union([.isDirectoryKey, .isSymbolicLinkKey])),
              values.isSymbolicLink != true else { return 0 }
        guard values.isDirectory == true else { return include(url) ? size(values) : 0 }
        let skipped = Set(excluded.map { $0.standardizedFileURL.path })
        guard let walker = FileManager.default.enumerator(at: url, includingPropertiesForKeys: Array(keys), options: [],
                                                          errorHandler: { _, _ in true }) else { return 0 }
        var total: Int64 = 0
        while let item = walker.nextObject() as? URL {
            if skipped.contains(item.standardizedFileURL.path) {
                walker.skipDescendants()
                continue
            }
            guard let values = try? item.resourceValues(forKeys: keys), values.isRegularFile == true, include(item) else { continue }
            total += size(values)
        }
        return total
    }

    private static func size(_ values: URLResourceValues) -> Int64 {
        Int64(values.totalFileAllocatedSize ?? values.fileAllocatedSize ?? 0)
    }

    /// Removes the oldest entries directly inside `folders` (by last access, then modification) until together they
    /// hold at most `limit` bytes. Returns the bytes freed. For caches only: anything here can be rebuilt.
    @discardableResult
    static func trim(_ folders: [URL], to limit: Int64) -> Int64 {
        let manager = FileManager.default
        var entries: [(url: URL, bytes: Int64, used: Date)] = []
        for folder in folders {
            let children = (try? manager.contentsOfDirectory(at: folder, includingPropertiesForKeys: [.contentAccessDateKey, .contentModificationDateKey])) ?? []
            for child in children {
                let values = try? child.resourceValues(forKeys: [.contentAccessDateKey, .contentModificationDateKey])
                let used = max(values?.contentAccessDate ?? .distantPast, values?.contentModificationDate ?? .distantPast)
                entries.append((child, allocatedSize(of: child), used))
            }
        }
        var total = entries.reduce(0) { $0 + $1.bytes }
        guard total > limit else { return 0 }
        var freed: Int64 = 0
        for entry in entries.sorted(by: { $0.used < $1.used }) where total > limit {
            guard (try? manager.removeItem(at: entry.url)) != nil else { continue }
            total -= entry.bytes
            freed += entry.bytes
        }
        return freed
    }

    /// Removes each item, returning how many went and the space they took. A missing item counts as gone.
    @discardableResult
    static func remove(_ leftovers: [StorageLeftover]) -> (count: Int, bytes: Int64) {
        var count = 0
        var bytes: Int64 = 0
        for leftover in leftovers {
            do {
                try FileManager.default.removeItem(at: leftover.url)
            } catch CocoaError.fileNoSuchFile {
            } catch {
                continue
            }
            count += 1
            bytes += leftover.bytes
        }
        return (count, bytes)
    }

    /// The contents of `folders` (the folders themselves stay), for Clear caches.
    @discardableResult
    static func empty(_ folders: [URL]) -> Int64 {
        var freed: Int64 = 0
        for folder in folders {
            for child in (try? FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)) ?? [] {
                let bytes = allocatedSize(of: child)
                if (try? FileManager.default.removeItem(at: child)) != nil { freed += bytes }
            }
        }
        return freed
    }

    /// Sizes for a byte count, as Settings shows them.
    static func format(_ bytes: Int64) -> String {
        ByteCountFormatter.string(fromByteCount: bytes, countStyle: .file)
    }
}

/// Scratch folders for work in progress: separation, tempo matching, comparisons and exports. Each carries the
/// owning process's ID, so a sweep at launch and quit can remove what a finished or crashed session left without
/// touching another running copy's work, or anything else in the shared temporary folder.
enum TemporaryWork {
    static let prefix = "Cantis-Work-"

    /// A new, empty folder for one piece of work. Remove it when done; the sweep catches it otherwise.
    static func folder(_ purpose: String, in base: URL = FileManager.default.temporaryDirectory) throws -> URL {
        let folder = base.appending(path: "\(prefix)\(getpid())-\(purpose)-\(UUID().uuidString)", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        return folder
    }

    /// A file name in the temporary folder for one piece of work, such as a clip handed to the music model.
    static func file(_ name: String, in base: URL = FileManager.default.temporaryDirectory) -> URL {
        base.appending(path: "\(prefix)\(getpid())-\(name)", directoryHint: .notDirectory)
    }

    /// Work items whose process has ended, or every one of this process's too when `includingOwn` (at quit).
    static func leftovers(in base: URL = FileManager.default.temporaryDirectory, includingOwn: Bool = false) -> [URL] {
        let children = (try? FileManager.default.contentsOfDirectory(at: base, includingPropertiesForKeys: nil)) ?? []
        return children.filter { child in
            let name = child.lastPathComponent
            guard name.hasPrefix(prefix), let pid = Int32(name.dropFirst(prefix.count).prefix { $0.isNumber }) else { return false }
            if pid == getpid() { return includingOwn }
            return !isRunning(pid)
        }
    }

    /// Removes leftover work items. Returns the bytes freed.
    @discardableResult
    static func sweep(in base: URL = FileManager.default.temporaryDirectory, includingOwn: Bool = false) -> Int64 {
        let items = leftovers(in: base, includingOwn: includingOwn).map {
            StorageLeftover(url: $0, bytes: StorageMeter.allocatedSize(of: $0), reason: "Unfinished work")
        }
        return StorageMeter.remove(items).bytes
    }

    private static func isRunning(_ pid: Int32) -> Bool {
        kill(pid, 0) == 0 || errno == EPERM
    }
}

/// Diagnostics reports are kept for a while and in a bounded number, newest first.
enum DiagnosticsRotation {
    static let keepCount = 20
    static let maximumAge: TimeInterval = 14 * 24 * 3600

    /// Removes reports beyond the newest `keepCount`, and any older than `maximumAge`.
    static func rotate(_ folder: URL, now: Date = .now) {
        let manager = FileManager.default
        let reports = ((try? manager.contentsOfDirectory(at: folder, includingPropertiesForKeys: [.contentModificationDateKey])) ?? [])
            .filter { $0.pathExtension == "json" }
            .map { ($0, (try? $0.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .distantPast) }
            .sorted { $0.1 > $1.1 }
        for (index, report) in reports.enumerated() where index >= keepCount || now.timeIntervalSince(report.1) > maximumAge {
            try? manager.removeItem(at: report.0)
        }
    }
}

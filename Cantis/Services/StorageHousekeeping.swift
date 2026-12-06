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
            // A measurement nobody waits for any more stops; its partial total is thrown away.
            if Task.isCancelled { return total }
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

    /// Removes the least recently used entries directly inside `folders` until together they hold at most `limit`
    /// bytes. Returns the bytes freed. An entry that is a folder (one compiled model, say) goes whole, and counts as
    /// used when anything inside it last was, so a folder holding a fresh file never goes before a stale one. For
    /// caches only: anything here can be rebuilt.
    @discardableResult
    static func trim(_ folders: [URL], to limit: Int64) -> Int64 {
        let manager = FileManager.default
        var entries: [(url: URL, bytes: Int64, used: Date)] = []
        for folder in folders {
            for child in (try? manager.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)) ?? [] {
                entries.append((child, allocatedSize(of: child), lastUse(of: child)))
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

    /// When `url` was last used: a file's newest access or modification date, or a folder's newest among the files
    /// inside it. A folder's own dates are used only when it holds no files: walking a folder (this walk included)
    /// refreshes them.
    static func lastUse(of url: URL) -> Date {
        let keys: Set<URLResourceKey> = [.isRegularFileKey, .contentAccessDateKey, .contentModificationDateKey]
        guard let values = try? url.resourceValues(forKeys: keys) else { return .distantPast }
        func used(_ values: URLResourceValues) -> Date {
            max(values.contentAccessDate ?? .distantPast, values.contentModificationDate ?? .distantPast)
        }
        if values.isRegularFile == true { return used(values) }
        var newest: Date?
        if let walker = FileManager.default.enumerator(at: url, includingPropertiesForKeys: Array(keys), options: [],
                                                       errorHandler: { _, _ in true }) {
            while let item = walker.nextObject() as? URL {
                guard let values = try? item.resourceValues(forKeys: keys), values.isRegularFile == true else { continue }
                newest = max(newest ?? .distantPast, used(values))
            }
        }
        return newest ?? values.contentModificationDate ?? .distantPast
    }

    /// Hidden staging files (`.name.partial…`) that an interrupted save left anywhere under `roots`, untouched for
    /// at least `age` seconds so a save still under way is never listed.
    static func unfinishedSaves(under roots: [URL], olderThan age: TimeInterval = 60, now: Date = .now) -> [URL] {
        let keys: [URLResourceKey] = [.isRegularFileKey, .isDirectoryKey, .contentModificationDateKey]
        var found: [URL] = []
        for root in roots {
            guard let walker = FileManager.default.enumerator(at: root, includingPropertiesForKeys: keys, options: [],
                                                              errorHandler: { _, _ in true }) else { continue }
            while let item = walker.nextObject() as? URL {
                let name = item.lastPathComponent
                guard name.hasPrefix("."), let values = try? item.resourceValues(forKeys: Set(keys)) else { continue }
                // A hidden folder is a delete or a staging area of its own, listed whole if at all.
                if values.isDirectory == true {
                    walker.skipDescendants()
                    continue
                }
                guard name.contains(".partial"), values.isRegularFile == true,
                      now.timeIntervalSince(values.contentModificationDate ?? now) >= age else { continue }
                found.append(item)
            }
        }
        return found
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
/// owning process's ID and the moment that process started, so a sweep at launch and quit can remove what a finished
/// or crashed session left without touching another running copy's work, or anything else in the shared temporary
/// folder. The start time tells a live owner from a later process that happens to reuse its ID.
enum TemporaryWork {
    static let prefix = "Cantis-Work-"

    /// This process's mark: `<pid>.<start in microseconds>`.
    static let ownMark = mark(pid: getpid(), started: startTime(of: getpid()) ?? 0)

    static func mark(pid: Int32, started: UInt64) -> String { "\(pid).\(started)" }

    /// A new, empty folder for one piece of work. Remove it when done; the sweep catches it otherwise.
    static func folder(_ purpose: String, in base: URL = FileManager.default.temporaryDirectory) throws -> URL {
        let folder = base.appending(path: "\(prefix)\(ownMark)-\(purpose)-\(UUID().uuidString)", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        return folder
    }

    /// A file name in the temporary folder for one piece of work, such as a clip handed to the music model.
    static func file(_ name: String, in base: URL = FileManager.default.temporaryDirectory) -> URL {
        base.appending(path: "\(prefix)\(ownMark)-\(name)", directoryHint: .notDirectory)
    }

    /// The process a work item's name says made it.
    static func owner(of name: String) -> (pid: Int32, started: UInt64)? {
        guard name.hasPrefix(prefix), let field = name.dropFirst(prefix.count).split(separator: "-", maxSplits: 1).first else {
            return nil
        }
        let fields = field.split(separator: ".")
        guard fields.count == 2, let pid = Int32(fields[0]), let started = UInt64(fields[1]) else { return nil }
        return (pid, started)
    }

    /// Work items whose process has ended, or every one of this process's too when `includingOwn` (at quit).
    static func leftovers(in base: URL = FileManager.default.temporaryDirectory, includingOwn: Bool = false) -> [URL] {
        let children = (try? FileManager.default.contentsOfDirectory(at: base, includingPropertiesForKeys: nil)) ?? []
        return children.filter { isLeftover($0.lastPathComponent, includingOwn: includingOwn) }
    }

    /// True when the work item named `name` belongs to no running process (or to this one, when `includingOwn`).
    static func isLeftover(_ name: String, includingOwn: Bool = false) -> Bool {
        guard let owner = owner(of: name) else { return false }
        if mark(pid: owner.pid, started: owner.started) == ownMark { return includingOwn }
        // A running process with that ID owns the work only if it started when the name says.
        if let started = startTime(of: owner.pid) { return started != owner.started }
        return !isRunning(owner.pid)
    }

    /// When the process started, in microseconds since 1970, or nil when it isn't running or can't be read.
    private static func startTime(of pid: Int32) -> UInt64? {
        var info = kinfo_proc()
        var size = MemoryLayout<kinfo_proc>.stride
        var name: [Int32] = [CTL_KERN, KERN_PROC, KERN_PROC_PID, pid]
        guard sysctl(&name, u_int(name.count), &info, &size, nil, 0) == 0, size > 0, info.kp_proc.p_pid == pid else { return nil }
        let start = info.kp_proc.p_un.__p_starttime
        return UInt64(start.tv_sec) * 1_000_000 + UInt64(start.tv_usec)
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

/// The caches an app can rebuild under its `Library/Caches`, found by name so nothing else there is touched.
enum AppCaches {
    /// The name an app's caches go under: its bundle ID, or the process name for an unbundled `swift run`.
    static var name: String { Bundle.main.bundleIdentifier ?? ProcessInfo.processInfo.processName }

    /// The app's own folder, where URL loading keeps its cache.
    static func own(in caches: URL, named name: String) -> URL {
        caches.appending(path: name, directoryHint: .isDirectory)
    }

    /// Core AI's compiled models. `AIModelCache.default`, which `AIModel(contentsOf:)` fills, keeps them in
    /// `coreai-cache/<OS build>/<app>/` under the process's own Caches folder (the container's when sandboxed), one
    /// folder per model asset, each holding one per set of options. Core AI documents no path; this is where it was
    /// seen writing on macOS 27.2. Removing an asset's folder only means the next load compiles it again. Folders left
    /// by an earlier OS build are never read again.
    static func compiledModels(in caches: URL, named name: String) -> [URL] {
        let root = caches.appending(path: "coreai-cache", directoryHint: .isDirectory)
        return ((try? FileManager.default.contentsOfDirectory(at: root, includingPropertiesForKeys: nil)) ?? [])
            .filter { !["sync", "tmp"].contains($0.lastPathComponent) }
            .map { $0.appending(path: name, directoryHint: .isDirectory) }
            .filter { FileManager.default.fileExists(atPath: $0.path) }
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

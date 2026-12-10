import Foundation
import Observation
import OSLog

/// Downloads a mobile model folder from Hugging Face in a background `URLSession`, so it keeps going while Cantis is
/// in the background or suspended, resumes after an interruption and reconnects after a relaunch.
///
/// Files arrive in a staging folder in Application Support, on the same volume as Documents. Each is checked
/// against the plan (`MobileModelFile.Check`) as it arrives and only then put in place, so a checked file is never
/// fetched again. When every file has passed, the folder is checked as a whole and moved into Documents in one step,
/// as the folder import does: Cantis never sees a partial installation.
///
/// One background session exists per process and identifier, which is why there is one shared instance.
@MainActor @Observable
final class MobileModelDownloads {
    enum Phase: Equatable {
        case downloading, checking, installing
        /// Nothing is running. The message says why and what to do.
        case stopped(String)
    }

    struct Activity: Equatable {
        let pack: MobilePack
        var phase: Phase
        /// Bytes downloaded, or bytes checked once only checking is left.
        var done: Int64
        var total: Int64

        var stoppedMessage: String? {
            if case let .stopped(message) = phase { return message }
            return nil
        }

        var fraction: Double? {
            guard total > 0, phase != .installing else { return nil }
            return min(1, max(0, Double(done) / Double(total)))
        }
    }

    private(set) var activity: Activity?
    /// Counts finished installations, so the pages showing what is installed can look again.
    private(set) var installs = 0

    static let shared = MobileModelDownloads()
    nonisolated static let sessionIdentifier = "app.aer.cantis.models"
    /// Where unfinished downloads wait, counted with the models in Storage.
    nonisolated static var standardRoot: URL {
        URL.applicationSupportDirectory.appending(path: "Model downloads", directoryHint: .isDirectory)
    }

    let folders: MobileModelDownloadFolders
    private let documents: URL
    private let identifier: String
    private let makePlan: @Sendable (MobilePack) throws -> [MobileModelFile]
    private let log = Logger(subsystem: "app.aer.cantis", category: "ModelDownload")

    @ObservationIgnored private var sizes: [MobilePack: Int64] = [:]
    @ObservationIgnored private var session: URLSession?
    @ObservationIgnored private var listener: Task<Void, Never>?
    @ObservationIgnored private var connected = false
    @ObservationIgnored private var plan: [MobileModelFile] = []
    /// Files in the staging folder or waiting to be checked: nothing more to download.
    @ObservationIgnored private var landed: Set<String> = []
    /// Files checked and in place.
    @ObservationIgnored private var verified: Set<String> = []
    @ObservationIgnored private var tasks: [String: URLSessionDownloadTask] = [:]
    @ObservationIgnored private var received: [String: Int64] = [:]
    /// Files the server answered with something other than the file.
    @ObservationIgnored private var refused: [String: Int] = [:]
    @ObservationIgnored private var hashed: Int64 = 0
    @ObservationIgnored private var checking: Task<Void, Never>?
    @ObservationIgnored private var installing = false
    @ObservationIgnored private var lastPublished = ContinuousClock.now
    @ObservationIgnored private var eventWaiters: [CheckedContinuation<Void, Never>] = []
    #if DEBUG
    @ObservationIgnored private var demo = false
    #endif

    init(root: URL = MobileModelDownloads.standardRoot, documents: URL = .documentsDirectory,
         identifier: String = MobileModelDownloads.sessionIdentifier,
         plan: @escaping @Sendable (MobilePack) throws -> [MobileModelFile] = { try $0.downloadPlan(.bundled()) }) {
        folders = MobileModelDownloadFolders(root: root)
        self.documents = documents
        self.identifier = identifier
        makePlan = plan
        #if DEBUG
        if identifier == Self.sessionIdentifier, let state = Self.demoState { stage(state) }
        #endif
    }

    /// The download size of `pack`, from the published file list.
    func bytes(for pack: MobilePack) -> Int64? {
        if let known = sizes[pack] { return known }
        let bytes = (try? makePlan(pack))?.reduce(0) { $0 + $1.bytes }
        sizes[pack] = bytes
        return bytes
    }

    var isActive: Bool { activity != nil }

    // MARK: Starting and stopping

    func download(_ pack: MobilePack) {
        #if DEBUG
        if demo { activity = Activity(pack: pack, phase: .downloading, done: 0, total: bytes(for: pack) ?? 0); return }
        #endif
        guard activity == nil || activity?.pack == pack, !pack.isPresent(in: documents) else { return }
        activity = Activity(pack: pack, phase: .downloading, done: activity?.done ?? 0, total: bytes(for: pack) ?? 0)
        do {
            if pack == .turbo && !MobilePack.sft.isPresent(in: documents) { throw MobileModelDownloadError.needsDetailed }
            guard !FileManager.default.fileExists(atPath: documents.appending(path: pack.rawValue).path) else {
                throw MobileModelDownloadError.incompleteFolder(pack)
            }
            plan = try makePlan(pack)
            try ensureJob(pack)
            scanDisk(pack)
            try ensureSpace()
            log.info("Downloading the \(pack.rawValue, privacy: .public) model")
            enqueueMissing(pack)
            publish(force: true)
            checkArrivals()
        } catch {
            stop(error)
        }
    }

    /// Continues a stopped download: checked files stay, and partly fetched files continue where they stopped.
    func resume() {
        guard let pack = activity?.pack else { return }
        #if DEBUG
        if demo { activity?.phase = .downloading; return }
        #endif
        refused = [:]
        activity?.phase = .downloading
        download(pack)
    }

    /// Stops the download and removes everything it fetched.
    func cancel() {
        #if DEBUG
        if demo { activity = nil; return }
        #endif
        guard let pack = activity?.pack else { return }
        log.info("Cancelled the \(pack.rawValue, privacy: .public) download")
        for task in tasks.values { task.cancel() }
        checking?.cancel()
        checking = nil
        tasks = [:]
        resetProgress()
        try? FileManager.default.removeItem(at: folders.job(pack))
        activity = nil
    }

    // MARK: Relaunch

    /// Picks up a download from an earlier launch: transfers still running in the system continue, ones stopped
    /// while Cantis was closed resume from their resume data, and files that arrived meanwhile are checked.
    func reconnect() async {
        #if DEBUG
        if demo { return }
        #endif
        guard !connected else { return }
        connected = true
        let session = ensureSession()
        let running = await session.allTasks
        guard let pack = MobilePack.allCases.first(where: { FileManager.default.fileExists(atPath: folders.marker($0).path) }),
              activity == nil, let plan = try? makePlan(pack), Self.jobMarker(for: plan) == (try? Data(contentsOf: folders.marker(pack))),
              !pack.isPresent(in: documents) else {
            // A finished, abandoned or outdated job: its leftovers go.
            if activity == nil {
                for task in running { task.cancel() }
                try? FileManager.default.removeItem(at: folders.root)
            }
            return
        }
        self.plan = plan
        for task in running {
            guard let download = task as? URLSessionDownloadTask, let (owner, path) = MobileModelSessionDelegate.parse(task.taskDescription),
                  owner == pack, plan.contains(where: { $0.path == path }), task.state == .running || task.state == .suspended else {
                task.cancel()
                continue
            }
            tasks[path] = download
            received[path] = task.countOfBytesReceived
        }
        activity = Activity(pack: pack, phase: .downloading, done: 0, total: plan.reduce(0) { $0 + $1.bytes })
        // Transfers the system stopped while Cantis was closed report back, with their resume data, once the session
        // exists again. Give them a moment so they resume rather than start over.
        try? await Task.sleep(for: .seconds(1))
        guard activity?.pack == pack else { return }
        log.info("Reconnected to the \(pack.rawValue, privacy: .public) download, \(self.tasks.count) transfers running")
        scanDisk(pack)
        do {
            try ensureSpace()
            enqueueMissing(pack)
        } catch {
            stop(error)
        }
        publish(force: true)
        checkArrivals()
    }

    /// The system woke Cantis to hand over finished transfers. Returns once it has delivered them.
    func handleBackgroundEvents() async {
        _ = ensureSession()
        Task { await reconnect() }
        Task {
            try? await Task.sleep(for: .seconds(25))
            finishEventWaiters()
        }
        await withCheckedContinuation { eventWaiters.append($0) }
    }

    private func finishEventWaiters() {
        let waiters = eventWaiters
        eventWaiters = []
        for waiter in waiters { waiter.resume() }
    }

    // MARK: Session

    private func ensureSession() -> URLSession {
        if let session { return session }
        let (stream, continuation) = AsyncStream.makeStream(of: MobileModelSessionDelegate.Event.self)
        let configuration = URLSessionConfiguration.background(withIdentifier: identifier)
        configuration.sessionSendsLaunchEvents = true
        // The musician asked for it: don't wait for the system's preferred moment.
        configuration.isDiscretionary = false
        let session = URLSession(configuration: configuration,
                                 delegate: MobileModelSessionDelegate(folders: folders, events: continuation),
                                 delegateQueue: nil)
        self.session = session
        listener = Task { [weak self] in
            for await event in stream { self?.handle(event) }
        }
        return session
    }

    private func enqueueMissing(_ pack: MobilePack) {
        let session = ensureSession()
        for file in plan where !landed.contains(file.path) && tasks[file.path] == nil {
            let resumeURL = folders.resumeData(pack, path: file.path)
            let task: URLSessionDownloadTask
            if let data = try? Data(contentsOf: resumeURL) {
                task = session.downloadTask(withResumeData: data)
                try? FileManager.default.removeItem(at: resumeURL)
            } else {
                task = session.downloadTask(with: file.url)
            }
            task.taskDescription = MobileModelSessionDelegate.describe(pack, file.path)
            task.countOfBytesClientExpectsToReceive = file.bytes
            tasks[file.path] = task
            task.resume()
        }
    }

    private func handle(_ event: MobileModelSessionDelegate.Event) {
        switch event {
        case .eventsFinished:
            finishEventWaiters()
            return
        case let .progress(pack, path, id, bytes):
            guard activity?.pack == pack, tasks[path]?.taskIdentifier == id else { return }
            received[path] = bytes
            publish()
        case let .arrived(pack, path, id, status, moved):
            guard activity?.pack == pack, tasks[path]?.taskIdentifier == id else { return }
            if moved {
                landed.insert(path)
                received[path] = nil
            } else {
                refused[path] = status
            }
        case let .completed(pack, path, id, failure, resumeData):
            if let resumeData, activity?.pack == pack, !landed.contains(path) {
                try? FileManager.default.createDirectory(at: folders.resumeFolder(pack), withIntermediateDirectories: true)
                try? resumeData.write(to: folders.resumeData(pack, path: path))
            }
            guard activity?.pack == pack, tasks[path]?.taskIdentifier == id else { return }
            tasks[path] = nil
            if let status = refused.removeValue(forKey: path) {
                stop(MobileModelDownloadError.server(status))
            } else if let failure {
                stop(MobileModelDownloadError.connection(failure))
            } else if !landed.contains(path) {
                stop(MobileModelDownloadError.connection("the file couldn’t be saved."))
            } else {
                checkArrivals()
            }
            publish(force: true)
        }
    }

    /// Stops every transfer, keeping what each has fetched, and says why.
    private func stop(_ error: any Error) {
        let message = error.localizedDescription
        log.error("Model download stopped: \(message, privacy: .public)")
        if let pack = activity?.pack {
            let resumeFolder = folders.resumeFolder(pack)
            for (path, task) in tasks {
                let target = folders.resumeData(pack, path: path)
                task.cancel(byProducingResumeData: { data in
                    guard let data else { return }
                    try? FileManager.default.createDirectory(at: resumeFolder, withIntermediateDirectories: true)
                    try? data.write(to: target)
                })
            }
        }
        tasks = [:]
        received = [:]
        checking?.cancel()
        checking = nil
        installing = false
        activity?.phase = .stopped(message)
    }

    // MARK: Checking and installing

    private func checkArrivals() {
        guard checking == nil, let pack = activity?.pack, !installing else { return }
        checking = Task { [weak self] in
            await self?.runChecks(pack)
        }
    }

    private func runChecks(_ pack: MobilePack) async {
        let arrived = folders.arrived(pack)
        let folder = folders.folder(pack)
        while !Task.isCancelled {
            guard let file = plan.first(where: { file in
                landed.contains(file.path) && !verified.contains(file.path) && {
                    if case let .stageWeights(manifest) = file.check { return verified.contains(manifest) }
                    return true
                }()
            }) else { break }
            let source = arrived.appending(path: file.path)
            hashed = 0
            do {
                try await MobileModelCheck.verify(file, at: source, folder: folder) { bytes in
                    Task { @MainActor [weak self] in
                        guard let self, self.activity?.pack == pack else { return }
                        self.hashed = bytes
                        self.publish()
                    }
                }
                try Task.checkCancellation()
                let target = folder.appending(path: file.path)
                try FileManager.default.createDirectory(at: target.deletingLastPathComponent(), withIntermediateDirectories: true)
                try? FileManager.default.removeItem(at: target)
                try FileManager.default.moveItem(at: source, to: target)
                verified.insert(file.path)
                hashed = 0
                publish(force: true)
            } catch is CancellationError {
                return
            } catch {
                guard activity?.pack == pack else { return }
                try? FileManager.default.removeItem(at: source)
                landed.remove(file.path)
                checking = nil
                stop(error)
                publish(force: true)
                return
            }
        }
        checking = nil
        guard !Task.isCancelled, activity?.pack == pack else { return }
        if case .stopped = activity?.phase { return }
        if verified.count == plan.count {
            await install(pack)
        } else if plan.contains(where: { landed.contains($0.path) && !verified.contains($0.path) }) {
            checkArrivals()
        }
    }

    private func install(_ pack: MobilePack) async {
        installing = true
        publish(force: true)
        do {
            try await Self.install(pack, from: folders, plan: plan, into: documents)
            log.info("Installed the \(pack.rawValue, privacy: .public) model")
            try? FileManager.default.removeItem(at: folders.job(pack))
            installing = false
            resetProgress()
            activity = nil
            installs += 1
        } catch {
            stop(error)
        }
    }

    @concurrent private static func install(_ pack: MobilePack, from folders: MobileModelDownloadFolders,
                                            plan: [MobileModelFile], into documents: URL) async throws {
        var staged = folders.folder(pack)
        try MobileModelCheck.verifyFolder(staged, plan: plan)
        var values = URLResourceValues()
        values.isExcludedFromBackup = true
        try staged.setResourceValues(values)
        var destination = documents.appending(path: pack.rawValue, directoryHint: .isDirectory)
        if pack.isPresent(in: documents) { return }
        guard !FileManager.default.fileExists(atPath: destination.path) else { throw MobileModelDownloadError.incompleteFolder(pack) }
        try FileManager.default.moveItem(at: staged, to: destination)
        try? destination.setResourceValues(values)
    }

    // MARK: Bookkeeping

    private func ensureJob(_ pack: MobilePack) throws {
        let files = FileManager.default
        let marker = Self.jobMarker(for: plan)
        if (try? Data(contentsOf: folders.marker(pack))) != marker {
            // A job from another version of the file list can't be continued.
            try? files.removeItem(at: folders.job(pack))
        }
        for other in MobilePack.allCases where other != pack { try? files.removeItem(at: folders.job(other)) }
        try files.createDirectory(at: folders.folder(pack), withIntermediateDirectories: true)
        try files.createDirectory(at: folders.arrived(pack), withIntermediateDirectories: true)
        var root = folders.root
        var values = URLResourceValues()
        values.isExcludedFromBackup = true
        try root.setResourceValues(values)
        try marker.write(to: folders.marker(pack))
    }

    /// Names the exact files a job fetches, so a job is continued only with the same file list.
    nonisolated static func jobMarker(for plan: [MobileModelFile]) -> Data {
        Data(plan.map { "\($0.repo)@\($0.revision)/\($0.source) \($0.bytes)" }.joined(separator: "\n").utf8)
    }

    private func scanDisk(_ pack: MobilePack) {
        let files = FileManager.default
        verified = Set(plan.filter { files.fileExists(atPath: folders.folder(pack).appending(path: $0.path).path) }.map(\.path))
        let waiting = plan.filter { files.fileExists(atPath: folders.arrived(pack).appending(path: $0.path).path) }.map(\.path)
        landed = verified.union(waiting)
        for path in landed { tasks[path]?.cancel(); tasks[path] = nil }
    }

    private func ensureSpace() throws {
        let remaining = plan.filter { !landed.contains($0.path) }.reduce(Int64(0)) { $0 + $1.bytes - (received[$1.path] ?? 0) }
        guard remaining > 0, let free = MobileSetupFacts.freeBytes(in: documents), free < remaining else { return }
        throw MobileModelDownloadError.notEnoughSpace(needed: remaining, free: free)
    }

    private func resetProgress() {
        plan = []
        landed = []
        verified = []
        received = [:]
        refused = [:]
        hashed = 0
    }

    /// Recomputes progress. Byte counts arrive many times a second; the page hears them a few times a second.
    private func publish(force: Bool = false) {
        guard var next = activity else { return }
        let now = ContinuousClock.now
        guard force || now - lastPublished > .milliseconds(200) else { return }
        lastPublished = now
        let downloading = plan.contains { !landed.contains($0.path) }
        if case .stopped = next.phase {
            // Stays stopped, showing what has been fetched.
        } else if installing {
            next.phase = .installing
        } else {
            next.phase = downloading || plan.isEmpty ? .downloading : .checking
        }
        if next.phase == .checking {
            next.done = plan.filter { verified.contains($0.path) }.reduce(0) { $0 + $1.bytes } + hashed
        } else {
            next.done = plan.reduce(0) { $0 + (landed.contains($1.path) ? $1.bytes : min($1.bytes, received[$1.path] ?? 0)) }
        }
        if next != activity { activity = next }
    }

    // MARK: Interface checks

    #if DEBUG
    /// `--ui-model-download <downloading|checking|installing|stopped|fast>` shows the download in that state for UI
    /// tests and captures, without touching the network. `fast` is the Fast add-on downloading. Release builds have no such path.
    nonisolated static var demoState: String? {
        let arguments = ProcessInfo.processInfo.arguments
        guard let index = arguments.firstIndex(of: "--ui-model-download"), arguments.indices.contains(index + 1) else { return nil }
        return arguments[index + 1]
    }

    private func stage(_ state: String) {
        demo = true
        connected = true
        let total = bytes(for: .sft) ?? 0
        switch state {
        case "downloading": activity = Activity(pack: .sft, phase: .downloading, done: Int64(Double(total) * 0.36), total: total)
        case "checking": activity = Activity(pack: .sft, phase: .checking, done: Int64(Double(total) * 0.72), total: total)
        case "fast":
            let fast = bytes(for: .turbo) ?? 0
            activity = Activity(pack: .turbo, phase: .downloading, done: Int64(Double(fast) * 0.58), total: fast)
        case "installing": activity = Activity(pack: .sft, phase: .installing, done: total, total: total)
        case "stopped":
            activity = Activity(pack: .sft, phase: .stopped(MobileModelDownloadError.connection("The Internet connection appears to be offline.").localizedDescription),
                                done: Int64(Double(total) * 0.41), total: total)
        default: break
        }
    }
    #endif
}

/// The staging folders of a download. `<root>/<pack>/` holds a job: `job` names its file list, `<pack>/` the checked
/// files in the installed layout, `Arrived/` files waiting to be checked and `Resume/` the system's resume data.
struct MobileModelDownloadFolders: Sendable {
    let root: URL

    func job(_ pack: MobilePack) -> URL { root.appending(path: pack.rawValue, directoryHint: .isDirectory) }
    func marker(_ pack: MobilePack) -> URL { job(pack).appending(path: "job") }
    func folder(_ pack: MobilePack) -> URL { job(pack).appending(path: pack.rawValue, directoryHint: .isDirectory) }
    func arrived(_ pack: MobilePack) -> URL { job(pack).appending(path: "Arrived", directoryHint: .isDirectory) }
    func resumeFolder(_ pack: MobilePack) -> URL { job(pack).appending(path: "Resume", directoryHint: .isDirectory) }
    func resumeData(_ pack: MobilePack, path: String) -> URL {
        resumeFolder(pack).appending(path: path.replacingOccurrences(of: "/", with: "_"))
    }
}

/// Hears the background session. A finished file must leave the system's temporary location before the delegate
/// method returns, so it moves to the job's `Arrived` folder here; everything else goes to the main actor.
final class MobileModelSessionDelegate: NSObject, URLSessionDownloadDelegate, Sendable {
    enum Event: Sendable {
        case progress(MobilePack, String, task: Int, bytes: Int64)
        /// `moved` is false when the server answered with an error page, or the job is gone.
        case arrived(MobilePack, String, task: Int, status: Int, moved: Bool)
        case completed(MobilePack, String, task: Int, failure: String?, resumeData: Data?)
        case eventsFinished
    }

    let folders: MobileModelDownloadFolders
    let events: AsyncStream<Event>.Continuation

    init(folders: MobileModelDownloadFolders, events: AsyncStream<Event>.Continuation) {
        self.folders = folders
        self.events = events
    }

    static func describe(_ pack: MobilePack, _ path: String) -> String { pack.rawValue + "|" + path }

    static func parse(_ description: String?) -> (MobilePack, String)? {
        guard let parts = description?.split(separator: "|", maxSplits: 1), parts.count == 2,
              let pack = MobilePack(rawValue: String(parts[0])) else { return nil }
        let path = String(parts[1])
        guard !path.hasPrefix("/"), !path.split(separator: "/").contains("..") else { return nil }
        return (pack, path)
    }

    func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask, didFinishDownloadingTo location: URL) {
        guard let (pack, path) = Self.parse(downloadTask.taskDescription) else { return }
        let status = (downloadTask.response as? HTTPURLResponse)?.statusCode ?? 0
        var moved = false
        let files = FileManager.default
        if (200..<300).contains(status), files.fileExists(atPath: folders.marker(pack).path) {
            let target = folders.arrived(pack).appending(path: path)
            do {
                try files.createDirectory(at: target.deletingLastPathComponent(), withIntermediateDirectories: true)
                try? files.removeItem(at: target)
                try files.moveItem(at: location, to: target)
                moved = true
            } catch {}
        }
        events.yield(.arrived(pack, path, task: downloadTask.taskIdentifier, status: status, moved: moved))
    }

    func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask, didWriteData bytesWritten: Int64,
                    totalBytesWritten: Int64, totalBytesExpectedToWrite: Int64) {
        guard let (pack, path) = Self.parse(downloadTask.taskDescription) else { return }
        events.yield(.progress(pack, path, task: downloadTask.taskIdentifier, bytes: totalBytesWritten))
    }

    func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask, didResumeAtOffset fileOffset: Int64,
                    expectedTotalBytes: Int64) {
        guard let (pack, path) = Self.parse(downloadTask.taskDescription) else { return }
        events.yield(.progress(pack, path, task: downloadTask.taskIdentifier, bytes: fileOffset))
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: (any Error)?) {
        guard let (pack, path) = Self.parse(task.taskDescription) else { return }
        let failure = error as NSError?
        let resumeData = failure?.userInfo[NSURLSessionDownloadTaskResumeData] as? Data
        events.yield(.completed(pack, path, task: task.taskIdentifier,
                                failure: failure.map { $0.localizedDescription.hasSuffix(".") ? $0.localizedDescription : $0.localizedDescription + "." },
                                resumeData: resumeData))
    }

    func urlSessionDidFinishEvents(forBackgroundURLSession session: URLSession) {
        events.yield(.eventsFinished)
    }
}

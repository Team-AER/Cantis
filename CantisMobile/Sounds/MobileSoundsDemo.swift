#if DEBUG
import AVFoundation
import Foundation

/// A stand-in for the musician's iCloud, for simulators and UI tests, which have no iCloud account.
///
/// Launched with `--ui-demo-sounds <scene>`, Cantis keeps its sounds in a temporary library with its own settings,
/// and sound sync talks to this in-memory iCloud instead of CloudKit. A Mac has already put four sounds there, with
/// their recordings and versions. Everything else is the real engine: it fetches the sounds, downloads each one's
/// active versions, applies arrivals and reports failures exactly as it does with CloudKit. Scenes:
///
/// - `off`: sync off, the first visit. `not-in-build`: the same in a build without iCloud.
/// - `shelf`: synced, with one sound downloading slowly and one only in iCloud. `arrival`: then a new version
///   arrives from the Mac. `sound`: a sound's page.
/// - `compose` and `record`: a sound in use. `untuned`: Compose on Fast with a sound tuned only for Detailed
///   (launch with `--ui-demo-render` so Fast counts as installed). `not-here`: a sound whose version is only in iCloud.
/// - `storage-full`, `account-changed`, `not-signed-in`: what gets in the way. `storage`: Models' storage panel.
///
/// The file is compiled only in Debug builds, so Release cannot reach it.
enum MobileSoundsDemo {
    static let flag = "--ui-demo-sounds"

    enum Scene: String, CaseIterable {
        case off, notInBuild = "not-in-build", shelf, arrival, sound, compose, record, untuned, notHere = "not-here"
        case storageFull = "storage-full", accountChanged = "account-changed", notSignedIn = "not-signed-in", storage
        /// After an account switch the musician chose Sync with this account: the earlier sounds are held for theirs.
        case held
    }

    static var scene: Scene? {
        let arguments = ProcessInfo.processInfo.arguments
        guard let index = arguments.firstIndex(of: flag) else { return nil }
        guard arguments.indices.contains(index + 1) else { return .shelf }
        return Scene(rawValue: arguments[index + 1]) ?? .shelf
    }

    static var isEnabled: Bool { scene != nil }

    private static let prefix = "Cantis-Demo-Sounds-"
    private static let suite = "Cantis-Demo-Sounds"
    /// The demo's own iCloud, shared by the transport the engine makes and the scene that stages it.
    static let cloud = MobileDemoSoundCloud()

    /// The demo's sync: a temporary library and settings, and the in-memory iCloud. Nil without the flag.
    @MainActor static func makeSync() -> SoundSync? {
        guard let scene else { return nil }
        let files = FileManager.default
        for entry in (try? files.contentsOfDirectory(at: files.temporaryDirectory, includingPropertiesForKeys: nil)) ?? []
        where entry.lastPathComponent.hasPrefix(prefix) {
            try? files.removeItem(at: entry)
        }
        let root = files.temporaryDirectory.appending(path: prefix + UUID().uuidString, directoryHint: .isDirectory)
        let defaults = UserDefaults(suiteName: suite) ?? .standard
        defaults.removePersistentDomain(forName: suite)
        defaults.set(scene != .off && scene != .notInBuild, forKey: SoundSync.enabledKey)
        let cloud = cloud
        let transport: (@Sendable () -> any SoundSyncTransport)? = scene == .notInBuild ? nil : { @Sendable () -> any SoundSyncTransport in cloud }
        return SoundSync(store: SoundLibraryStore(root: root.appending(path: "Sounds", directoryHint: .isDirectory)),
                         folder: root.appending(path: "Sync", directoryHint: .isDirectory),
                         policy: .activeVersions, defaults: defaults, makeTransport: transport)
    }

    // MARK: The Mac's sounds

    struct Seeded: Sendable {
        var midnight = UUID(), felt = UUID(), guitar = UUID(), choir = UUID()
        var midnightDetailed = UUID(), midnightFast = UUID(), midnightOld = UUID()
        var feltDetailed = UUID(), guitarDetailed = UUID(), guitarFast = UUID(), choirFast = UUID()
        var arrival = UUID()
    }

    static let seeded = Seeded()

    /// Put the Mac's four sounds in the demo iCloud. Grandad's guitar downloads slowly, so the shelf shows it arriving.
    static func seed() async throws {
        let ids = seeded
        let day: TimeInterval = 86_400
        let now = Date()
        // Grandad's guitar's Detailed version takes minutes, so the shelf shows it on its way.
        await cloud.setDownloadSeconds([ids.guitarDetailed: 240])
        func version(_ id: UUID, _ number: Int, _ model: DiTVariant, note: String, age: TimeInterval, steps: Int,
                     clips: [SoundSourceClip]) -> SoundVersion {
            SoundVersion(id: id, name: SoundVersion.defaultName(number), note: note, number: number,
                         createdAt: now.addingTimeInterval(-age * day), steps: steps, learningRate: 1e-4, rank: 8, alpha: 16,
                         clips: clips.map { .init(id: $0.id, name: $0.originalName, caption: $0.caption) }, model: model)
        }
        func sound(_ id: UUID, _ name: String, clips: [(String, Double, String)], versions: (([SoundSourceClip]) -> [SoundVersion]),
                   active: [UUID], key: Int, megabytes: [UUID: Double], age: TimeInterval) async throws {
            var made: [SoundSourceClip] = []
            for (index, clip) in clips.enumerated() {
                let (data, checksum) = try tones(seconds: clip.1, key: key + index * 2)
                let value = SoundSourceClip(id: UUID(), originalName: clip.0 + ".wav", fileExtension: "wav", duration: clip.1,
                                            checksum: checksum, caption: clip.2, role: .training)
                made.append(value)
                await cloud.put(record(.clip, value.id, payload: try SoundSyncPayload.encode(value), sound: id, size: Int64(data.count)))
                await cloud.put(fileRecord(.clipFile, value.id, data: data, sound: id), asset: data)
            }
            let pressed = versions(made)
            var project = SoundProject(id: id, name: name, clips: [], updatedAt: now.addingTimeInterval(-age * day),
                                       versions: [], pressings: pressed.map(\.number).max() ?? 0)
            project.versions = pressed
            for version in active.reversed() { project.activate(version) }
            await cloud.put(record(.sound, id, payload: try SoundSyncPayload.soundPayload(project), sound: id, updatedAt: project.updatedAt))
            for value in pressed {
                let data = adapter(for: value, megabytes: megabytes[value.id] ?? 3)
                await cloud.put(record(.version, value.id, payload: try SoundSyncPayload.encode(value), sound: id, size: Int64(data.count)))
                await cloud.put(fileRecord(.versionFile, value.id, data: data, sound: id), asset: data)
            }
        }
        try await sound(ids.midnight, "Midnight tape",
                        clips: [("Upright, lid open", 42, "A close-miked piano with a soft, uneven pulse"),
                                ("Sustain pedal study", 65, ""), ("Left hand only", 38, ""), ("Tape hiss, room tone", 51, ""),
                                ("Felt on, soft", 47, ""), ("Slow arpeggios", 72, "")],
                        versions: { clips in [
                            version(ids.midnightDetailed, 3, .sft, note: "Longer tail, less hiss", age: 0.1, steps: 80, clips: clips),
                            version(ids.midnightFast, 2, .turbo, note: "Brighter top end", age: 4, steps: 60, clips: clips),
                            version(ids.midnightOld, 1, .turbo, note: "First one that felt right", age: 10, steps: 40, clips: Array(clips.prefix(4))),
                        ] }, active: [ids.midnightDetailed, ids.midnightFast], key: 57,
                        megabytes: [ids.midnightDetailed: 4.6, ids.midnightFast: 4.4, ids.midnightOld: 4.2], age: 0.1)
        try await sound(ids.felt, "Felt piano, room mic",
                        clips: [("Room mic, far", 24, "A felt piano in a small wooden room"), ("Close, hammers", 18, ""),
                                ("Una corda", 21, ""), ("Lullaby sketch", 30, "")],
                        versions: { clips in [version(ids.feltDetailed, 1, .sft, note: "", age: 6, steps: 60, clips: clips)] },
                        active: [ids.feltDetailed], key: 60, megabytes: [ids.feltDetailed: 3.8], age: 6)
        try await sound(ids.guitar, "Grandad’s nylon guitar",
                        clips: [("Porch, evening", 20, "An old nylon-string guitar, played slowly"), ("Thumb bass", 14, ""),
                                ("Harmonics", 12, ""), ("Rasgueado", 16, ""), ("Tuning up", 9, ""), ("Waltz", 26, ""),
                                ("Fingers on strings", 11, ""), ("Close, no reverb", 15, ""), ("Last chord", 8, "")],
                        versions: { clips in [
                            version(ids.guitarDetailed, 3, .sft, note: "Warmer, more wood", age: 0.5, steps: 120, clips: clips),
                            version(ids.guitarFast, 2, .turbo, note: "", age: 8, steps: 60, clips: clips),
                        ] }, active: [ids.guitarDetailed, ids.guitarFast], key: 52,
                        megabytes: [ids.guitarDetailed: 24, ids.guitarFast: 4], age: 0.5)
        try await sound(ids.choir, "Choir in the stairwell",
                        clips: [("Stairwell, top floor", 22, "Voices on a long concrete stairwell"), ("Hum", 16, ""),
                                ("Breath and room", 12, "")],
                        versions: { clips in [version(ids.choirFast, 1, .turbo, note: "Airy", age: 14, steps: 40, clips: clips)] },
                        active: [ids.choirFast], key: 64, megabytes: [ids.choirFast: 26], age: 14)
    }

    /// Version 4 of Midnight tape, made on the Mac and made active for Detailed there.
    static func pressArrival() async throws {
        let ids = seeded
        guard let header = await cloud.record(SoundSyncRecordID(.sound, ids.midnight)), let payload = header[.payload]?.data else { return }
        var project = try JSONDecoder().decode(SoundProject.self, from: payload)
        let version = SoundVersion(id: ids.arrival, name: "Version 4", note: "Warmer room, slower attack", number: 4, createdAt: .now,
                                   steps: 100, learningRate: 1e-4, rank: 8, alpha: 16, model: .sft)
        let data = adapter(for: version, megabytes: 4.8)
        await cloud.put(record(.version, version.id, payload: try SoundSyncPayload.encode(version), sound: ids.midnight, size: Int64(data.count)))
        await cloud.put(fileRecord(.versionFile, version.id, data: data, sound: ids.midnight), asset: data)
        project.versions = [version] + project.versions
        project.pressings = 4
        project.activate(version.id)
        project.versions = []
        await cloud.put(record(.sound, ids.midnight, payload: try SoundSyncPayload.soundPayload(project), sound: ids.midnight, updatedAt: .now))
    }

    private static func record(_ kind: SoundSyncRecordKind, _ id: UUID, payload: Data, sound: UUID, size: Int64? = nil,
                               updatedAt: Date? = nil) -> SoundSyncRecord {
        var record = SoundSyncRecord(id: SoundSyncRecordID(kind, id))
        record[.schema] = .int(SoundSyncPayload.schema)
        record[.payload] = .data(payload)
        record[.editedAt] = .date(updatedAt ?? .now)
        if kind != .sound { record[.sound] = .string(sound.uuidString) }
        if let updatedAt { record[.updatedAt] = .date(updatedAt) }
        if let size { record[.size] = .int(size) }
        return record
    }

    private static func fileRecord(_ kind: SoundSyncRecordKind, _ id: UUID, data: Data, sound: UUID) -> SoundSyncRecord {
        var record = SoundSyncRecord(id: SoundSyncRecordID(kind, id))
        record[.sha256] = .string(SoundSyncPayload.hash(data))
        record[.size] = .int(Int64(data.count))
        record[.sound] = .string(sound.uuidString)
        return record
    }

    /// A version file with a valid header and zeroed factors, about `megabytes` long. It can be listed, made active,
    /// downloaded and removed, but not rendered: its base identity matches no installed model.
    private static func adapter(for version: SoundVersion, megabytes: Double) -> Data {
        let metadata: [String: String] = [
            SoundVersionArchive.Key.format: SoundVersionArchive.adapterFormat, SoundVersionArchive.Key.model: version.modelName,
            SoundAdapter.baseIdentityKey: "demo", SoundVersionArchive.Key.rank: String(SoundTrainingRecipe.rank),
            SoundVersionArchive.Key.alpha: String(SoundTrainingRecipe.alpha), SoundVersionArchive.Key.steps: String(version.steps),
            SoundVersionArchive.Key.name: version.name,
        ]
        let floats = max(1, Int(megabytes * 1_048_576) / 4)
        let header: [String: Any] = [
            "__metadata__": metadata,
            "decoder.layers.0.selfAttn.qProj.loraA": ["dtype": "F32", "shape": [floats, 1], "data_offsets": [0, floats * 4]],
        ]
        var json = (try? JSONSerialization.data(withJSONObject: header, options: [.sortedKeys])) ?? Data()
        json.append(contentsOf: [UInt8](repeating: 0x20, count: (8 - json.count % 8) % 8))
        var data = Data()
        withUnsafeBytes(of: UInt64(json.count).littleEndian) { data.append(contentsOf: $0) }
        data.append(json)
        data.append(Data(count: floats * 4))
        return data
    }

    /// A few seconds of a plucked arpeggio as a 16 kHz mono WAV, and its SHA-256.
    private static func tones(seconds: Double, key: Int) throws -> (Data, String) {
        let rate = 16_000.0
        let count = Int(seconds * rate)
        let url = FileManager.default.temporaryDirectory.appending(path: "\(prefix)tone-\(UUID().uuidString).wav")
        defer { try? FileManager.default.removeItem(at: url) }
        let settings: [String: Any] = [AVFormatIDKey: kAudioFormatLinearPCM, AVSampleRateKey: rate, AVNumberOfChannelsKey: 1,
                                       AVLinearPCMBitDepthKey: 16, AVLinearPCMIsFloatKey: false, AVLinearPCMIsBigEndianKey: false]
        guard let format = AVAudioFormat(standardFormatWithSampleRate: rate, channels: 1),
              let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(count)),
              let samples = buffer.floatChannelData?[0] else { throw CocoaError(.fileWriteUnknown) }
        buffer.frameLength = AVAudioFrameCount(count)
        let notes = [0, 4, 7, 12, 7, 4]
        let length = 0.5
        for index in 0..<count {
            let time = Double(index) / rate
            let note = notes[Int(time / length) % notes.count]
            let local = time.truncatingRemainder(dividingBy: length)
            let frequency = 440 * pow(2, Double(key + note - 69) / 12)
            samples[index] = Float(0.25 * sin(2 * .pi * frequency * time) * exp(-4 * local))
        }
        do {
            let file = try AVAudioFile(forWriting: url, settings: settings)
            try file.write(from: buffer)
        }
        let data = try Data(contentsOf: url)
        return (data, SoundSyncPayload.hash(data))
    }
}

/// The demo's iCloud: one account's private database, in memory, behind the same transport protocol as CloudKit. It
/// keeps per-record change tags (a save must carry the tag the server has), a change feed, file assets fetched one at
/// a time with progress, an account that can sign out or switch, and a full storage plan.
actor MobileDemoSoundCloud: SoundSyncTransport {
    private struct Stored {
        var record: SoundSyncRecord
        var tag: Int
        var asset: Data?
        var sequence: Int
    }

    private struct SavedState: Codable {
        var pending: [SoundSyncPendingChange]
        var token: Int
        var user: String?
    }

    private var stored: [String: Stored] = [:]
    private var feed: [String: (sequence: Int, deleted: Bool)] = [:]
    private var sequence = 0
    private var nextTag = 0
    private(set) var account: String? = "demo-account"
    private var storageFull = false
    private var downloadSeconds: [UUID: Double] = [:]

    private var pending: [SoundSyncPendingChange] = []
    private var token = 0
    private var user: String?
    private weak var delegate: (any SoundSyncTransportDelegate)?
    private var started = false

    // MARK: The demo's controls

    func put(_ record: SoundSyncRecord, asset: Data? = nil) {
        var value = record
        value.asset = nil
        nextTag += 1
        sequence += 1
        stored[record.id.name] = Stored(record: value, tag: nextTag, asset: asset ?? stored[record.id.name]?.asset, sequence: sequence)
        feed[record.id.name] = (sequence, false)
    }

    func record(_ id: SoundSyncRecordID) -> SoundSyncRecord? { stored[id.name]?.record }
    func signIn(_ account: String?) { self.account = account }
    func fillStorage() { storageFull = true }
    func setDownloadSeconds(_ seconds: [UUID: Double]) { downloadSeconds.merge(seconds) { _, new in new } }

    private func present(_ value: Stored) -> SoundSyncRecord {
        var record = value.record
        record.systemFields = Data("tag:\(value.tag)".utf8)
        record.changeTag = String(value.tag)
        return record
    }

    private static func tag(of record: SoundSyncRecord) -> Int? {
        guard let data = record.systemFields, let text = String(data: data, encoding: .utf8), text.hasPrefix("tag:") else { return nil }
        return Int(text.dropFirst(4))
    }

    // MARK: SoundSyncTransport

    func account() async -> SoundSyncAccount {
        guard let account else { return .unavailable(.notSignedIn) }
        return .available(user: account)
    }

    func start(state: Data?, delegate: any SoundSyncTransportDelegate) async {
        if let state, let saved = try? JSONDecoder().decode(SavedState.self, from: state) {
            pending = saved.pending
            token = saved.token
            user = saved.user
        } else {
            pending = []
            token = 0
            user = account
        }
        self.delegate = delegate
        started = true
    }

    func stop() async { started = false }

    func add(_ changes: [SoundSyncPendingChange]) async {
        for change in changes where !pending.contains(change) { pending.append(change) }
    }

    func remove(_ changes: [SoundSyncPendingChange]) async { pending.removeAll { changes.contains($0) } }
    func pendingChanges() async -> [SoundSyncPendingChange] { pending }

    private func emitState() async {
        let state = SavedState(pending: pending, token: token, user: user)
        if let data = try? JSONEncoder().encode(state) { await delegate?.handle(.state(data)) }
    }

    /// Account changes are noticed when the device next talks to iCloud, as `CKSyncEngine` reports them.
    private func checkAccount() async throws {
        guard account != user, let delegate else {
            if account == nil { throw SoundSyncFailure.notSignedIn }
            return
        }
        let previous = user
        user = account
        token = 0
        switch (previous, account) {
        case (_, nil): await delegate.handle(.account(.signedOut))
        case (nil, let now?): await delegate.handle(.account(.signedIn(user: now)))
        case (_?, let now?): await delegate.handle(.account(.switched(to: now)))
        }
        if account == nil { throw SoundSyncFailure.notSignedIn }
    }

    func sendChanges() async throws {
        guard started else { return }
        try await checkAccount()
        guard started, let delegate else { return }
        await delegate.handle(.activity(.willSend))
        for _ in 0..<40 {
            guard started, !pending.isEmpty else { break }
            let before = pending
            let batch = await delegate.nextBatch(for: pending)
            guard !batch.isEmpty else { break }
            var saved: [SoundSyncRecord] = []
            var failed: [SoundSyncSendFailure] = []
            for record in batch.saves {
                let name = record.id.name
                if storageFull {
                    failed.append(.init(recordID: record.id, failure: .quotaExceeded))
                    continue
                }
                let incoming = Self.tag(of: record)
                if let existing = stored[name], incoming != existing.tag {
                    failed.append(.init(recordID: record.id, failure: .conflict, serverRecord: present(existing)))
                    continue
                }
                let asset = record.asset.flatMap { try? Data(contentsOf: $0) }
                var value = record
                value.asset = nil
                value.systemFields = nil
                value.changeTag = nil
                nextTag += 1
                sequence += 1
                stored[name] = Stored(record: value, tag: nextTag, asset: asset ?? stored[name]?.asset, sequence: sequence)
                feed[name] = (sequence, false)
                saved.append(present(stored[name]!))
            }
            var deleted: [SoundSyncRecordID] = []
            for id in batch.deletes {
                if stored.removeValue(forKey: id.name) != nil {
                    sequence += 1
                    feed[id.name] = (sequence, true)
                }
                deleted.append(id)
            }
            var done = Set(saved.map { SoundSyncPendingChange.save($0.id) })
            done.formUnion(deleted.map { SoundSyncPendingChange.delete($0) })
            // Failures that won't pass on a retry leave the queue; the engine parks or resends them itself.
            for failure in failed { done.insert(.save(failure.recordID)) }
            pending.removeAll { done.contains($0) }
            await delegate.handle(.sent(saved: saved, deleted: deleted, failedSaves: failed, failedDeletes: []))
            if pending == before && saved.isEmpty && deleted.isEmpty { break }
        }
        await delegate.handle(.activity(.didSend))
        await emitState()
    }

    func fetchChanges() async throws {
        guard started else { return }
        try await checkAccount()
        guard started, let delegate else { return }
        await delegate.handle(.activity(.willFetch))
        var modified: [SoundSyncRecord] = []
        var deleted: [SoundSyncRecordID] = []
        for (name, change) in feed.sorted(by: { $0.value.sequence < $1.value.sequence }) where change.sequence > token {
            guard let id = SoundSyncRecordID(name: name), id.zone == .library else { continue }
            if change.deleted { deleted.append(id) } else if let value = stored[name] { modified.append(present(value)) }
        }
        token = sequence
        if !modified.isEmpty || !deleted.isEmpty { await delegate.handle(.fetched(modified: modified, deleted: deleted)) }
        await delegate.handle(.activity(.didFetch))
        await emitState()
    }

    /// Every change already arrives through `fetchChanges`.
    func libraryChanges(since token: Data?) async throws -> SoundSyncLibraryChanges? { nil }

    func records(for ids: [SoundSyncRecordID]) async throws -> [SoundSyncRecord] {
        ids.compactMap { stored[$0.name].map(present) }
    }

    func download(_ id: SoundSyncRecordID, into folder: URL, discretionary: Bool,
                  progress: @escaping @Sendable (Double) -> Void) async throws -> SoundSyncRecord {
        guard account != nil else { throw SoundSyncFailure.notSignedIn }
        guard let value = stored[id.name], let data = value.asset else { throw SoundSyncFailure.missingOnServer }
        // A transfer at a believable pace: a second or two, or as long as the scene asks.
        let seconds = downloadSeconds[id.id] ?? 1.4
        let steps = max(20, Int(seconds * 4))
        for step in 1...steps {
            try await Task.sleep(for: .seconds(seconds / Double(steps)))
            progress(Double(step) / Double(steps))
        }
        let url = folder.appendingPathComponent(id.name)
        try data.write(to: url)
        var record = present(value)
        record.asset = url
        return record
    }
}
#endif

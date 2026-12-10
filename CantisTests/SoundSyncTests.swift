import Foundation
import Synchronization
import XCTest
@testable import Cantis

/// A clock the tests move by hand, so "which edit is newer" is decided by the test, not the scheduler.
final class SyncTestClock: Sendable {
    private let value = Mutex(Date(timeIntervalSinceReferenceDate: 800_000_000))
    var now: Date { value.withLock { $0 } }
    func advance(_ seconds: TimeInterval = 10) { value.withLock { $0 = $0.addingTimeInterval(seconds) } }
}

/// One simulated Mac, iPhone or iPad: its own library folder, sync folder and connection to the shared fake iCloud.
final class SyncTestDevice: @unchecked Sendable {
    let name: String
    let root: URL
    let store: SoundLibraryStore
    let policy: SoundSyncEngine.DownloadPolicy
    let cloud: FakeSoundCloud
    let clock: SyncTestClock
    private(set) var transport: FakeSoundTransport
    private(set) var engine: SoundSyncEngine

    let configure: @Sendable (inout SoundSyncEngine.Configuration) -> Void

    init(_ name: String, cloud: FakeSoundCloud, clock: SyncTestClock, policy: SoundSyncEngine.DownloadPolicy = .everything,
         configure: @escaping @Sendable (inout SoundSyncEngine.Configuration) -> Void = { _ in }) async {
        self.name = name
        self.cloud = cloud
        self.clock = clock
        self.policy = policy
        self.configure = configure
        root = FileManager.default.temporaryDirectory.appendingPathComponent("Cantis-sync-\(name)-\(UUID())", isDirectory: true)
        store = SoundLibraryStore(root: root.appendingPathComponent("Sounds"))
        transport = FakeSoundTransport(cloud: cloud, device: name)
        engine = Self.makeEngine(store: store, folder: root.appendingPathComponent("Sync"), policy: policy,
                                 clock: clock, transport: transport, configure: configure)
        await engine.activate(enabled: false)
    }

    private static func makeEngine(store: SoundLibraryStore, folder: URL, policy: SoundSyncEngine.DownloadPolicy,
                                   clock: SyncTestClock, transport: FakeSoundTransport,
                                   configure: (inout SoundSyncEngine.Configuration) -> Void) -> SoundSyncEngine {
        var configuration = SoundSyncEngine.Configuration(folder: folder, policy: policy)
        configuration.now = { clock.now }
        configure(&configuration)
        return SoundSyncEngine(store: store, configuration: configuration, makeTransport: { transport })
    }

    /// Quit and launch again: a new engine and connection, reading the same ledger and library.
    /// With `missesUnpushedChanges`, the new connection's own fetches see nothing, as on iPhone and iPad until a push.
    func relaunch(enabled: Bool = true, missesUnpushedChanges: Bool = false) async {
        await engine.shutdown()
        transport = FakeSoundTransport(cloud: cloud, device: name)
        await transport.setMissesUnpushedChanges(missesUnpushedChanges)
        engine = Self.makeEngine(store: store, folder: root.appendingPathComponent("Sync"), policy: policy,
                                 clock: clock, transport: transport, configure: configure)
        await engine.activate(enabled: enabled)
        await engine.settle()
    }

    func enable() async {
        await engine.setEnabled(true)
        await engine.settle()
    }

    func disable() async {
        await engine.setEnabled(false)
        await engine.settle()
    }

    /// Fetch, send and finish downloads.
    func sync() async {
        await engine.settle()
        await engine.syncNow()
        await engine.settle()
    }

    func settle() async { await engine.settle() }

    func sounds() async throws -> [SoundProject] { try await store.list().projects }
    func sound(_ id: UUID) async throws -> SoundProject { try await store.project(id) }
    func has(_ id: UUID) async -> Bool { (try? await store.project(id)) != nil }
    func snapshot() async -> SoundSyncSnapshot { await engine.snapshot() }
    func state(_ item: UUID) async -> SoundSyncItemState? { await engine.snapshot().items[item] }

    func cleanUp() async {
        await engine.shutdown()
        try? FileManager.default.removeItem(at: root)
    }
}

final class SoundSyncTests: XCTestCase {
    private var cloud: FakeSoundCloud!
    private var clock: SyncTestClock!
    private var devices: [SyncTestDevice] = []
    private var fixtures: [URL] = []

    override func setUp() async throws {
        cloud = FakeSoundCloud()
        clock = SyncTestClock()
    }

    override func tearDown() async throws {
        for device in devices { await device.cleanUp() }
        for url in fixtures { try? FileManager.default.removeItem(at: url) }
        devices = []
        fixtures = []
    }

    private func device(_ name: String, policy: SoundSyncEngine.DownloadPolicy = .everything, enabled: Bool = true,
                        configure: @escaping @Sendable (inout SoundSyncEngine.Configuration) -> Void = { _ in }) async -> SyncTestDevice {
        let device = await SyncTestDevice(name, cloud: cloud, clock: clock, policy: policy, configure: configure)
        devices.append(device)
        if enabled { await device.enable() }
        return device
    }

    // MARK: Fixtures

    private func recording(_ frequency: Double = 440, duration: Double = 0.5) throws -> URL {
        let url = try AudioFixtures.sineWave(frequency: frequency, duration: duration)
        fixtures.append(url)
        return url
    }

    /// A version file with a valid adapter header.
    static func adapterData(model: DiTVariant = .turbo, extra: [String: String] = [:]) throws -> Data {
        var metadata = SoundAdapter.header(for: model, checkpoint: false)
        metadata.merge(["baseIdentity": "test", "rank": "8", "alpha": "16.0", "steps": "40", "learningRate": "0.0001"]) { _, new in new }
        metadata.merge(extra) { _, new in new }
        let header: [String: Any] = [
            "__metadata__": metadata,
            "decoder.layers.0.selfAttn.qProj.loraA": ["dtype": "F32", "shape": [1, 1], "data_offsets": [0, 4]],
        ]
        var json = try JSONSerialization.data(withJSONObject: header)
        json.append(contentsOf: [UInt8](repeating: 0x20, count: (8 - json.count % 8) % 8))
        var data = Data()
        withUnsafeBytes(of: UInt64(json.count).littleEndian) { data.append(contentsOf: $0) }
        data.append(json)
        withUnsafeBytes(of: Float(0.5).bitPattern.littleEndian) { data.append(contentsOf: $0) }
        return data
    }

    /// Train a version on `device`, as the trainer publishes one: the file first, moved into place whole (sync may be
    /// reading the folder meanwhile), then the manifest commit.
    @discardableResult
    private func train(_ device: SyncTestDevice, sound: UUID, name: String = "", parent: UUID? = nil) async throws -> SoundVersion {
        let id = UUID()
        let url = device.store.versionURL(id, in: sound)
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try Self.adapterData(extra: ["trainingJobID": id.uuidString]).write(to: url, options: .atomic)
        let version = SoundVersion(id: id, name: name, createdAt: clock.now, steps: 40, learningRate: 1e-4, rank: 8, alpha: 16,
                                   clips: [], finalLoss: 0.2, lossCurve: [0.4, 0.3], parentID: parent)
        let saved = try await device.store.commitVersion(version, to: sound)
        await device.settle()
        return saved
    }

    /// A sound with one recording and one version.
    private func makeSound(on device: SyncTestDevice, name: String = "Tape keys") async throws -> (sound: SoundProject, clip: SoundSourceClip, version: SoundVersion) {
        let sound = try await device.store.create(name: name)
        let issues = try await device.store.addClips([recording()], to: sound.id)
        XCTAssertTrue(issues.isEmpty)
        let version = try await train(device, sound: sound.id)
        let project = try await device.sound(sound.id)
        await device.settle()
        return (project, try XCTUnwrap(project.clips.first), version)
    }

    // MARK: Create, rename, delete

    func testASoundMadeOnOneMacArrivesWholeOnAnother() async throws {
        let a = await device("macA")
        let b = await device("macB")
        let made = try await makeSound(on: a)
        await a.sync()
        await b.sync()

        let arrived = try await b.sound(made.sound.id)
        XCTAssertEqual(arrived.name, "Tape keys")
        XCTAssertEqual(arrived.clips.map(\.id), [made.clip.id])
        XCTAssertEqual(arrived.versions.map(\.id), [made.version.id])
        XCTAssertEqual(arrived.versions.first?.name, "Version 1")
        let clipBytes = try Data(contentsOf: b.store.clipURL(made.clip, in: made.sound.id))
        XCTAssertEqual(SoundSyncPayload.hash(clipBytes), made.clip.checksum)
        XCTAssertNoThrow(try SoundVersionArchive.validate(b.store.versionURL(made.version.id, in: made.sound.id)))
        let stateA = await a.state(made.version.id)
        let stateB = await b.state(made.clip.id)
        XCTAssertEqual(stateA, .inCloudAndHere)
        XCTAssertEqual(stateB, .inCloudAndHere)
        let snapshot = await b.snapshot()
        XCTAssertEqual(snapshot.cloud.sounds, 1)
        XCTAssertEqual(snapshot.cloud.recordings, 1)
        XCTAssertEqual(snapshot.cloud.versions, 1)
        XCTAssertGreaterThan(snapshot.cloud.bytes, 0)
        XCTAssertEqual(snapshot.arrivals.map(\.id), [made.version.id], "A version from another Mac is announced once.")
        if case .upToDate = snapshot.status {} else { XCTFail("Expected up to date, got \(snapshot.status)") }
        let names = await cloud.names(of: .versionFile)
        XCTAssertEqual(names, [SoundSyncRecordID(.versionFile, made.version.id).name])
        // Nothing of the training workspace goes up.
        let records = await cloud.stored.keys.sorted()
        XCTAssertEqual(records.count, 5)
    }

    func testRenamesAndClipEditsTravelBothWays() async throws {
        let a = await device("macA")
        let b = await device("macB")
        let made = try await makeSound(on: a)
        await a.sync()
        await b.sync()

        try await b.store.rename(made.sound.id, to: "Evening keys")
        try await b.store.edit(made.clip.id, in: made.sound.id, caption: "Soft felt piano", role: .holdout)
        await b.sync()
        await a.sync()
        var onA = try await a.sound(made.sound.id)
        XCTAssertEqual(onA.name, "Evening keys")
        XCTAssertEqual(onA.clips.first?.caption, "Soft felt piano")
        XCTAssertEqual(onA.clips.first?.role, .holdout)

        try await a.store.renameVersion(made.version.id, in: made.sound.id, to: "Warm room")
        try await a.store.editVersionNote(made.version.id, in: made.sound.id, note: "For ballads")
        await a.sync()
        await b.sync()
        let onB = try await b.sound(made.sound.id)
        XCTAssertEqual(onB.versions.first?.name, "Warm room")
        XCTAssertEqual(onB.versions.first?.note, "For ballads")
        // The file on B carries the new name too.
        let header = try SafetensorsReader(url: b.store.versionURL(made.version.id, in: made.sound.id))
        XCTAssertEqual(header.metadata[SoundVersionArchive.Key.name], "Warm room")

        // An applied change is not sent back: A saved the version record once for its creation and once for the rename.
        let saves = await cloud.saves(by: "macB", of: SoundSyncRecordID(.version, made.version.id))
        XCTAssertEqual(saves, 0)
        onA = try await a.sound(made.sound.id)
        XCTAssertEqual(onA.versions.first?.name, "Warm room")
    }

    func testDeletingOnEitherSideDeletesEverywhere() async throws {
        let a = await device("macA")
        let b = await device("macB")
        let made = try await makeSound(on: a)
        let second = try await train(a, sound: made.sound.id)
        await a.sync()
        await b.sync()
        try await assertEqual(try await b.sound(made.sound.id).versions.count, 2)

        // A version deleted on B.
        try await b.store.deleteVersion(made.version.id, from: made.sound.id)
        await b.sync()
        await a.sync()
        try await assertEqual(try await a.sound(made.sound.id).versions.map(\.id), [second.id])
        XCTAssertFalse(FileManager.default.fileExists(atPath: a.store.versionURL(made.version.id, in: made.sound.id).path))
        let fileRecord = await cloud.record(SoundSyncRecordID(.versionFile, made.version.id))
        XCTAssertNil(fileRecord, "The version's file leaves iCloud with it.")

        // A recording deleted on A.
        try await a.store.remove(made.clip.id, from: made.sound.id)
        await a.sync()
        await b.sync()
        try await assertTrue(try await b.sound(made.sound.id).clips.isEmpty)
        let clipFile = await cloud.record(SoundSyncRecordID(.clipFile, made.clip.id))
        XCTAssertNil(clipFile)

        // The whole sound deleted on B.
        try await b.store.delete(made.sound.id)
        await b.sync()
        await a.sync()
        let stillOnA = await a.has(made.sound.id)
        XCTAssertFalse(stillOnA)
        let left = await cloud.stored.count
        XCTAssertEqual(left, 0, "Nothing of the sound stays in iCloud.")
        // A stale fetch can't bring it back on B.
        await b.sync()
        let backOnB = await b.has(made.sound.id)
        XCTAssertFalse(backOnB)
    }

    // MARK: Conflicts

    func testConcurrentRenamesKeepTheNewestEditWhicheverSyncsFirst() async throws {
        for newerSyncsFirst in [false, true] {
            let a = await device("macA-\(newerSyncsFirst)")
            let b = await device("macB-\(newerSyncsFirst)")
            let made = try await makeSound(on: a)
            await a.sync()
            await b.sync()

            try await a.store.rename(made.sound.id, to: "Older name")
            await a.settle()
            clock.advance(60)
            try await b.store.rename(made.sound.id, to: "Newer name")
            await b.settle()
            if newerSyncsFirst {
                await b.sync(); await a.sync(); await b.sync()
            } else {
                await a.sync(); await b.sync(); await a.sync()
            }
            let onA = try await a.sound(made.sound.id).name
            let onB = try await b.sound(made.sound.id).name
            XCTAssertEqual(onA, "Newer name", "newer first: \(newerSyncsFirst)")
            XCTAssertEqual(onB, "Newer name", "newer first: \(newerSyncsFirst)")
        }
    }

    func testConcurrentEditsToDifferentFieldsOfOneRecordAreBothKept() async throws {
        let a = await device("macA")
        let b = await device("macB")
        let made = try await makeSound(on: a)
        await a.sync()
        await b.sync()

        // A renames the sound; B, later and unaware, makes a different version active (training does the same).
        try await a.store.rename(made.sound.id, to: "Renamed on A")
        await a.settle()
        clock.advance()
        let newer = try await train(b, sound: made.sound.id)
        try await b.store.setActiveVersion(made.version.id, in: made.sound.id)
        await b.settle()
        // And on one clip: A changes the caption, B the role.
        try await a.store.edit(made.clip.id, in: made.sound.id, caption: "Caption from A", role: .training)
        await a.settle()
        clock.advance()
        try await b.store.edit(made.clip.id, in: made.sound.id, caption: "", role: .holdout)
        await b.settle()

        await a.sync(); await b.sync(); await a.sync()
        for device in [a, b] {
            let sound = try await device.sound(made.sound.id)
            XCTAssertEqual(sound.name, "Renamed on A", device.name)
            XCTAssertEqual(sound.activeVersionID, made.version.id, device.name)
            XCTAssertNotNil(sound.version(newer.id), device.name)
            XCTAssertEqual(sound.clips.first?.caption, "Caption from A", device.name)
            XCTAssertEqual(sound.clips.first?.role, .holdout, device.name)
        }
    }

    func testADeleteBeatsAConcurrentEditInEitherOrder() async throws {
        for deleteSyncsFirst in [true, false] {
            let a = await device("macA-\(deleteSyncsFirst)")
            let b = await device("macB-\(deleteSyncsFirst)")
            let made = try await makeSound(on: a)
            await a.sync()
            await b.sync()

            // A deletes the version; B renames it (later, by the clock) without hearing of the delete.
            try await a.store.deleteVersion(made.version.id, from: made.sound.id)
            await a.settle()
            clock.advance(60)
            try await b.store.renameVersion(made.version.id, in: made.sound.id, to: "Keeper")
            await b.settle()
            if deleteSyncsFirst {
                await a.sync(); await b.sync(); await a.sync()
            } else {
                await b.sync(); await a.sync(); await b.sync()
            }
            let onA = try await a.sound(made.sound.id).versions
            let onB = try await b.sound(made.sound.id).versions
            XCTAssertTrue(onA.isEmpty, "delete first: \(deleteSyncsFirst)")
            XCTAssertTrue(onB.isEmpty, "delete first: \(deleteSyncsFirst)")
            let record = await cloud.record(SoundSyncRecordID(.version, made.version.id))
            XCTAssertNil(record, "delete first: \(deleteSyncsFirst)")
        }
    }

    func testDeletingASoundBeatsAVersionTrainedMeanwhileElsewhere() async throws {
        let a = await device("macA")
        let b = await device("macB")
        let made = try await makeSound(on: a)
        await a.sync()
        await b.sync()
        try await a.store.delete(made.sound.id)
        await a.settle()
        _ = try await train(b, sound: made.sound.id)
        await b.sync()
        await a.sync()
        await b.sync()
        await a.sync()
        let onA = await a.has(made.sound.id)
        let onB = await b.has(made.sound.id)
        XCTAssertFalse(onA)
        XCTAssertFalse(onB)
        let left = await cloud.stored.keys.sorted()
        XCTAssertEqual(left, [], "Nothing is left orphaned in iCloud.")
    }

    func testTheSameSoundTrainedFurtherOnTwoMacsKeepsBothVersionsWithTheirOwnNumbers() async throws {
        let a = await device("macA")
        let b = await device("macB")
        let made = try await makeSound(on: a)
        await a.sync()
        await b.sync()

        let onA = try await train(a, sound: made.sound.id, parent: made.version.id)
        clock.advance(30)
        let onB = try await train(b, sound: made.sound.id, parent: made.version.id)
        XCTAssertEqual(onA.number, 2)
        XCTAssertEqual(onB.number, 2)
        await a.sync(); await b.sync(); await a.sync(); await b.sync()

        let soundA = try await a.sound(made.sound.id)
        let soundB = try await b.sound(made.sound.id)
        XCTAssertEqual(Set(soundA.versions.map(\.id)), [made.version.id, onA.id, onB.id])
        XCTAssertEqual(Set(soundB.versions.map(\.id)), Set(soundA.versions.map(\.id)))
        XCTAssertEqual(Set(soundA.versions.map(\.number)).count, 3, "Press numbers never repeat within a sound.")
        XCTAssertEqual(soundA.versions.map(\.number), soundB.versions.map(\.number))
        XCTAssertEqual(soundA.versions.map(\.name), soundB.versions.map(\.name))
        XCTAssertEqual(soundA.version(onB.id)?.name, "Version 3", "The later pressing takes the next number.")
        XCTAssertEqual(soundA.activeVersionID, soundB.activeVersionID, "Both Macs settle on one active version.")
        XCTAssertEqual(soundA.activeVersionID, onB.id, "The newer choice wins.")
        for version in soundA.versions {
            XCTAssertTrue(FileManager.default.fileExists(atPath: b.store.versionURL(version.id, in: made.sound.id).path))
            XCTAssertTrue(FileManager.default.fileExists(atPath: a.store.versionURL(version.id, in: made.sound.id).path))
        }
    }

    func testThreeDevicesEditingAtOnceConverge() async throws {
        let a = await device("macA")
        let b = await device("macB")
        let phone = await device("phone", policy: .activeVersions)
        let made = try await makeSound(on: a)
        let second = try await makeSound(on: a, name: "Strings")
        await a.sync(); await b.sync(); await phone.sync()

        try await phone.store.rename(made.sound.id, to: "Named on the phone")
        await phone.settle()
        clock.advance()
        let trained = try await train(a, sound: made.sound.id, name: "From A")
        clock.advance()
        try await b.store.remove(made.clip.id, from: made.sound.id)
        try await b.store.delete(second.sound.id)
        await b.settle()

        for _ in 0..<2 {
            await phone.sync(); await a.sync(); await b.sync()
        }
        for device in [a, b, phone] {
            let sound = try await device.sound(made.sound.id)
            XCTAssertEqual(sound.name, "Named on the phone", device.name)
            XCTAssertTrue(sound.clips.isEmpty, device.name)
            XCTAssertEqual(Set(sound.versions.map(\.id)), [made.version.id, trained.id], device.name)
            let strings = await device.has(second.sound.id)
            XCTAssertFalse(strings, device.name)
        }
        // The phone downloaded the new active version by itself; the Macs have everything.
        XCTAssertTrue(FileManager.default.fileExists(atPath: phone.store.versionURL(trained.id, in: made.sound.id).path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: b.store.versionURL(trained.id, in: made.sound.id).path))
    }

    func testItemStatesWhileSyncIsOffAndArrivalsAreAnnouncedOnce() async throws {
        let a = await device("macA", enabled: false)
        let made = try await makeSound(on: a)
        let off = await a.state(made.version.id)
        XCTAssertEqual(off, .onThisDeviceOnly)
        let status = await a.snapshot().status
        XCTAssertEqual(status, .off)

        await a.enable()
        let b = await device("macB")
        let arrivals = await b.snapshot().arrivals
        XCTAssertEqual(arrivals.map(\.id), [made.version.id])
        XCTAssertEqual(arrivals.first?.sound, made.sound.id)
        await b.engine.consumeArrival(made.version.id)
        await b.sync()
        let after = await b.snapshot().arrivals
        XCTAssertTrue(after.isEmpty, "A version is announced once.")
    }

    // MARK: First sync, off and on

    func testTheFirstSyncMergesTwoLibrariesThatAlreadyDiffer() async throws {
        let a = await device("macA", enabled: false)
        let b = await device("macB", enabled: false)
        let fromA = try await makeSound(on: a, name: "Piano")
        let fromB = try await makeSound(on: b, name: "Choir")
        await a.enable()
        await b.enable()
        await a.sync()

        let namesA = try await a.sounds().map(\.name).sorted()
        let namesB = try await b.sounds().map(\.name).sorted()
        XCTAssertEqual(namesA, ["Choir", "Piano"])
        XCTAssertEqual(namesB, ["Choir", "Piano"])
        XCTAssertTrue(FileManager.default.fileExists(atPath: a.store.versionURL(fromB.version.id, in: fromB.sound.id).path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: b.store.versionURL(fromA.version.id, in: fromA.sound.id).path))
    }

    func testTurningSyncOffStopsTrafficKeepsFilesAndCatchesUpWhenOnAgain() async throws {
        let a = await device("macA")
        let b = await device("macB")
        let made = try await makeSound(on: a)
        let extra = try await train(a, sound: made.sound.id)
        await a.sync()
        await b.sync()

        await a.disable()
        let requestsBefore = await cloud.requestCount("macA")
        try await a.store.rename(made.sound.id, to: "Renamed while off")
        try await a.store.deleteVersion(extra.id, from: made.sound.id)
        await a.sync()
        try await b.store.edit(made.clip.id, in: made.sound.id, caption: "Edited on B", role: .training)
        await b.sync()
        let requestsWhileOff = await cloud.requestCount("macA")
        XCTAssertEqual(requestsWhileOff, requestsBefore, "Sync off means no iCloud traffic.")
        let snapshot = await a.snapshot()
        XCTAssertEqual(snapshot.status, .off)
        try await assertEqual(try await a.sound(made.sound.id).versions.count, 1, "Local files stay.")
        XCTAssertTrue(FileManager.default.fileExists(atPath: a.store.versionURL(made.version.id, in: made.sound.id).path))

        await a.enable()
        await b.sync()
        let onA = try await a.sound(made.sound.id)
        let onB = try await b.sound(made.sound.id)
        XCTAssertEqual(onA.clips.first?.caption, "Edited on B")
        XCTAssertEqual(onB.name, "Renamed while off")
        XCTAssertEqual(onB.versions.map(\.id), [made.version.id], "A delete made while off reaches the other devices.")
    }

    /// `CKSyncEngine` asks the server what changed only after a push or on the system's schedule, which on iPhone and
    /// iPad can come long after launch. A catch-up read at each sync brings what happened meanwhile.
    func testChangesMadeWhileClosedOrOffArriveWithoutAPush() async throws {
        let a = await device("macA")
        let b = await device("iPad", policy: .activeVersions)
        let made = try await makeSound(on: a)
        await a.sync()
        await b.sync()

        // The iPad closed: the Mac renames a sound and makes another.
        try await a.store.rename(made.sound.id, to: "Renamed while closed")
        let second = try await makeSound(on: a, name: "Second")
        await a.sync()
        await b.relaunch(missesUnpushedChanges: true)
        try await assertEqual(try await b.sound(made.sound.id).name, "Renamed while closed")
        let arrived = await b.has(second.sound.id)
        XCTAssertTrue(arrived)

        // Sync off on the iPad: the Mac deletes the first sound.
        await b.disable()
        try await a.store.delete(made.sound.id)
        await a.sync()
        await b.enable()
        let stillThere = await b.has(made.sound.id)
        XCTAssertFalse(stillThere, "A delete made while sync was off here arrives when it's on again.")
    }

    // MARK: Offline, relaunch, lost replies

    func testAVersionTrainedOfflineGoesUpWhenTheConnectionReturns() async throws {
        let a = await device("macA")
        let b = await device("macB")
        let made = try await makeSound(on: a)
        await a.sync()
        await b.sync()

        await a.transport.setOnline(false)
        let offline = try await train(a, sound: made.sound.id, name: "Night take")
        await a.sync()
        let status = await a.snapshot().status
        XCTAssertEqual(status, .unavailable(.network))
        let state = await a.state(offline.id)
        if case .sending = state {} else { XCTFail("Expected sending, got \(String(describing: state))") }

        // The app quits while offline; the pending upload survives the relaunch.
        await a.relaunch()
        await a.transport.setOnline(true)
        await a.sync()
        await b.sync()
        let onB = try await b.sound(made.sound.id)
        XCTAssertEqual(onB.version(offline.id)?.name, "Night take")
        XCTAssertTrue(FileManager.default.fileExists(atPath: b.store.versionURL(offline.id, in: made.sound.id).path))
    }

    func testASaveWhoseReplyWasLostIsNotDuplicatedOrMistakenForAConflict() async throws {
        let a = await device("macA")
        let b = await device("macB")
        let made = try await makeSound(on: a)
        await a.sync()
        await b.sync()
        try await a.store.rename(made.sound.id, to: "Once")
        await a.transport.loseReply()
        await a.sync()
        await a.sync()
        await b.sync()
        try await assertEqual(try await b.sound(made.sound.id).name, "Once")
        try await assertEqual(try await a.sound(made.sound.id).name, "Once")
        let versions = await cloud.names(of: .version)
        XCTAssertEqual(versions.count, 1)
    }

    func testAnInterruptedDownloadLeavesNothingBehindAndRetries() async throws {
        let a = await device("macA")
        let b = await device("macB")
        let made = try await makeSound(on: a)
        await a.sync()

        await b.transport.interruptDownload(at: 0.5)
        await b.sync()
        let listed = try await b.sound(made.sound.id)
        XCTAssertEqual(listed.versions.count + listed.clips.count, 2, "Both items are known while a file is missing.")
        let interrupted = [made.clip.id, made.version.id]
        var failed = 0
        for item in interrupted {
            if case .failed(.network) = await b.state(item) { failed += 1 }
        }
        XCTAssertEqual(failed, 1)
        // Listing the library doesn't drop a version whose file hasn't arrived.
        let relisted = try await b.store.list().projects.first { $0.id == made.sound.id }
        XCTAssertEqual(relisted?.versions.count, 1)
        let staging = b.root.appendingPathComponent("Sync/Downloads")
        let leftovers = (try? FileManager.default.contentsOfDirectory(atPath: staging.path)) ?? []
        XCTAssertTrue(leftovers.isEmpty, "A partial download is cleaned up.")

        await b.sync()
        XCTAssertTrue(FileManager.default.fileExists(atPath: b.store.versionURL(made.version.id, in: made.sound.id).path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: b.store.clipURL(made.clip, in: made.sound.id).path))
        let versionState = await b.state(made.version.id)
        XCTAssertEqual(versionState, .inCloudAndHere)
    }

    // MARK: iPhone and iPad

    func testIPhoneFetchesActiveVersionsAndTheRestOnRequest() async throws {
        let mac = await device("mac")
        let made = try await makeSound(on: mac)
        let newer = try await train(mac, sound: made.sound.id, name: "Bright")
        await mac.sync()
        let phone = await device("phone", policy: .activeVersions)
        await phone.sync()

        let onPhone = try await phone.sound(made.sound.id)
        XCTAssertEqual(onPhone.versions.count, 2)
        XCTAssertEqual(onPhone.clips.count, 1)
        XCTAssertTrue(FileManager.default.fileExists(atPath: phone.store.versionURL(newer.id, in: made.sound.id).path),
                      "The active version comes down by itself.")
        XCTAssertFalse(FileManager.default.fileExists(atPath: phone.store.versionURL(made.version.id, in: made.sound.id).path))
        XCTAssertFalse(FileManager.default.fileExists(atPath: phone.store.clipURL(made.clip, in: made.sound.id).path))
        let olderState = await phone.state(made.version.id)
        let clipState = await phone.state(made.clip.id)
        guard case .inCloudOnly(let size) = olderState else { return XCTFail("Expected in iCloud only, got \(String(describing: olderState))") }
        XCTAssertGreaterThan(size ?? 0, 0)
        if case .inCloudOnly = clipState {} else { XCTFail("Expected in iCloud only, got \(String(describing: clipState))") }
        // Listing keeps versions that aren't downloaded.
        let listed = try await phone.store.list()
        XCTAssertEqual(listed.projects.first?.versions.count, 2)
        XCTAssertTrue(listed.issues.isEmpty, "\(listed.issues)")

        try await phone.engine.requestDownload(made.version.id, in: made.sound.id)
        try await phone.engine.requestDownload(made.clip.id, in: made.sound.id)
        await phone.settle()
        XCTAssertTrue(FileManager.default.fileExists(atPath: phone.store.versionURL(made.version.id, in: made.sound.id).path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: phone.store.clipURL(made.clip, in: made.sound.id).path))
        let fetched = await phone.state(made.version.id)
        XCTAssertEqual(fetched, .inCloudAndHere)

        // Nothing the phone downloaded goes back up.
        let saves = await cloud.accepted.filter { $0.device == "phone" }.count
        XCTAssertEqual(saves, 0)
    }

    func testRemovingAFileFromThisIPhoneKeepsItInICloud() async throws {
        let mac = await device("mac")
        let made = try await makeSound(on: mac)
        await mac.sync()
        let phone = await device("phone", policy: .activeVersions)
        await phone.sync()
        let url = phone.store.versionURL(made.version.id, in: made.sound.id)
        XCTAssertTrue(FileManager.default.fileExists(atPath: url.path))

        try await phone.engine.evict(made.version.id, in: made.sound.id)
        await phone.sync()
        XCTAssertFalse(FileManager.default.fileExists(atPath: url.path))
        try await assertEqual(try await phone.sound(made.sound.id).versions.map(\.id), [made.version.id], "It stays on the shelf.")
        let state = await phone.state(made.version.id)
        if case .inCloudOnly = state {} else { XCTFail("Expected in iCloud only, got \(String(describing: state))") }
        let inCloud = await cloud.record(SoundSyncRecordID(.versionFile, made.version.id))
        XCTAssertNotNil(inCloud)
        await phone.sync()
        XCTAssertFalse(FileManager.default.fileExists(atPath: url.path), "An evicted active version isn't fetched again by itself.")

        // A file only on this device can't be evicted.
        let local = try await phone.store.create(name: "Local only")
        _ = try await phone.store.addClips([recording(330)], to: local.id)
        await phone.disable()
        let clip = try await XCTUnwrapAsync(try await phone.sound(local.id).clips.first)
        do {
            try await phone.engine.evict(clip.id, in: local.id)
            XCTFail("Evicting a file iCloud doesn't have must fail.")
        } catch {}
        XCTAssertTrue(FileManager.default.fileExists(atPath: phone.store.clipURL(clip, in: local.id).path))
    }

    func testImportingAVersionFileOnIPhoneSyncsToTheMac() async throws {
        let mac = await device("mac")
        let phone = await device("phone", policy: .activeVersions)
        let file = FileManager.default.temporaryDirectory.appendingPathComponent("Choir – Airy.safetensors")
        try Self.adapterData().write(to: file)
        fixtures.append(file)
        let imported = try await phone.store.importVersionAsNewSound(from: file)
        XCTAssertEqual(imported.sound.name, "Choir")
        await phone.sync()
        await mac.sync()
        let onMac = try await mac.sound(imported.sound.id)
        XCTAssertEqual(onMac.versions.map(\.id), [imported.version.id])
        XCTAssertTrue(FileManager.default.fileExists(atPath: mac.store.versionURL(imported.version.id, in: imported.sound.id).path))
    }

    // MARK: Keep only on this device

    func testKeepingASoundOnThisMacTakesItOutOfICloudAndOtherDevicesDropIt() async throws {
        let a = await device("macA")
        let b = await device("macB")
        let made = try await makeSound(on: a)
        let other = try await makeSound(on: a, name: "Shared")
        await a.sync()
        await b.sync()

        try await a.engine.setKeepOnThisDevice(true, sound: made.sound.id)
        await a.sync()
        await b.sync()
        let keptOnA = await a.has(made.sound.id)
        let onB = await b.has(made.sound.id)
        XCTAssertTrue(keptOnA)
        XCTAssertFalse(onB, "Other devices drop a sound taken out of iCloud.")
        await assertTrue(await b.has(other.sound.id))
        let left = await cloud.stored.keys.filter { $0.contains(made.version.id.uuidString) || $0.contains(made.sound.id.uuidString) }
        XCTAssertTrue(left.isEmpty)
        let state = await a.state(made.version.id)
        XCTAssertEqual(state, .onThisDeviceOnly)
        XCTAssertTrue(FileManager.default.fileExists(atPath: a.store.versionURL(made.version.id, in: made.sound.id).path))

        // Edits stay local while it's kept here.
        try await a.store.rename(made.sound.id, to: "Private")
        await a.sync()
        let soundRecord = await cloud.record(SoundSyncRecordID(.sound, made.sound.id))
        XCTAssertNil(soundRecord)

        // Letting it sync again sends it up as new, and B gets it back.
        try await a.engine.setKeepOnThisDevice(false, sound: made.sound.id)
        await a.sync()
        await b.sync()
        try await assertEqual(try await b.sound(made.sound.id).name, "Private")
        XCTAssertTrue(FileManager.default.fileExists(atPath: b.store.versionURL(made.version.id, in: made.sound.id).path))
    }

    func testKeepingASoundOnAnIPhoneDownloadsWhatItLacksBeforeLeavingICloud() async throws {
        let mac = await device("mac")
        let made = try await makeSound(on: mac)
        await mac.sync()
        let phone = await device("phone", policy: .activeVersions)
        await phone.sync()
        XCTAssertFalse(FileManager.default.fileExists(atPath: phone.store.clipURL(made.clip, in: made.sound.id).path))

        try await phone.engine.setKeepOnThisDevice(true, sound: made.sound.id)
        await phone.sync()
        await phone.sync()
        XCTAssertTrue(FileManager.default.fileExists(atPath: phone.store.clipURL(made.clip, in: made.sound.id).path),
                      "The recording came down before the iCloud copy went.")
        let soundRecord = await cloud.record(SoundSyncRecordID(.sound, made.sound.id))
        XCTAssertNil(soundRecord)
        await mac.sync()
        let onMac = await mac.has(made.sound.id)
        XCTAssertFalse(onMac)
    }

    // MARK: Accounts and iCloud data

    func testSigningOutKeepsSoundsAndTheSameAccountCarriesOn() async throws {
        let a = await device("macA")
        let made = try await makeSound(on: a)
        await a.sync()
        await cloud.signIn(nil)
        await a.sync()
        let status = await a.snapshot().status
        XCTAssertEqual(status, .unavailable(.notSignedIn))
        try await assertEqual(try await a.sound(made.sound.id).versions.count, 1)
        XCTAssertTrue(FileManager.default.fileExists(atPath: a.store.versionURL(made.version.id, in: made.sound.id).path))

        try await a.store.rename(made.sound.id, to: "While signed out")
        await cloud.signIn("account-A")
        await a.sync()
        let record = await cloud.record(SoundSyncRecordID(.sound, made.sound.id))
        let header = try record.map(SoundSyncPayload.sound(from:))
        XCTAssertEqual(header?.name, "While signed out")
        if case .upToDate = await a.snapshot().status {} else { XCTFail("Expected up to date") }
    }

    func testAnotherAccountNeverMergesSilently() async throws {
        let a = await device("macA")
        let made = try await makeSound(on: a, name: "Account A sound")
        await a.sync()

        let otherCloud = cloud!
        await otherCloud.signIn("account-B")
        await a.sync()
        let status = await a.snapshot().status
        XCTAssertEqual(status, .unavailable(.accountChanged))
        await assertTrue(await a.has(made.sound.id), "Local sounds stay through an account switch.")
        let savesByA = await otherCloud.accepted.filter { $0.device == "macA" }.count

        // Account B's own sound, made on another device.
        let other = await device("macB")
        let fromB = try await makeSound(on: other, name: "Account B sound")
        await other.sync()

        await a.engine.useCurrentAccount()
        await a.settle()
        await a.sync()
        await assertTrue(await a.has(fromB.sound.id), "The new account's sounds arrive.")
        await assertTrue(await a.has(made.sound.id), "The previous account's sounds stay on this Mac.")
        let kept = await a.snapshot().sounds[made.sound.id]
        XCTAssertEqual(kept?.fromAnotherAccount, true, "They stay out of the new account until the musician lets them sync.")
        XCTAssertEqual(kept?.keepOnThisDevice, false, "Held for their account, not taken out of it.")
        let afterSaves = await otherCloud.accepted.filter { $0.device == "macA" }
        XCTAssertEqual(afterSaves.count, savesByA, "Nothing from the previous account went into the new one.")
        await other.sync()
        let leakedToB = await other.has(made.sound.id)
        XCTAssertFalse(leakedToB)
    }

    func testRemovingCantisDataFromICloudPausesSyncAndKeepsEverySound() async throws {
        let a = await device("macA")
        let made = try await makeSound(on: a)
        await a.sync()
        await cloud.purge()
        await a.sync()
        let status = await a.snapshot().status
        XCTAssertEqual(status, .unavailable(.iCloudDataRemoved))
        XCTAssertTrue(FileManager.default.fileExists(atPath: a.store.versionURL(made.version.id, in: made.sound.id).path))
        try await assertEqual(try await a.sound(made.sound.id).versions.count, 1)
        let empty = await cloud.stored.isEmpty
        XCTAssertTrue(empty, "Nothing is uploaded again by itself.")

        // Turning sync on again is the musician's choice to upload again.
        await a.enable()
        await a.sync()
        let back = await cloud.record(SoundSyncRecordID(.versionFile, made.version.id))
        XCTAssertNotNil(back)
    }

    func testAFullICloudSaysSoAndCatchesUpWhenThereIsRoom() async throws {
        let a = await device("macA")
        await cloud.setQuota(1)
        let made = try await makeSound(on: a)
        await a.sync()
        let status = await a.snapshot().status
        XCTAssertEqual(status, .unavailable(.storageFull))
        let fileState = await a.state(made.version.id)
        XCTAssertEqual(fileState, .failed(.storageFull))
        let soundRecord = await cloud.record(SoundSyncRecordID(.sound, made.sound.id))
        XCTAssertNotNil(soundRecord, "Small records still go up.")

        await cloud.setQuota(.max)
        await a.sync()
        let file = await cloud.record(SoundSyncRecordID(.versionFile, made.version.id))
        XCTAssertNotNil(file)
        if case .upToDate = await a.snapshot().status {} else { XCTFail("Expected up to date") }
    }

    // MARK: Someone else's data

    func testADamagedVersionFromICloudIsRejected() async throws {
        let a = await device("macA")
        let made = try await makeSound(on: a)
        await a.sync()
        await cloud.corrupt(SoundSyncRecordID(.versionFile, made.version.id))
        let b = await device("macB")
        await b.sync()
        XCTAssertFalse(FileManager.default.fileExists(atPath: b.store.versionURL(made.version.id, in: made.sound.id).path))
        let state = await b.state(made.version.id)
        guard case .failed(.damaged) = state else { return XCTFail("Expected damaged, got \(String(describing: state))") }
        // It isn't retried by itself, and the clip that was fine arrived.
        await b.sync()
        XCTAssertFalse(FileManager.default.fileExists(atPath: b.store.versionURL(made.version.id, in: made.sound.id).path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: b.store.clipURL(made.clip, in: made.sound.id).path))
    }

    func testRecordsThatTryToNameAPathOrLieAboutTheirIDAreIgnored() async throws {
        let b = await device("macB")
        let sound = UUID()
        var header = SoundProject(id: sound, name: "Planted")
        header.updatedAt = .now
        var soundRecord = SoundSyncRecord(id: SoundSyncRecordID(.sound, sound))
        soundRecord[.payload] = .data(try SoundSyncPayload.soundPayload(header))
        await cloud.inject(soundRecord)

        let clipID = UUID()
        let evil = SoundSourceClip(id: clipID, originalName: "x", fileExtension: "../../../../escape", duration: 1,
                                   checksum: String(repeating: "a", count: 64), caption: "", role: .training)
        var clipRecord = SoundSyncRecord(id: SoundSyncRecordID(.clip, clipID))
        clipRecord[.payload] = .data(try SoundSyncPayload.encode(evil))
        clipRecord[.sound] = .string(sound.uuidString)
        await cloud.inject(clipRecord)

        let liar = SoundSourceClip(id: UUID(), originalName: "x", fileExtension: "wav", duration: 1,
                                   checksum: String(repeating: "b", count: 64), caption: "", role: .training)
        var lyingRecord = SoundSyncRecord(id: SoundSyncRecordID(.clip, UUID()))
        lyingRecord[.payload] = .data(try SoundSyncPayload.encode(liar))
        lyingRecord[.sound] = .string(sound.uuidString)
        await cloud.inject(lyingRecord)

        await b.sync()
        let arrived = try await b.sound(sound)
        XCTAssertEqual(arrived.name, "Planted")
        XCTAssertTrue(arrived.clips.isEmpty, "Neither clip passed its checks.")
        XCTAssertNil(SoundSyncRecordID(name: "clip-../../etc"))
        XCTAssertNil(SoundSyncRecordID(name: "version-\(UUID().uuidString)/x"))
    }

    func testAFieldFromANewerBuildDoesNotReadAsAnEdit() async throws {
        let b = await device("macB")
        let sound = UUID()
        var soundRecord = SoundSyncRecord(id: SoundSyncRecordID(.sound, sound))
        var json = try JSONSerialization.jsonObject(with: SoundSyncPayload.soundPayload(SoundProject(id: sound, name: "Future"))) as! [String: Any]
        json["somethingNew"] = ["kept": true]
        soundRecord[.payload] = .data(try JSONSerialization.data(withJSONObject: json))
        await cloud.inject(soundRecord)
        await b.sync()
        await b.sync()
        try await assertEqual(try await b.sound(sound).name, "Future")
        let echoes = await cloud.saves(by: "macB", of: SoundSyncRecordID(.sound, sound))
        XCTAssertEqual(echoes, 0)
    }

    func testAClipThatArrivesBeforeItsSoundWaitsForIt() async throws {
        let mac = await device("mac")
        let made = try await makeSound(on: mac)
        await mac.sync()
        // Hide the sound record from the next fetch, as a feed split across batches might.
        let soundID = SoundSyncRecordID(.sound, made.sound.id)
        let saved = try await XCTUnwrapAsync(await cloud.record(soundID))
        let b = await device("macB", enabled: false)
        // Connect without fetching, then deliver the clip before its sound.
        await b.transport.setOnline(false)
        await b.enable()
        await b.transport.setOnline(true)
        let clip = try await XCTUnwrapAsync(await cloud.record(SoundSyncRecordID(.clip, made.clip.id)))
        await b.engine.handle(.fetched(modified: [clip], deleted: []))
        let early = await b.has(made.sound.id)
        XCTAssertFalse(early)
        await b.engine.handle(.fetched(modified: [saved], deleted: []))
        await b.settle()
        try await assertEqual(try await b.sound(made.sound.id).clips.map(\.id), [made.clip.id], "The waiting clip lands once its sound does.")
    }

    // MARK: Local robustness

    func testARemoteDeleteWaitsForTrainingToLetGo() async throws {
        let a = await device("macA")
        let b = await device("macB")
        let made = try await makeSound(on: a)
        await a.sync()
        await b.sync()
        try await a.store.deleteVersion(made.version.id, from: made.sound.id)
        await a.sync()

        var lease: SoundTrainingWorkspace? = try SoundTrainingWorkspace(output: b.store.adapterDirectory(made.sound.id))
        await b.sync()
        try await assertEqual(try await b.sound(made.sound.id).versions.count, 1, "A running job keeps its version for now.")
        lease = nil
        XCTAssertNil(lease)
        await b.sync()
        try await assertTrue(try await b.sound(made.sound.id).versions.isEmpty)
    }

    func testASoundFolderRemovedOutsideCantisComesBackFromICloud() async throws {
        let a = await device("macA")
        let made = try await makeSound(on: a)
        await a.sync()
        await a.disable()
        try FileManager.default.removeItem(at: a.store.directory(made.sound.id))
        await a.enable()
        await a.sync()
        await assertTrue(await a.has(made.sound.id))
        let soundRecord = await cloud.record(SoundSyncRecordID(.sound, made.sound.id))
        XCTAssertNotNil(soundRecord, "A missing folder is not a delete.")
        await a.sync()
        XCTAssertTrue(FileManager.default.fileExists(atPath: a.store.versionURL(made.version.id, in: made.sound.id).path))
    }

    // MARK: Review findings: accounts, late events, limits, lost records, deletes elsewhere

    func testSwitchingAccountsAndBackNeverDeletesTheFirstAccountsSounds() async throws {
        let a = await device("macA")
        let b = await device("macB")
        let made = try await makeSound(on: a, name: "Account A sound")
        await a.sync()
        await b.sync()

        // Only macA signs in to another account, and syncs with it.
        await cloud.signIn("account-B", device: "macA")
        await a.sync()
        try await assertEqual(await a.snapshot().status, .unavailable(.accountChanged))
        await a.engine.useCurrentAccount()
        await a.settle()
        await a.sync()
        let held = await a.snapshot().sounds[made.sound.id]
        XCTAssertEqual(held?.fromAnotherAccount, true)
        XCTAssertEqual(held?.keepOnThisDevice, false)
        let leaked = await cloud.stored(in: "account-B").keys.filter { $0.contains(made.sound.id.uuidString) }
        XCTAssertEqual(leaked, [], "Nothing of account A's sound goes into account B.")

        // Meanwhile macB, still on account A, trains a version macA has never seen.
        let extra = try await train(b, sound: made.sound.id, name: "Only on B")
        await b.sync()

        // macA signs back in to account A.
        await cloud.signIn("account-A", device: "macA")
        await a.sync()
        try await assertEqual(await a.snapshot().status, .unavailable(.accountChanged))
        await a.engine.useCurrentAccount()
        await a.settle()
        await a.sync()
        await a.sync()
        await b.sync()

        let deletes = await cloud.deletes(by: "macA")
        XCTAssertEqual(deletes, [], "Coming back to an account never deletes anything from it.")
        let onB = try await b.sound(made.sound.id)
        XCTAssertEqual(Set(onB.versions.map(\.id)), [made.version.id, extra.id])
        XCTAssertTrue(FileManager.default.fileExists(atPath: b.store.versionURL(extra.id, in: made.sound.id).path))
        let onA = try await a.sound(made.sound.id)
        XCTAssertEqual(Set(onA.versions.map(\.id)), [made.version.id, extra.id], "The sound rejoins its account and catches up.")
        XCTAssertTrue(FileManager.default.fileExists(atPath: a.store.versionURL(extra.id, in: made.sound.id).path))
        let back = await a.snapshot().sounds[made.sound.id]
        XCTAssertEqual(back?.fromAnotherAccount, false)
        XCTAssertEqual(back?.inCloud, true)
        let record = await cloud.record(SoundSyncRecordID(.sound, made.sound.id), in: "account-A")
        XCTAssertNotNil(record)
    }

    func testTurningSyncOffDuringAFetchLeavesNothingUnfetched() async throws {
        let a = await device("macA")
        var made: [UUID] = []
        for name in ["One", "Two", "Three"] { made.append(try await makeSound(on: a, name: name).sound.id) }
        await a.sync()

        let b = await device("macB", enabled: false)
        await b.transport.setFetchChunkSize(2)
        let engine = b.engine
        // Sync goes off after the first part of the fetch; the rest of it, and its state, still arrive, late.
        await b.transport.afterFirstFetchChunk { await engine.setEnabled(false) }
        await b.engine.setEnabled(true)
        await b.settle()
        try await assertEqual(await b.snapshot().status, .off)
        let partial = try await b.sounds().count
        XCTAssertLessThan(partial, 3)

        await b.transport.setFetchChunkSize(.max)
        await b.enable()
        await b.sync()
        for id in made { await assertTrue(await b.has(id), "A change fetched after sync went off is fetched again.") }
    }

    func testAFileICloudRefusesAsTooLargeStaysHereAndIsNotSentAgain() async throws {
        let a = await device("macA")
        let made = try await makeSound(on: a)
        let clipSize = try XCTUnwrap(try a.store.clipURL(made.clip, in: made.sound.id).resourceValues(forKeys: [.fileSizeKey]).fileSize)
        // Room for the version file, not for the recording.
        await cloud.setRequestLimit(Int64(clipSize - 1))
        await a.sync()

        let version = await cloud.record(SoundSyncRecordID(.versionFile, made.version.id))
        XCTAssertNotNil(version, "A batch refused as too large goes again in halves.")
        let clip = await cloud.record(SoundSyncRecordID(.clipFile, made.clip.id))
        XCTAssertNil(clip)
        try await assertEqual(await a.state(made.clip.id), .failed(.tooLarge))
        XCTAssertEqual(SoundSyncItemFailure.tooLarge.message, "Too large for iCloud, so it stays on this device.")

        let refused = await cloud.refusedRequests
        await a.sync()
        await a.relaunch()
        await a.sync()
        try await assertEqual(await cloud.refusedRequests, refused, "A file iCloud won't take isn't sent again.")
        try await assertEqual(await a.state(made.clip.id), .failed(.tooLarge))
        if case .upToDate = await a.snapshot().status {} else { XCTFail("Expected up to date") }
    }

    func testAFileOverTheUploadLimitIsNeverSent() async throws {
        let a = await device("macA") { $0.maximumUploadBytes = 1_000 }
        let made = try await makeSound(on: a)
        await a.sync()
        let attempts = await cloud.saves(by: "macA", of: SoundSyncRecordID(.clipFile, made.clip.id))
        XCTAssertEqual(attempts, 0)
        try await assertEqual(await cloud.refusedRequests, 0)
        try await assertEqual(await a.state(made.clip.id), .failed(.tooLarge))
        try await assertEqual(await a.state(made.version.id), .inCloudAndHere, "Files under the limit go up as usual.")
    }

    func testARecordICloudLostIsSavedAgainNotDeletedHere() async throws {
        let a = await device("macA")
        let made = try await makeSound(on: a)
        await a.sync()
        // The server loses the record without a delete in its change feed.
        await cloud.forget(SoundSyncRecordID(.version, made.version.id))
        try await a.store.renameVersion(made.version.id, in: made.sound.id, to: "Kept")
        await a.sync()

        let here = try await a.sound(made.sound.id).version(made.version.id)
        XCTAssertEqual(here?.name, "Kept", "An unknown-item reply never deletes anything here.")
        XCTAssertTrue(FileManager.default.fileExists(atPath: a.store.versionURL(made.version.id, in: made.sound.id).path))
        let record = try await XCTUnwrapAsync(await cloud.record(SoundSyncRecordID(.version, made.version.id)))
        XCTAssertEqual(try SoundSyncPayload.version(from: record).name, "Kept", "It is saved again as new.")
    }

    func testAnEditThatMeetsADeleteFromElsewhereStillLosesToIt() async throws {
        let a = await device("macA")
        let b = await device("macB")
        let made = try await makeSound(on: a)
        await a.sync()
        await b.sync()
        _ = try await b.store.deleteVersion(made.version.id, from: made.sound.id)
        await b.sync()

        try await a.store.renameVersion(made.version.id, in: made.sound.id, to: "Edited")
        await a.settle()
        // macA sends before it has heard of the delete: the save is answered "unknown item".
        try await a.transport.sendChanges()
        await a.settle()
        try await assertTrue(try await a.sound(made.sound.id).version(made.version.id) != nil, "The reply alone deletes nothing.")
        await a.sync()
        try await assertTrue(try await a.sound(made.sound.id).versions.isEmpty, "The delete arrives in the fetch and wins.")
        let left = await cloud.stored.keys.filter { $0.contains(made.version.id.uuidString) }
        XCTAssertEqual(left, [])
    }

    func testADeleteElsewhereKeepsWorkThatNeverReachedICloud() async throws {
        let a = await device("macA")
        let b = await device("macB")
        let made = try await makeSound(on: a)
        await a.sync()
        await b.sync()
        // macA trains a version that hasn't gone up yet when macB deletes the sound.
        let unsent = try await train(a, sound: made.sound.id, name: "Not sent yet")
        try await b.store.delete(made.sound.id)
        await b.sync()
        await a.sync()

        let kept = try await a.sound(made.sound.id)
        XCTAssertEqual(kept.versions.map(\.id), [unsent.id], "Work iCloud never had stays.")
        XCTAssertTrue(kept.clips.isEmpty, "What iCloud had goes, as the delete asked.")
        XCTAssertTrue(FileManager.default.fileExists(atPath: a.store.versionURL(unsent.id, in: made.sound.id).path))
        let state = await a.snapshot().sounds[made.sound.id]
        XCTAssertEqual(state?.keptAfterDeleteElsewhere, true)
        XCTAssertEqual(state?.keepOnThisDevice, true)
        try await assertEqual(await a.state(unsent.id), .onThisDeviceOnly)
        let left = await cloud.stored.keys.filter { $0.contains(made.sound.id.uuidString) || $0.contains(unsent.id.uuidString) }
        XCTAssertEqual(left, [], "Keeping it here doesn't put it back in iCloud.")
        await b.sync()
        await assertFalse(await b.has(made.sound.id))

        // Letting it sync again later is the musician's choice: it goes up as it is here, and the device that deleted
        // it takes it back rather than deleting it again.
        clock.advance()
        try await a.engine.setKeepOnThisDevice(false, sound: made.sound.id)
        await a.sync()
        await b.sync()
        try await assertEqual(try await b.sound(made.sound.id).versions.map(\.id), [unsent.id])
        try await assertEqual(await a.snapshot().sounds[made.sound.id]?.keptAfterDeleteElsewhere, false)
    }

    func testAVersionWhoseFileIsForAnotherModelThanItsRecordSaysIsRejected() async throws {
        let a = await device("macA")
        let made = try await makeSound(on: a)
        await a.sync()
        // The record claims Detailed; the file is a Fast adapter.
        var record = try await XCTUnwrapAsync(await cloud.record(SoundSyncRecordID(.version, made.version.id)))
        var version = try SoundSyncPayload.version(from: record)
        version.model = .sft
        record[.payload] = .data(try SoundSyncPayload.encode(version))
        record.systemFields = nil
        record.changeTag = nil
        await cloud.inject(record)

        let b = await device("macB")
        await b.sync()
        let state = await b.state(made.version.id)
        guard case .failed(.damaged(let reason)) = state else { return XCTFail("Expected a rejected file, got \(String(describing: state))") }
        XCTAssertTrue(reason.contains("different model"), reason)
        XCTAssertFalse(FileManager.default.fileExists(atPath: b.store.versionURL(made.version.id, in: made.sound.id).path))
    }

    func testAnEditMadeWhileItsRecordIsOnTheWayStillGoesUp() async throws {
        let a = await device("macA")
        let b = await device("macB")
        let made = try await makeSound(on: a)
        await a.sync()
        await b.sync()
        try await a.store.rename(made.sound.id, to: "First")
        await a.settle()
        let store = a.store
        let id = made.sound.id
        await a.transport.beforeNextBatchReachesServer {
            try? await store.rename(id, to: "Second")
            try? await Task.sleep(for: .milliseconds(50))
        }
        await a.sync()
        await a.sync()
        await b.sync()
        try await assertEqual(try await b.sound(made.sound.id).name, "Second")
        try await assertEqual(try await a.sound(made.sound.id).name, "Second")
    }

    @MainActor
    func testRefreshesCollapseAndAPushOnlyFetches() async throws {
        let suite = "cantis-sync-tests-\(UUID().uuidString)"
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        defaults.set(true, forKey: SoundSync.enabledKey)
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("Cantis-sync-facade-\(UUID())", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let transport = FakeSoundTransport(cloud: cloud, device: "phone")
        let clock = clock!
        let sync = SoundSync(store: SoundLibraryStore(root: root.appendingPathComponent("Sounds")),
                             folder: root.appendingPathComponent("Sync"), policy: .activeVersions, defaults: defaults,
                             makeTransport: { transport }, now: { clock.now })
        defer { sync.shutdown() }
        sync.start()
        await sync.settle()
        let afterLaunch = await cloud.requestCount("phone", "fetch")
        XCTAssertEqual(afterLaunch, 1)

        // Becoming active again and again right after launch costs nothing.
        for _ in 0..<10 { sync.refreshIfStale() }
        await sync.settle()
        let afterActivations = await cloud.requestCount("phone", "fetch")
        XCTAssertEqual(afterActivations, afterLaunch)

        // Requests made while a sync runs collapse into one more.
        clock.advance(SoundSync.refreshInterval + 1)
        for _ in 0..<10 { sync.refresh() }
        for _ in 0..<20 {
            await sync.settle()
            try await Task.sleep(for: .milliseconds(10))
        }
        let fetches = await cloud.requestCount("phone", "fetch") - afterLaunch
        XCTAssertTrue((1...2).contains(fetches), "Expected one sync and at most one more, got \(fetches)")

        // A push fetches and sends nothing.
        let sends = await cloud.requestCount("phone", "send")
        let before = await cloud.requestCount("phone", "fetch")
        let outcome = await sync.fetchForPush()
        XCTAssertEqual(outcome, false, "Nothing new arrived.")
        let fetchesAfterPush = await cloud.requestCount("phone", "fetch")
        let sendsAfterPush = await cloud.requestCount("phone", "send")
        XCTAssertEqual(fetchesAfterPush, before + 1)
        XCTAssertEqual(sendsAfterPush, sends)
    }

    @MainActor
    func testAConsumedArrivalDoesNotComeBackFromAnOlderSnapshot() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("Cantis-sync-arrivals-\(UUID())", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let defaults = try XCTUnwrap(UserDefaults(suiteName: "cantis-sync-tests-\(UUID().uuidString)"))
        let sync = SoundSync(store: SoundLibraryStore(root: root.appendingPathComponent("Sounds")),
                             folder: root.appendingPathComponent("Sync"), policy: .everything, defaults: defaults, makeTransport: nil)
        let arrival = SoundSyncArrival(id: UUID(), sound: UUID(), name: "Version 2")
        var snapshot = SoundSyncSnapshot()
        snapshot.arrivals = [arrival]
        sync.apply(snapshot)
        XCTAssertEqual(sync.arrivals, [arrival])
        sync.consumeArrival(arrival.id)
        // A snapshot the engine made before it heard of the consume.
        sync.apply(snapshot)
        XCTAssertTrue(sync.arrivals.isEmpty, "An arrival is animated once.")
    }

    // MARK: Work whose file never reached iCloud

    enum DeleteOrder { case oneFetch, soundFirst, itemFirst, splitAcrossFetches }

    /// On macA, a recording or version whose record went up while its file couldn't (iCloud full), and macB, which
    /// has seen the record, both in sync otherwise.
    private func makeItemWithoutFile(_ kind: SoundSyncRecordKind) async throws
        -> (a: SyncTestDevice, b: SyncTestDevice, made: (sound: SoundProject, clip: SoundSourceClip, version: SoundVersion), item: UUID) {
        let a = await device("macA")
        let b = await device("macB")
        let made = try await makeSound(on: a)
        await a.sync()
        await b.sync()
        let used = await cloud.usedBytes
        await cloud.setQuota(used)
        let item: UUID
        if kind == .version {
            item = try await train(a, sound: made.sound.id, name: "Unsent").id
        } else {
            _ = try await a.store.addClips([recording(660)], to: made.sound.id)
            await a.settle()
            let clips = try await a.sound(made.sound.id).clips
            item = try XCTUnwrap(clips.first { $0.id != made.clip.id }?.id)
        }
        await a.sync()
        let record = SoundSyncRecordID(kind, item)
        let uploaded = await cloud.record(record)
        XCTAssertNotNil(uploaded, "Its record went up.")
        let file = await cloud.record(try XCTUnwrap(record.fileRecord))
        XCTAssertNil(file, "Its file didn't.")
        await b.sync()
        return (a, b, made, item)
    }

    private func assertUnsentItemSurvivesItsSoundBeingDeletedElsewhere(_ kind: SoundSyncRecordKind, order: DeleteOrder,
                                                                       file: StaticString = #filePath, line: UInt = #line) async throws {
        let (a, b, made, item) = try await makeItemWithoutFile(kind)
        let id = made.sound.id
        try await b.store.delete(id)
        await b.sync()

        let sound = [SoundSyncRecordID(.sound, id)]
        let items = [SoundSyncRecordID(.clip, made.clip.id), SoundSyncRecordID(.version, made.version.id), SoundSyncRecordID(kind, item)]
        switch order {
        case .oneFetch:
            break
        case .soundFirst:
            await a.engine.handle(.fetched(modified: [], deleted: sound))
            await a.engine.handle(.fetched(modified: [], deleted: items))
        case .itemFirst:
            await a.engine.handle(.fetched(modified: [], deleted: items))
            await a.engine.handle(.fetched(modified: [], deleted: sound))
        case .splitAcrossFetches:
            // One delete per event, in the order the server took them: the sound's first.
            await a.transport.setFetchChunkSize(1)
        }
        await a.sync()
        await cloud.setQuota(.max)
        await a.sync()
        await b.sync()

        let kept = try await a.sound(id)
        XCTAssertEqual(kept.clips.map(\.id) + kept.versions.map(\.id), [item], "Only the work iCloud never had stays.", file: file, line: line)
        let url = kind == .version ? a.store.versionURL(item, in: id) : try a.store.clipURL(XCTUnwrap(kept.clips.first), in: id)
        XCTAssertTrue(FileManager.default.fileExists(atPath: url.path), "Its file is still here.", file: file, line: line)
        let state = await a.snapshot().sounds[id]
        XCTAssertEqual(state?.keptAfterDeleteElsewhere, true, file: file, line: line)
        let itemState = await a.state(item)
        XCTAssertEqual(itemState, .onThisDeviceOnly, file: file, line: line)
        let left = await cloud.stored.keys.filter { $0.contains(id.uuidString) || $0.contains(item.uuidString) }
        XCTAssertEqual(left, [], "Keeping it here doesn't put it back in iCloud.", file: file, line: line)
        let onB = await b.has(id)
        XCTAssertFalse(onB, file: file, line: line)
    }

    func testAVersionWhoseFileNeverReachedICloudSurvivesItsSoundBeingDeletedElsewhereInOneFetch() async throws {
        try await assertUnsentItemSurvivesItsSoundBeingDeletedElsewhere(.version, order: .oneFetch)
    }

    func testAVersionWhoseFileNeverReachedICloudSurvivesTheSoundDeleteArrivingFirst() async throws {
        try await assertUnsentItemSurvivesItsSoundBeingDeletedElsewhere(.version, order: .soundFirst)
    }

    func testAVersionWhoseFileNeverReachedICloudSurvivesItsOwnDeleteArrivingFirst() async throws {
        try await assertUnsentItemSurvivesItsSoundBeingDeletedElsewhere(.version, order: .itemFirst)
    }

    func testAVersionWhoseFileNeverReachedICloudSurvivesDeletesSplitAcrossFetches() async throws {
        try await assertUnsentItemSurvivesItsSoundBeingDeletedElsewhere(.version, order: .splitAcrossFetches)
    }

    func testARecordingWhoseFileNeverReachedICloudSurvivesItsSoundBeingDeletedElsewhereInOneFetch() async throws {
        try await assertUnsentItemSurvivesItsSoundBeingDeletedElsewhere(.clip, order: .oneFetch)
    }

    func testARecordingWhoseFileNeverReachedICloudSurvivesTheSoundDeleteArrivingFirst() async throws {
        try await assertUnsentItemSurvivesItsSoundBeingDeletedElsewhere(.clip, order: .soundFirst)
    }

    func testARecordingWhoseFileNeverReachedICloudSurvivesItsOwnDeleteArrivingFirst() async throws {
        try await assertUnsentItemSurvivesItsSoundBeingDeletedElsewhere(.clip, order: .itemFirst)
    }

    func testARecordingWhoseFileNeverReachedICloudSurvivesDeletesSplitAcrossFetches() async throws {
        try await assertUnsentItemSurvivesItsSoundBeingDeletedElsewhere(.clip, order: .splitAcrossFetches)
    }

    private func assertUnsentItemDeletedElsewhereStaysHere(_ kind: SoundSyncRecordKind,
                                                           file: StaticString = #filePath, line: UInt = #line) async throws {
        let (a, b, made, item) = try await makeItemWithoutFile(kind)
        let id = made.sound.id
        if kind == .version { _ = try await b.store.deleteVersion(item, from: id) } else { try await b.store.remove(item, from: id) }
        await b.sync()
        await a.sync()
        await cloud.setQuota(.max)
        await a.sync()
        await b.sync()

        let here = try await a.sound(id)
        XCTAssertTrue(here.clips.contains { $0.id == item } || here.version(item) != nil,
                      "No other device could have had its audio: it stays here.", file: file, line: line)
        let itemState = await a.state(item)
        XCTAssertEqual(itemState, .onThisDeviceOnly, file: file, line: line)
        let state = await a.snapshot().sounds[id]
        XCTAssertEqual(state?.itemsKeptAfterDeleteElsewhere, [item], file: file, line: line)
        XCTAssertEqual(state?.inCloud, true, "The sound itself still syncs.", file: file, line: line)
        let left = await cloud.stored.keys.filter { $0.contains(item.uuidString) }
        XCTAssertEqual(left, [], "It isn't sent again.", file: file, line: line)

        try await a.store.rename(id, to: "Still syncing")
        await a.sync()
        await b.sync()
        let onB = try await b.sound(id)
        XCTAssertEqual(onB.name, "Still syncing", file: file, line: line)
        XCTAssertFalse(onB.clips.contains { $0.id == item } || onB.version(item) != nil, file: file, line: line)
    }

    func testAVersionDeletedElsewhereWhoseFileNeverLeftThisDeviceStaysHere() async throws {
        try await assertUnsentItemDeletedElsewhereStaysHere(.version)
    }

    func testARecordingDeletedElsewhereWhoseFileNeverLeftThisDeviceStaysHere() async throws {
        try await assertUnsentItemDeletedElsewhereStaysHere(.clip)
    }

    func testKeepingASoundOnlyOnAnotherDeviceKeepsWorkWhoseFileNeverReachedICloud() async throws {
        let (a, b, made, item) = try await makeItemWithoutFile(.version)
        let id = made.sound.id
        try await b.engine.setKeepOnThisDevice(true, sound: id)
        await b.sync()
        await b.sync()
        await a.sync()

        let kept = try await a.sound(id)
        XCTAssertEqual(kept.versions.map(\.id), [item])
        XCTAssertTrue(FileManager.default.fileExists(atPath: a.store.versionURL(item, in: id).path))
        try await assertEqual(await a.snapshot().sounds[id]?.keptAfterDeleteElsewhere, true)
        let onB = try await b.sound(id)
        XCTAssertEqual(onB.versions.map(\.id).contains(made.version.id), true, "macB keeps its own copy.")
        let left = await cloud.stored.keys.filter { $0.contains(id.uuidString) }
        XCTAssertEqual(left, [], "The sound left iCloud, as macB asked.")
    }

    // MARK: Builds without iCloud

    @MainActor
    func testABuildWithoutTheEntitlementSaysSoAndNeverConnects() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("Cantis-sync-noentitlement-\(UUID())")
        defer { try? FileManager.default.removeItem(at: root) }
        let suite = "Cantis-sync-tests-\(UUID())"
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        let sync = SoundSync(store: SoundLibraryStore(root: root.appendingPathComponent("Sounds")),
                             folder: root.appendingPathComponent("Sync"), policy: .everything, defaults: defaults, makeTransport: nil)
        XCTAssertFalse(sync.isEnabled, "Sync is off by default.")
        XCTAssertFalse(sync.isAvailableInThisBuild)
        sync.start()
        await sync.settle()
        XCTAssertEqual(sync.status, .off)
        sync.setEnabled(true)
        XCTAssertTrue(defaults.bool(forKey: SoundSync.enabledKey))
        await sync.settle()
        XCTAssertEqual(sync.status, .unavailable(.notInThisBuild))
        sync.shutdown()
    }

    func testTheTestRunnerHasNoCloudKitEntitlement() {
        XCTAssertFalse(CloudEntitlement.hasCloudKit(container: CloudKitSoundTransport.containerIdentifier))
    }

    func testEntitlementsAreReadFromASignedExecutable() throws {
        // A system app with entitlements stands in for a device build: the same code reads an iPhone app's signature.
        let candidates = ["/System/Applications/Notes.app/Contents/MacOS/Notes",
                          "/System/Applications/Music.app/Contents/MacOS/Music",
                          "/System/Applications/Calendar.app/Contents/MacOS/Calendar"]
        guard let path = candidates.first(where: { FileManager.default.fileExists(atPath: $0) }) else {
            throw XCTSkip("No signed system app to read.")
        }
        let entitlements = try CloudEntitlement.signedEntitlements(ofExecutableAt: URL(fileURLWithPath: path))
        XCTAssertFalse(entitlements.isEmpty)
        XCTAssertThrowsError(try CloudEntitlement.entitlements(inSignature: Data([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11])))
    }

    func testRecordNamesRoundTripAndRejectAnythingElse() {
        for kind in SoundSyncRecordKind.allCases {
            let id = SoundSyncRecordID(kind, UUID())
            XCTAssertEqual(SoundSyncRecordID(name: id.name), id)
        }
        XCTAssertNil(SoundSyncRecordID(name: "sound-not-a-uuid"))
        XCTAssertNil(SoundSyncRecordID(name: "thing-\(UUID().uuidString)"))
        XCTAssertNil(SoundSyncRecordID(name: "sound-\(UUID().uuidString.lowercased())"))
    }
}

func XCTUnwrapAsync<T>(_ value: @autoclosure () async throws -> T?, file: StaticString = #filePath, line: UInt = #line) async throws -> T {
    let resolved = try await value()
    return try XCTUnwrap(resolved, file: file, line: line)
}

func assertEqual<T: Equatable>(_ expression: @autoclosure () async throws -> T, _ expected: @autoclosure () -> T,
                               _ message: @autoclosure () -> String = "", file: StaticString = #filePath, line: UInt = #line) async rethrows {
    let value = try await expression()
    XCTAssertEqual(value, expected(), message(), file: file, line: line)
}

func assertTrue(_ expression: @autoclosure () async throws -> Bool, _ message: @autoclosure () -> String = "",
                file: StaticString = #filePath, line: UInt = #line) async rethrows {
    let value = try await expression()
    XCTAssertTrue(value, message(), file: file, line: line)
}

func assertFalse(_ expression: @autoclosure () async throws -> Bool, _ message: @autoclosure () -> String = "",
                 file: StaticString = #filePath, line: UInt = #line) async rethrows {
    let value = try await expression()
    XCTAssertFalse(value, message(), file: file, line: line)
}

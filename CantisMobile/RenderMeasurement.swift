import Darwin
import Foundation
import os

struct RenderMeasurement: Codable, Identifiable, Sendable {
    struct Sample: Codable, Sendable {
        let elapsed: Double
        let phase: String
        let footprint: UInt64
        let processPeak: Int64
        let headroom: UInt64
        let thermalState: Int
    }

    enum Status: String, Codable, Sendable { case running, complete, cancelled, failed, interrupted }
    let id: UUID
    let started: Date
    let preset: MobilePreset
    let prompt: String
    let lyrics: String
    let seed: Int
    // Reports created before profile selection used SFT with 60 steps and guidance 15.
    let profile: MobileRenderProfile?
    let steps: Int?
    let guidanceScale: Double?
    let decoderCompute: MobileDecoderCompute?
    let pairedGuidance: Bool?
    var composition: MobileComposition?
    var specializations: [DecoderSpecialization]?
    /// The take's own length. A take from a clip is as long as the clip; older reports decode as nil and were
    /// as long as their preset.
    var seconds: Double?
    var takeSeconds: Double { seconds ?? Double(preset.rawValue) }
    var renderProfile: MobileRenderProfile { profile ?? .sft }
    var mode: GenerationMode { composition?.mode ?? .text2music }
    private(set) var systemVersion = ProcessInfo.processInfo.operatingSystemVersionString
    private(set) var physicalMemory = ProcessInfo.processInfo.physicalMemory
    var status: Status = .running
    var phase = "Preparing"
    var elapsed = 0.0
    var sampledPeak: UInt64 = 0
    var initialProcessPeak: Int64 = 0
    var processPeak: Int64 = 0
    var minimumHeadroom: UInt64?
    var checkpoints: [Sample] = []
    var error: String?
    var errorCodes: [String]?
    /// The take's generated cover, an image in its folder (see `TakeCoverFile`). Nil shows the procedural print. Older
    /// reports have no such key and decode as nil.
    var coverFileName: String?
    /// The take's audio file in its folder, named for the format it was saved in (`track.m4a`, or `track.wav` when
    /// the musician stores takes uncompressed).
    var audioFileName: String?
    /// The personal sound the take was rendered in and the version it used, as the Mac's takes record them. Takes
    /// without a sound, and reports from earlier builds, have none.
    var soundID: UUID?
    var soundName: String?
    var soundVersionID: UUID?
    var soundVersionName: String?
    var peakIsExact: Bool { processPeak > 0 && processPeak > initialProcessPeak }
    var peakBytes: UInt64 { peakIsExact ? UInt64(processPeak) : sampledPeak }

    var folder: URL { Self.renders.appending(path: id.uuidString, directoryHint: .isDirectory) }
    var audio: URL {
        let name = audioFileName.flatMap { $0.contains("/") || $0.hasPrefix(".") ? nil : $0 } ?? "track.m4a"
        return folder.appending(path: name, directoryHint: .notDirectory)
    }
    var json: URL { folder.appending(path: "metrics.json") }

    /// The library recording this take was made from (reimagined or changed), when its source came from one.
    var sourceRecordingID: UUID? {
        guard let composition, composition.mode.requiresSourceAudio else { return nil }
        return composition.source?.recordingID
    }

    /// The finished takes in `history` made from the recording `id`, newest first as `history` keeps them.
    static func takes(from id: UUID, in history: [Self]) -> [Self] {
        history.filter { $0.status == .complete && $0.sourceRecordingID == id }
    }

    /// How many finished takes each recording has, for "2 takes" under a recording.
    static func takeCounts(in history: [Self]) -> [UUID: Int] {
        history.reduce(into: [:]) { counts, take in
            guard take.status == .complete, let id = take.sourceRecordingID else { return }
            counts[id, default: 0] += 1
        }
    }
    static var renders: URL { URL.documentsDirectory.appending(path: "Renders", directoryHint: .isDirectory) }

    static func loadHistory(in directory: URL, keeping cachedRuns: [Self], excluding activeID: UUID?) -> [Self] {
        let folders: [URL]
        do {
            folders = try FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: [.isDirectoryKey])
        } catch let error as CocoaError where error.code == .fileReadNoSuchFile || error.code == .fileNoSuchFile {
            return []
        } catch {
            return cachedRuns
        }

        let cached = Dictionary(uniqueKeysWithValues: cachedRuns.map { ($0.id, $0) })
        var seen: Set<UUID> = []
        return folders.compactMap { folder in
            guard let id = UUID(uuidString: folder.lastPathComponent), id != activeID,
                  (try? folder.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true,
                  seen.insert(id).inserted else { return nil }
            if let existing = cached[id] { return existing }
            let url = folder.appending(path: "metrics.json")
            guard let data = try? Data(contentsOf: url),
                  var run = try? JSONDecoder().decode(Self.self, from: data),
                  run.id == id else { return nil }
            if run.status == .running {
                run.status = .interrupted
                // Preserve build-specific measurements on older reports.
                if var fields = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] {
                    fields["status"] = run.status.rawValue
                    try? JSONSerialization.data(withJSONObject: fields, options: [.prettyPrinted, .sortedKeys])
                        .write(to: url, options: .atomic)
                }
            }
            return run
        }.sorted { $0.started > $1.started }
    }

    mutating func sample(elapsed seconds: Double, checkpoint: Bool) {
        elapsed = seconds
        var info = task_vm_info_data_t()
        let capacity = MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size
        var count = mach_msg_type_number_t(capacity)
        let result = withUnsafeMutablePointer(to: &info) { pointer in
            pointer.withMemoryRebound(to: integer_t.self, capacity: capacity) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        guard result == KERN_SUCCESS else { return }
        let available = UInt64(os_proc_available_memory())
        if checkpoints.isEmpty { initialProcessPeak = info.ledger_phys_footprint_peak }
        sampledPeak = max(sampledPeak, info.phys_footprint)
        processPeak = max(processPeak, info.ledger_phys_footprint_peak)
        minimumHeadroom = min(minimumHeadroom ?? available, available)
        if checkpoint {
            checkpoints.append(Sample(elapsed: seconds, phase: phase, footprint: info.phys_footprint,
                                      processPeak: processPeak, headroom: available,
                                      thermalState: ProcessInfo.processInfo.thermalState.rawValue))
        }
    }

    /// Records a new cover file name in the saved report without re-encoding it, so fields an older build wrote
    /// are kept.
    func saveCoverFileName() throws {
        let data = try Data(contentsOf: json)
        guard var fields = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw CocoaError(.fileReadCorruptFile)
        }
        fields["coverFileName"] = coverFileName ?? NSNull()
        if coverFileName == nil { fields.removeValue(forKey: "coverFileName") }
        try JSONSerialization.data(withJSONObject: fields, options: [.prettyPrinted, .sortedKeys]).write(to: json, options: .atomic)
    }

    func save() throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(self).write(to: json, options: .atomic)
    }
}

extension RenderMeasurement: TakeCoverHolding {
    /// The cover file in the take's folder, if it has one and it is still there. Deleting the take removes its
    /// folder, cover included.
    var coverURL: URL? {
        guard let coverFileName, TakeCoverFile.isCover(named: coverFileName), !coverFileName.contains("/") else { return nil }
        let url = folder.appending(path: coverFileName, directoryHint: .notDirectory)
        return FileManager.default.fileExists(atPath: url.path) ? url : nil
    }
}

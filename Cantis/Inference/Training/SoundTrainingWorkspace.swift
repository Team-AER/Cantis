import CryptoKit
import Darwin
import Foundation

/// A project can have one pending training job, for one model. Its manifest points to a complete
/// immutable checkpoint, so interruption during replacement leaves an earlier step usable. The marker names the
/// model it tunes, and a run only resumes for that model.
final class SoundTrainingWorkspace {
    struct Job: Codable {
        let id: UUID
        let recipe: String
        let totalSteps: Int
        let seed: UInt64
        var completedSteps: Int
        /// Jobs saved before these were recorded used the default learning rate from a fresh adapter.
        var learningRate: Double?
        var startingVersionID: UUID?
        /// Loss for each completed update, so a resumed run keeps its whole curve.
        var losses: [Float]?
        /// The name chosen for the version, kept through a pause and a relaunch.
        var versionName: String?
        /// The built-in model the job tunes. Jobs paused before other models could be tuned were all Fast.
        var model: DiTVariant?

        var tunedModel: DiTVariant { model ?? .turbo }
    }

    let root: URL
    let examples: URL
    private let checkpoints: URL
    private let lock: Int32
    private let fm = FileManager.default

    init(output: URL) throws {
        root = output.appendingPathComponent("Training")
        examples = root.appendingPathComponent("Examples")
        checkpoints = root.appendingPathComponent("Checkpoints")
        try fm.createDirectory(at: examples, withIntermediateDirectories: true)
        try fm.createDirectory(at: checkpoints, withIntermediateDirectories: true)
        let fd = open(root.appendingPathComponent("run.lock").path, O_RDWR | O_CREAT | O_CLOEXEC, 0o600)
        guard fd >= 0 else { throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
        guard flock(fd, LOCK_EX | LOCK_NB) == 0 else {
            close(fd)
            throw AdapterTrainingError.invalid("This sound already has a training job running.")
        }
        lock = fd
    }

    deinit { close(lock) }

    static func pending(output: URL) -> Job? {
        let file = output.appendingPathComponent("Training/job.json")
        guard let data = try? Data(contentsOf: file), let job = try? JSONDecoder().decode(Job.self, from: data),
              (1...1000).contains(job.totalSteps), (0...job.totalSteps).contains(job.completedSteps) else { return nil }
        // If the app stopped between publishing the version and removing the marker,
        // the atomic rename already completed the job. A sound saved before versions
        // kept its one adapter beside the Versions folder until the library moved it.
        let published = [publishedVersion(job, output: output), output.appendingPathComponent("adapter.safetensors")]
        if published.contains(where: { (try? SafetensorsReader(url: $0))?.metadata["trainingJobID"] == job.id.uuidString }) {
            // Finish the cleanup the stopped process didn't, so the marker can't resurface later.
            discardJob(publishing: job.id, output: output)
            return nil
        }
        return job
    }

    /// Remove the marker and checkpoints of the job that published `versionID`, if the marker is still
    /// there. A job's version exists only once its run has published it, so no run still needs them.
    static func discardJob(publishing versionID: UUID, output: URL) {
        let training = output.appendingPathComponent("Training")
        let marker = training.appendingPathComponent("job.json")
        guard let data = try? Data(contentsOf: marker), let job = try? JSONDecoder().decode(Job.self, from: data),
              job.id == versionID else { return }
        try? FileManager.default.removeItem(at: marker)
        let checkpoints = training.appendingPathComponent("Checkpoints")
        let saved = (try? FileManager.default.contentsOfDirectory(at: checkpoints, includingPropertiesForKeys: nil)) ?? []
        for entry in saved where entry.lastPathComponent.hasPrefix(job.id.uuidString + "-") {
            try? FileManager.default.removeItem(at: entry)
        }
    }

    /// Each job publishes a new version named after the job, so finishing never replaces an earlier version.
    static func publishedVersion(_ job: Job, output: URL) -> URL {
        output.appendingPathComponent("Versions").appendingPathComponent(job.id.uuidString + ".safetensors")
    }

    func begin(output: URL, recipe: String, steps: Int, exampleKeys: Set<String>, resume: Bool,
               learningRate: Double = SoundTrainingRecipe.defaultLearningRate, startingVersionID: UUID? = nil,
               versionName: String? = nil, model: DiTVariant = .turbo) throws -> Job {
        if resume {
            guard let job = Self.pending(output: output), job.tunedModel == model, job.recipe == recipe, job.totalSteps == steps else {
                throw AdapterTrainingError.invalid("The recordings, captions, or model have changed. Start a new training run.")
            }
            if job.completedSteps > 0 && !fm.fileExists(atPath: checkpoint(job).path) {
                throw AdapterTrainingError.invalid("The training checkpoint is missing. Start a new training run.")
            }
            prune(except: job, exampleKeys: exampleKeys)
            return job
        }
        let job = Job(id: UUID(), recipe: recipe, totalSteps: steps, seed: .random(in: .min ... .max), completedSteps: 0,
                      learningRate: learningRate, startingVersionID: startingVersionID, losses: [],
                      versionName: versionName?.isEmpty == false ? versionName : nil, model: model)
        try commit(job)
        prune(except: job, exampleKeys: exampleKeys)
        return job
    }

    func checkpoint(_ job: Job) -> URL {
        checkpoints.appendingPathComponent("\(job.id.uuidString)-\(job.completedSteps).safetensors")
    }

    func record(_ trainer: SoundLoRATrainer, losses: [Float], job: inout Job) throws {
        guard trainer.completedSteps > job.completedSteps else { return }
        var next = job
        next.completedSteps = trainer.completedSteps
        next.losses = Array(losses.prefix(trainer.completedSteps))
        try trainer.saveCheckpoint(to: checkpoint(next))
        try commit(next)
        if job.completedSteps > 0 { try? fm.removeItem(at: checkpoint(job)) }
        job = next
    }

    func finish(_ job: Job) {
        try? fm.removeItem(at: root.appendingPathComponent("job.json"))
        try? fm.removeItem(at: checkpoint(job))
    }

    private func commit(_ job: Job) throws {
        try JSONEncoder().encode(job).write(to: root.appendingPathComponent("job.json"), options: .atomic)
    }

    private func prune(except job: Job, exampleKeys: Set<String>) {
        let keep = checkpoint(job).lastPathComponent
        let old = (try? fm.contentsOfDirectory(at: checkpoints, includingPropertiesForKeys: nil)) ?? []
        for entry in old where entry.pathExtension == "safetensors" && entry.lastPathComponent != keep {
            try? fm.removeItem(at: entry)
        }
        let cached = (try? fm.contentsOfDirectory(at: examples, includingPropertiesForKeys: nil)) ?? []
        for entry in cached where entry.pathExtension == "safetensors" {
            let key = entry.deletingPathExtension().lastPathComponent
            if key.count == 64 && key.allSatisfy(\.isHexDigit) && !exampleKeys.contains(key) {
                try? fm.removeItem(at: entry)
            }
        }
        let staged = (try? fm.contentsOfDirectory(at: root, includingPropertiesForKeys: nil)) ?? []
        for entry in staged where entry.pathExtension == "safetensors" {
            let stem = entry.deletingPathExtension().lastPathComponent
            if stem.hasPrefix("publish-"), UUID(uuidString: String(stem.dropFirst("publish-".count))) != nil {
                try? fm.removeItem(at: entry)
            }
        }
    }

    static func digest(_ strings: [String]) throws -> String {
        SHA256.hash(data: try JSONEncoder().encode(strings)).map { String(format: "%02x", $0) }.joined()
    }
}

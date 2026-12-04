import AVFAudio
import Foundation
import Observation
import UIKit

@MainActor @Observable
final class MobileStudio {
    private static let footprintLimit: UInt64 = 2_500_000_000
    var preset: MobilePreset = .short
    var profile: MobileRenderProfile = .sft { didSet { refreshModel() } }
    var compute: MobileDecoderCompute = .gpu
    var prompt = "A warm plucked bass"
    var lyrics = ""
    var seed = 44
    private(set) var installed = false
    private(set) var active: RenderMeasurement?
    private(set) var history: [RenderMeasurement] = []
    var message: String?
    private var task: Task<Void, Never>?
    private var timer: Task<Void, Never>?
    private var started = 0.0
    private var player: AVAudioPlayer?
    private var initialized = false
    private var memoryLimitReached = false

    static var supportsInference: Bool {
        #if canImport(CoreAI)
        true
        #else
        false
        #endif
    }

    func open() {
        guard !initialized else { refreshModel(); return }
        initialized = true
        refreshModel()
        let fm = FileManager.default
        let folders = (try? fm.contentsOfDirectory(at: RenderMeasurement.renders, includingPropertiesForKeys: nil)) ?? []
        history = folders.compactMap { folder in
            let url = folder.appending(path: "metrics.json")
            guard let data = try? Data(contentsOf: url),
                  var run = try? JSONDecoder().decode(RenderMeasurement.self, from: data) else { return nil }
            if run.status == .running {
                run.status = .interrupted
                // Older reports may contain measurements specific to the build that produced them.
                if var fields = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] {
                    fields["status"] = run.status.rawValue
                    try? JSONSerialization.data(withJSONObject: fields, options: [.prettyPrinted, .sortedKeys]).write(to: url, options: .atomic)
                }
            }
            return run
        }.sorted { $0.started > $1.started }
        let args = ProcessInfo.processInfo.arguments
        if let i = args.firstIndex(of: "--decoder-compute"), i+1 < args.count,
           let requested = MobileDecoderCompute(rawValue: args[i+1]) {
            compute = requested
        }
        if let i = args.firstIndex(of: "--render-profile"), i+1 < args.count,
           let requested = MobileRenderProfile(rawValue: args[i+1]), MobileRenderProfile.selectable.contains(requested) {
            profile = requested
        }
        if let i = args.firstIndex(of: "--render-preset"), i+1 < args.count,
           let seconds = Int(args[i+1]), let requested = MobilePreset(rawValue: seconds) {
            preset = requested
            start()
        }
    }

    func refreshModel() {
        let files = MobileModelFiles(profile: profile)
        installed = files.isInstalled
        if installed {
            var values = URLResourceValues()
            values.isExcludedFromBackup = true
            for var root in Set([files.shared, files.model]) { try? root.setResourceValues(values) }
        }
    }

    func start() {
        #if canImport(CoreAI)
        guard task == nil, installed, !prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return }
        guard let decoders = Bundle.main.url(forResource: "Decoders", withExtension: nil) else {
            message = "The app is missing its fixed-duration decoder graphs."; return
        }
        player?.stop()
        message = nil
        var run = RenderMeasurement(id: UUID(), started: Date(), preset: preset, prompt: prompt, lyrics: lyrics, seed: seed,
                                    profile: profile, steps: profile.steps, guidanceScale: profile.variant.defaultCfgScale,
                                    decoderCompute: compute, pairedGuidance: profile.variant.respectsCFG)
        do {
            try FileManager.default.createDirectory(at: run.folder, withIntermediateDirectories: true)
            started = ProcessInfo.processInfo.systemUptime
            run.sample(elapsed: 0, checkpoint: true)
            try run.save()
        } catch { message = error.localizedDescription; return }
        active = run
        memoryLimitReached = false
        UIApplication.shared.isIdleTimerDisabled = true
        timer = Task {
            while !Task.isCancelled {
                do { try await Task.sleep(for: .milliseconds(300)) } catch { return }
                self.active?.sample(elapsed: ProcessInfo.processInfo.systemUptime - self.started, checkpoint: false)
                if let run = self.active, run.peakBytes >= Self.footprintLimit {
                    self.memoryLimitReached = true
                    self.task?.cancel()
                    return
                }
            }
        }
        let request = run
        let renderer = MobileSFTRenderer(files: MobileModelFiles(profile: profile), profile: profile, compute: compute, decoders: decoders)
        task = Task.detached(priority: .userInitiated) {
            do {
                try await renderer.render(preset: request.preset, prompt: request.prompt, lyrics: request.lyrics, seed: request.seed,
                                          to: request.audio, onSpecialization: { sample in await self.recordSpecialization(sample) }) {
                    event in await self.record(event)
                }
                await self.finish(.complete)
            } catch is CancellationError {
                await self.finish(.cancelled)
            } catch {
                let failure = error as NSError
                let codes = ([failure] + failure.underlyingErrors.map { $0 as NSError }).map { "\($0.domain) \($0.code)" }
                await self.finish(.failed, error: error.localizedDescription, codes: codes)
            }
        }
        #endif
    }

    private func record(_ progress: GenerationProgress) {
        guard active != nil else { return }
        switch progress {
        case .preparing(let message): active?.phase = message
        case let .step(current, total): active?.phase = "Denoising \(current)/\(total)"
        case let .renderingAudio(frames, total): active?.phase = "Decoding \(frames)/\(total)"
        case .saving: active?.phase = "Writing WAV"
        case .completed: return
        }
        active?.sample(elapsed: ProcessInfo.processInfo.systemUptime - started, checkpoint: true)
        do { try active?.save() } catch { message = error.localizedDescription }
    }

    private func recordSpecialization(_ sample: DecoderSpecialization) {
        var samples = active?.specializations ?? []
        samples.append(sample)
        active?.specializations = samples
    }

    private func finish(_ status: RenderMeasurement.Status, error: String? = nil, codes: [String]? = nil) {
        timer?.cancel()
        timer = nil
        UIApplication.shared.isIdleTimerDisabled = false
        guard var run = active else { return }
        run.sample(elapsed: ProcessInfo.processInfo.systemUptime - started, checkpoint: true)
        let exceededLimit = memoryLimitReached || run.peakBytes >= Self.footprintLimit
        run.status = exceededLimit ? .failed : status
        run.error = exceededLimit ? "The render reached the 2.5 GB memory limit." : error
        run.errorCodes = codes
        do { try run.save() } catch { message = error.localizedDescription }
        history.insert(run, at: 0)
        active = nil
        task = nil
    }

    func cancel() { task?.cancel() }

    func play(_ run: RenderMeasurement) {
        do {
            player?.stop()
            let session = AVAudioSession.sharedInstance()
            try session.setCategory(.playback)
            try session.setActive(true)
            let audio = try AVAudioPlayer(contentsOf: run.audio)
            player = audio
            audio.play()
        } catch { message = error.localizedDescription }
    }
}

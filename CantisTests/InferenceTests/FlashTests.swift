import AVFoundation
import XCTest
@testable import Cantis

final class FlashTests: XCTestCase {
    private var request: GenerationParameters {
        GenerationParameters(prompt: "Warm piano", lyrics: "", tags: [], duration: 1,
                             variance: 0.5, seed: 123, variant: .flash)
    }

    func testCheckpointAndControls() throws {
        XCTAssertEqual(request.numSteps, 15)
        XCTAssertFalse(DiTVariant.flash.requiresTurboBase)
        XCTAssertFalse(DiTVariant.flash.respectsCFG)
        XCTAssertFalse(SoundAdapter.canTune(.flash))
        XCTAssertEqual(ModelDownloader.estimatedBytes(for: .flash), 7_715_665_321)
        let files = FlashCheckpoint.pack.files
        XCTAssertEqual(Set(files.map(\.path)), ["LICENSE", "dit/tokenizer/vocab.json", "dit/tokenizer/merges.txt",
            "lm-mlx-4bit/model.safetensors", "lm-mlx-4bit/loop/weights.safetensors", "dit/weights.safetensors",
            "decoder/weights.safetensors"])
        for file in files {
            XCTAssertTrue(FlashCheckpoint.url(for: file).path.hasSuffix("/resolve/" + FlashCheckpoint.pack.revision + "/" + file.path))
        }
    }

    func testPromptAndModeBoundaries() throws {
        var input = request
        let plan = try FlashPlan(input)
        XCTAssertTrue(plan.chat.contains("# Lyric\n[Instrumental]\n\n\n# Reference\nnone\nuse_abc: false"))
        let result = plan.conditions("bpm: 87\nduration: 180\nkeyscale: A minor")
        XCTAssertTrue(result.lyrics.contains("# Languages\nzxx"))
        XCTAssertTrue(result.music.hasSuffix("duration: 1\nkeyscale: A minor\n</think>\n\n"))
        input.lyrics = "[Verse]\nLa luna brilla"
        input.language = "es"
        input.tags = ["salsa"]
        let vocal = try FlashPlan(input)
        XCTAssertTrue(vocal.conditions("").lyrics.contains("# Languages\nes"))
        XCTAssertTrue(vocal.chat.contains("Warm piano, salsa"))
        input.mode = .cover
        XCTAssertThrowsError(try FlashPlan(input))
        input.mode = .text2music
        input.duration = .infinity
        XCTAssertThrowsError(try FlashPlan(input))
    }

    @MainActor
    func testSetupNeedsOnlyFlashAndCanResume() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        let suite = UUID().uuidString
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer {
            try? FileManager.default.removeItem(at: root)
            defaults.removePersistentDomain(forName: suite)
        }
        let settings = SettingsViewModel(defaults: defaults)
        XCTAssertEqual(settings.ditVariant, .flash)
        XCTAssertTrue(settings.needsFlashAgreement)
        settings.acceptFlashTerms()
        XCTAssertFalse(SettingsViewModel(defaults: defaults).needsFlashAgreement)
        defaults.set("older-checkpoint", forKey: SettingsViewModel.Keys.flashTerms)
        XCTAssertTrue(SettingsViewModel(defaults: defaults).needsFlashAgreement)
        let first = try XCTUnwrap(FlashCheckpoint.pack.files.first)
        let downloader = ModelDownloader(fetchRange: { url, _, offset, _ in
            XCTAssertEqual(url, FlashCheckpoint.url(for: first))
            XCTAssertEqual(offset, 17)
            throw URLError(.networkConnectionLost)
        })
        let engine = NativeInferenceEngine(settings: settings, modelDirectory: root, downloader: downloader)
        let request = ModelDownloadRequest(variant: .flash, customModel: nil, engine: engine)
        let destination = engine.activeModelDirectory
        XCTAssertEqual(request.packages, [.flash])
        XCTAssertEqual(engine.packOffer(for: .flash), .none)
        XCTAssertFalse(engine.needsCoreAIPack)
        XCTAssertEqual(request.remainingBytes, FlashCheckpoint.pack.bytes)
        let partials = ModelDownloader.partialsFolder(in: destination)
        try FileManager.default.createDirectory(at: partials, withIntermediateDirectories: true)
        try Data(count: 17).write(to: partials.appending(path: first.sha256))
        try Data(count: 1).write(to: destination.appending(path: first.path))
        XCTAssertEqual(request.remainingBytes, FlashCheckpoint.pack.bytes - 17)
        await engine.download(.flash)
        guard case .error = engine.modelState else { return XCTFail("An interrupted download must be recoverable") }
        XCTAssertFalse(request.installed)
        XCTAssertEqual(request.remainingBytes, FlashCheckpoint.pack.bytes - 17)
        XCTAssertFalse(FileManager.default.fileExists(atPath: engine.mlxModelDirectory(for: .turbo).path))
    }

    @MainActor
    func testResumeFromUpstream() async throws {
        guard ProcessInfo.processInfo.environment["CANTIS_FLASH_NETWORK"] == "1" else {
            throw XCTSkip("Set CANTIS_FLASH_NETWORK=1 to verify the pinned Hugging Face download.")
        }
        let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let manifest = FlashCheckpoint.pack
        let file = try XCTUnwrap(manifest.files.first { $0.path == "LICENSE" })
        let subset = CoreAIPackCatalog.Pack(repo: manifest.repo, revision: manifest.revision, files: [file])
        let partials = ModelDownloader.partialsFolder(in: root)
        try FileManager.default.createDirectory(at: partials, withIntermediateDirectories: true)
        let target = root.appending(path: file.path)
        let downloader = ModelDownloader()
        try await downloader.downloadPack(subset, variant: .flash, into: root) { _ in }
        let data = try Data(contentsOf: target)
        try data.prefix(17).write(to: target)
        try FileManager.default.createDirectory(at: partials, withIntermediateDirectories: true)
        try data.prefix(17).write(to: partials.appending(path: file.sha256))
        try await downloader.downloadPack(subset, variant: .flash, into: root) { _ in }
        XCTAssertEqual(try ModelDownloader.sha256(of: target), file.sha256)
    }

    func testCoreAIProgramResources() throws {
        let root = FlashProgram.resources
        let entries = ["lm": 8, "loop": 2, "text": 5, "flow": 7, "decoder": 1]
        for (name, count) in entries {
            let url = root.appending(path: name)
            let map = try Data(contentsOf: url.appendingPathExtension("json"))
            let functions = try JSONDecoder().decode([String: [String: String]].self, from: map)
            XCTAssertEqual(functions.count, count, name)
            XCTAssertTrue(functions.values.allSatisfy { !$0.isEmpty })
            let graph = url.appendingPathExtension("aimodel").appending(path: "main.mlirb")
            XCTAssertFalse(try Data(contentsOf: graph).isEmpty)
        }
    }

    func testIndexedNoiseAndSampling() throws {
        let full = FlashNoise.normal(1024, seed: 123)
        XCTAssertTrue(full.allSatisfy(\.isFinite))
        XCTAssertEqual(Array(full[500..<540]), FlashNoise.normal(1024, seed: 123, range: 500..<540))
        let scores: [Float] = [-5, 15, -4, 1]
        XCTAssertEqual(try FlashLanguageModel.choose(scores, k: 3, temperature: 1, cutoff: 0.95, seed: 44), 1)
        XCTAssertThrowsError(try FlashLanguageModel.choose([.nan], k: 1, temperature: 1, cutoff: 0.9, seed: 1))
    }

    func testSolver() {
        let coefficients = FlashDiffusion.coefficients(nodes: [0.6, 0.8, 1], interval: 0.2)
        for (actual, expected) in zip(coefficients, [23, -16, 5]) {
            XCTAssertEqual(actual, Float(expected) / 12, accuracy: 1e-5)
        }
    }

    private func checkpoint() throws -> URL {
        guard let path = ProcessInfo.processInfo.environment["CANTIS_FLASH_DIRECTORY"] else {
            throw XCTSkip("Set CANTIS_FLASH_DIRECTORY for real Apple silicon inference.")
        }
        let root = URL(fileURLWithPath: path)
        try FlashCheckpoint.validate(in: root)
        return root
    }

    @MainActor
    func testRealVocalTake() async throws {
        let root = try checkpoint()
        let folder = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        let renderer = try await MusicRenderer.load(from: root, variant: .flash, builtin: true, adapter: nil,
                                                    lowMemory: true, support: folder)
        var input = request
        input.prompt = "English a cappella song, female solo voice singing immediately, clear pop melody, no instruments"
        input.lyrics = "[Verse]\nCounting streetlights on the way back home\nOne by one they flicker into gold"
        input.language = "en"
        input.duration = 20
        let output = try await XCTUnwrap(renderer).render(input, folder, .uncompressed) { _ in }
        let file = try AVAudioFile(forReading: output)
        XCTAssertEqual(file.processingFormat.channelCount, 2)
        XCTAssertEqual(file.processingFormat.sampleRate, 48_000)
        XCTAssertEqual(file.length, 960_000)
        let buffer = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: 960_000))
        try file.read(into: buffer)
        let samples = try XCTUnwrap(buffer.floatChannelData)
        for channel in 0..<2 {
            let pcm = Array(UnsafeBufferPointer(start: samples[channel], count: Int(buffer.frameLength)))
            XCTAssertTrue(MusicRenderIO.hasAudibleInstrument(pcm, channels: 1, sampleRate: 48_000))
        }
        if let path = ProcessInfo.processInfo.environment["CANTIS_FLASH_SAMPLE"] {
            try FileManager.default.copyItem(at: output, to: URL(fileURLWithPath: path))
        }
    }

    // Reference vectors from ACE-Music/ACE-Music-V1-Flash f2a5da7, MLX target-only, BF16 text.
    @MainActor
    func testRealStages() async throws {
        let root = try checkpoint()
        let tokenizer = try FlashTokenizer(root: root)
        let plan = try FlashPlan(request)
        let prefix = tokenizer.encode(plan.chat)
        XCTAssertEqual(prefix, [248045, 8678, 198, 2, 28103, 198, 30097, 7455, 40355, 10885, 3018, 383, 279,
            2574, 4530, 25, 248046, 198, 248045, 846, 198, 2, 36356, 198, 91986, 25439, 271, 2, 15482, 2147,
            198, 58, 54431, 278, 60, 1358, 2, 16699, 198, 6487, 198, 784, 62, 13290, 25, 867, 248046, 198, 248045, 74455, 198])
        let lm = try await FlashLanguageModel(root: root)
        var state = FlashLanguageModel.State()
        for (ids, expected) in [(prefix, 248068), ([248068], 198), ([198], 65)] {
            let logits = try await lm.logits(ids, state: &state, music: false)
            XCTAssertEqual(logits.indices.max { logits[$0] < logits[$1] }, expected)
        }
        let fields = plan.conditions("")
        let latent = try await FlashDiffusion(root: root).generate(codes: Array(0..<8),
            prompt: tokenizer.encode(fields.prompt, conditioning: true),
            lyrics: tokenizer.encode(fields.lyrics, conditioning: true), seed: 123, steps: 2, shift: 1) { _ in }
        let expected: [Float] = [-0.27550, -0.02565, 0.29337, 0.36801, 0.14886, -0.48040, -0.03287, 0.10221]
        for (a, b) in zip(latent, expected) { XCTAssertEqual(a, b, accuracy: 0.05) }
        let noise = FlashNoise.normal(8 * 128, seed: 123)
        let pcm = try await FlashAudioDecoder(root: root).decode(noise) { _ in }
        XCTAssertEqual(pcm.count, 30_720)
        let samples: [Float] = [0.02282, 0.02056, 0.02383, 0.01165, 0.02048, 0.00386, 0.02550, 0.01686]
        for (a, b) in zip(pcm, samples) { XCTAssertEqual(a, b, accuracy: 0.003) }
    }
}

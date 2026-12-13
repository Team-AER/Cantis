import Foundation
import MLX

/// Keep MLX objects actor-local. Each stage releases its model before the
/// next one loads, including on cancellation or an invalid plan.
actor FlashRenderer {
    private let root: URL
    private let tokenizer: FlashTokenizer

    static func load(_ root: URL, lowMemory: Bool) async throws -> FlashRenderer {
        #if os(iOS)
        // Called from the mobile render task. Keep its cancellation during SHA-256 checks.
        try FlashCheckpoint.validate(in: root)
        MLX.Memory.cacheLimit = 32 * 1024 * 1024
        return try FlashRenderer(root)
        #else
        return try await Task.detached(priority: .userInitiated) {
            try FlashCheckpoint.validate(in: root)
            MLX.Memory.cacheLimit = (lowMemory ? 512 : 1024) * 1024 * 1024
            return try FlashRenderer(root)
        }.value
        #endif
    }

    private init(_ root: URL) throws {
        self.root = root
        tokenizer = try FlashTokenizer(root: root)
    }

    func render(_ request: GenerationParameters, directory: URL, format: TakeAudioFormat,
                progress: @Sendable (GenerationProgress) -> Void) throws -> URL {
        let url = directory.appendingPathComponent("generated-" + UUID().uuidString + "." + format.fileExtension)
        try render(request, to: url, format: format, progress: progress)
        return url
    }

    func render(_ request: GenerationParameters, to url: URL, format: TakeAudioFormat,
                progress: @Sendable (GenerationProgress) -> Void) throws {
        try Task.checkCancellation()
        let plan = try FlashPlan(request)
        let seed = request.seed.map { UInt64(bitPattern: Int64($0)) } ?? UInt64.random(in: .min ... .max)
        let frames = Int(request.duration * 25)
        let steps = min(DiTVariant.flash.maxNumSteps, max(1, request.numSteps))
        let total = steps + frames
        let codes: [Int], caption: [Int], lyrics: [Int]
        defer { MLX.Memory.clearCache() }
        do {
            progress(.preparing(message: "Planning the music…"))
            let model = try FlashLanguageModel(root: root)
            let ids = try model.sample(prefix: tokenizer.encode(plan.chat), count: 1024, music: false,
                                       seed: seed, temperature: 1) { _ in }
            let fields = plan.conditions(tokenizer.decode(ids).trimmingCharacters(in: .whitespacesAndNewlines))
            caption = tokenizer.encode(fields.prompt, conditioning: true)
            lyrics = tokenizer.encode(fields.lyrics, conditioning: true)
            let temperature = Float(0.7 + 0.6 * min(1, max(0, request.variance)))
            codes = try model.sample(prefix: tokenizer.encode(fields.music), count: frames, music: true,
                                     seed: seed, temperature: temperature) { i in
                if i % 5 == 0 || i == frames { progress(.step(current: i, total: total)) }
            }
        }
        try Task.checkCancellation()
        #if os(iOS)
        MLX.Memory.clearCache()
        #endif
        let latent = try FlashDiffusion(root: root).generate(
            codes: codes, prompt: caption, lyrics: lyrics, seed: seed, steps: steps,
            shift: Float(min(3, max(1, request.scheduleShift)))
        ) { progress(.step(current: frames + $0, total: total)) }
        try Task.checkCancellation()
        #if os(iOS)
        MLX.Memory.clearCache()
        #endif
        let pcm = try FlashAudioDecoder(root: root).decode(latent) {
            progress(.renderingAudio(frames: $0, totalFrames: frames))
        }
        try Task.checkCancellation()
        progress(.saving)
        try MusicRenderIO.writeTake(pcm: pcm, channels: 2, to: url, sampleRate: 48_000, format: format)
    }
}

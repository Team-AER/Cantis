import Foundation

enum GenerationProgress: Sendable {
    case preparing(message: String)
    case step(current: Int, total: Int)
    case renderingAudio(frames: Int, totalFrames: Int)
    #if os(macOS)
    case restoringTreble
    #endif
    case saving
    case completed(audioURL: URL)
}

enum NativeEngineError: Error, LocalizedError {
    case modelsNotLoaded
    case customModelUnavailable
    case weightsNotFound(URL)
    case generationFailed(String)
    case missingPack(String)

    var errorDescription: String? {
        switch self {
        case .customModelUnavailable:
            return "Choose another model or add the missing custom model again in Settings."
        case .modelsNotLoaded:
            return "Download the music model and its Core AI pack before generating."
        case .weightsNotFound(let url):
            return "Model weights not found at \(url.path). Run tools/convert_weights.py first."
        case .generationFailed(let message):
            return "Generation failed: \(message)"
        case .missingPack(let message):
            return message
        }
    }
}

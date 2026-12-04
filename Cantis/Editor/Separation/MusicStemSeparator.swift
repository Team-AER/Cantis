import AVFAudio
import Foundation

enum StemSeparationMethod: Equatable, Sendable {
    case harmonicPercussive
    case instruments
}

enum StemSeparationError: LocalizedError {
    case unreadableClip, processing, unexpectedEnd, invalidModel, downloadFailed, unsupportedSystem

    var errorDescription: String? {
        switch self {
        case .unreadableClip: "Choose a mono or stereo track containing audio."
        case .processing: "Cantis couldn’t prepare the audio for separation."
        case .unexpectedEnd: "The audio ended before the selected range could be read."
        case .invalidModel: "The instrument separation model could not be verified."
        case .downloadFailed: "The separation model could not be downloaded. Check your connection and try again."
        case .unsupportedSystem: "Instrument separation requires Apple silicon and macOS 27 or later."
        }
    }
}

enum MusicStemSeparator {
    static var supportsInstruments: Bool {
        #if os(macOS) && canImport(CoreAI) && arch(arm64)
        if #available(macOS 27.0, *) { return true }
        #endif
        return false
    }
    static var canExtractInstruments: Bool {
        #if os(macOS)
        supportsInstruments && StemModelStore.installed != nil
        #else
        false
        #endif
    }

    /// Results live in a new subdirectory owned by the caller. An optional
    /// model URL lets integration tests exercise exactly the shipped asset.
    @concurrent static func separate(_ source: URL, method: StemSeparationMethod, into directory: URL, model: URL? = nil,
                                    progress: @escaping @Sendable (Double) -> Void = { _ in }) async throws -> [URL] {
        try Task.checkCancellation()
        let file = try AVAudioFile(forReading: source, commonFormat: .pcmFormatFloat32, interleaved: false)
        let format = file.processingFormat
        guard (1...2).contains(format.channelCount), file.length > 0, format.sampleRate > 0 else {
            throw StemSeparationError.unreadableClip
        }
        let scratch = directory.appending(path: UUID().uuidString, directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)
        do {
            let urls: [URL]
            switch method {
            case .harmonicPercussive:
                urls = ["Tonal", "Transients"].map { scratch.appending(path: $0 + ".caf") }
                let first = try StemPCM.writer(urls[0], format: format)
                let second = try StemPCM.writer(urls[1], format: format)
                try SpectralStemFilter.separate(source: file, first: first, remainder: second, progress: progress)
            case .instruments:
                #if os(macOS) && canImport(CoreAI) && arch(arm64)
                guard #available(macOS 27.0, *) else { throw StemSeparationError.unsupportedSystem }
                let asset: URL
                let installationShare: Double
                if let model {
                    try StemModelStore.validate(model)
                    asset = model
                    installationShare = 0
                } else {
                    installationShare = StemModelStore.installed == nil ? 0.25 : 0
                    asset = try await StemModelStore.prepare { progress($0 * installationShare) }
                }
                try Task.checkCancellation()
                urls = try await DemucsFileSeparator.run(file, model: asset, in: scratch) {
                    progress(installationShare + (1 - installationShare) * $0)
                }
                #else
                throw StemSeparationError.unsupportedSystem
                #endif
            }
            try Task.checkCancellation()
            return urls
        } catch {
            try? FileManager.default.removeItem(at: scratch)
            throw error
        }
    }
}

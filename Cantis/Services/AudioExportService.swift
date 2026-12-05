@preconcurrency import AVFoundation
import Foundation

enum AudioExportFormat: String, CaseIterable, Identifiable, Codable {
    /// The file exactly as Cantis keeps it (AAC, Apple Lossless or WAV), copied without re-encoding. An M4A gets
    /// the take's name and cover as metadata on the way out.
    case stored
    case wav
    case flac
    case mp3
    case aac
    case alac

    var id: String { rawValue }

    /// Whether the system can encode this format via AVAssetWriter.
    /// MP3 and FLAC are unsupported — they crash if passed to AVAssetWriter.
    var isAvailable: Bool {
        switch self {
        case .mp3, .flac: return false
        default: return true
        }
    }

    /// What Settings and export menus call it.
    var title: String {
        switch self {
        case .stored: "As stored"
        case .wav: "WAV"
        case .flac: "FLAC"
        case .mp3: "MP3"
        case .aac: "AAC"
        case .alac: "Apple Lossless"
        }
    }

    /// The extension of a file exported in this format. `stored` keeps the source's; use `fileExtension(for:)`.
    var fileExtension: String {
        switch self {
        case .aac, .alac: return "m4a"
        case .stored: return ""
        default: return rawValue
        }
    }

    /// The extension the exported copy of `source` takes.
    func fileExtension(for source: URL) -> String {
        self == .stored ? source.pathExtension.lowercased() : fileExtension
    }

    var audioFormatID: AudioFormatID {
        switch self {
        case .wav, .stored: return kAudioFormatLinearPCM
        case .flac: return kAudioFormatFLAC
        case .mp3: return kAudioFormatMPEGLayer3
        case .aac: return kAudioFormatMPEG4AAC
        case .alac: return kAudioFormatAppleLossless
        }
    }

    var fileType: AudioFileTypeID {
        switch self {
        case .wav, .stored: return kAudioFileWAVEType
        case .flac: return kAudioFileFLACType
        case .mp3: return kAudioFileMP3Type
        case .aac: return kAudioFileM4AType
        case .alac: return kAudioFileM4AType
        }
    }
}

enum AudioExportError: Error, LocalizedError {
    case invalidSource
    case wouldReplaceSource
    case unsupported
    case transcodingFailed(String)

    var errorDescription: String? {
        switch self {
        case .invalidSource: return "Source audio file not found."
        case .wouldReplaceSource: return "Choose a destination different from the source recording."
        case .unsupported: return "Export format is not supported on this system."
        case .transcodingFailed(let reason): return "Transcoding failed: \(reason)"
        }
    }
}

struct AudioExportConfiguration: Codable, Sendable {
    var format: AudioExportFormat
    var sampleRate: Double
    var title: String
    var tags: [String]
}

final class AudioExportService: Sendable {
    /// Exports into a directory, synthesising a filename from the configuration.
    func export(sourceURL: URL, destinationDirectory: URL, configuration: AudioExportConfiguration) async throws -> URL {
        let name = "\(sanitizedFilename(configuration.title))_\(UUID().uuidString.prefix(8)).\(configuration.format.fileExtension(for: sourceURL))"
        let destination = destinationDirectory.appendingPathComponent(name)
        return try await export(
            sourceURL: sourceURL,
            destinationURL: destination,
            format: configuration.format,
            sampleRate: configuration.sampleRate,
            title: configuration.title
        )
    }

    /// Exports to a caller-chosen URL. Pass `sampleRate <= 0` to keep the source rate.
    ///
    /// AAC and Apple Lossless files carry `title` and the `artwork` image (a take's cover) as their metadata, so Music
    /// and Finder show the cover. A WAV source exported as WAV is copied as it is; any other source is decoded to
    /// 16-bit PCM. `stored` copies the file without re-encoding.
    @concurrent func export(sourceURL: URL, destinationURL: URL, format: AudioExportFormat, sampleRate: Double = 0,
                            title: String? = nil, artwork: URL? = nil,
                            progress: (@Sendable (Double) -> Void)? = nil) async throws -> URL {
        let manager = FileManager.default
        guard manager.fileExists(atPath: sourceURL.path) else { throw AudioExportError.invalidSource }
        guard format.isAvailable else { throw AudioExportError.unsupported }
        let scoped = destinationURL.startAccessingSecurityScopedResource()
        defer { if scoped { destinationURL.stopAccessingSecurityScopedResource() } }
        guard sourceURL.resolvingSymlinksInPath().standardizedFileURL != destinationURL.resolvingSymlinksInPath().standardizedFileURL else {
            if format == .stored || (format == .wav && Self.isWAVE(sourceURL)) { return sourceURL }
            throw AudioExportError.wouldReplaceSource
        }

        let staging = try manager.url(for: .itemReplacementDirectory, in: .userDomainMask,
                                      appropriateFor: destinationURL, create: true)
        defer { try? manager.removeItem(at: staging) }
        let output = staging.appending(path: "Export." + format.fileExtension(for: sourceURL))
        let metadata = Self.metadata(title: title, artwork: artwork)
        if format == .stored {
            if output.pathExtension == "m4a", !metadata.isEmpty {
                try await Self.passthrough(source: sourceURL, destination: output, metadata: metadata)
            } else {
                try manager.copyItem(at: sourceURL, to: output)
            }
        } else if format == .wav, Self.isWAVE(sourceURL), sampleRate <= 0 {
            try manager.copyItem(at: sourceURL, to: output)
        } else {
            try await transcode(source: sourceURL, destination: output, format: format, sampleRate: sampleRate,
                                metadata: format == .wav ? [] : metadata, progress: progress)
        }
        if manager.fileExists(atPath: destinationURL.path) {
            _ = try manager.replaceItemAt(destinationURL, withItemAt: output)
        } else {
            try manager.moveItem(at: output, to: destinationURL)
        }
        return destinationURL
    }

    private func transcode(
        source: URL,
        destination: URL,
        format: AudioExportFormat,
        sampleRate: Double,
        metadata: [AVMetadataItem] = [],
        progress: (@Sendable (Double) -> Void)?
    ) async throws {
        let sourceFile = try AVAudioFile(forReading: source)
        let sourceFormat = sourceFile.processingFormat

        let duration = Double(sourceFile.length) / sourceFormat.sampleRate
        let channelCount = sourceFormat.channelCount
        let outputSampleRate = sampleRate > 0 ? sampleRate : sourceFormat.sampleRate

        var outputSettings: [String: Any] = [
            AVFormatIDKey: format.audioFormatID,
            AVSampleRateKey: outputSampleRate,
            AVNumberOfChannelsKey: channelCount,
        ]

        switch format {
        case .wav:
            outputSettings[AVLinearPCMBitDepthKey] = 16
            outputSettings[AVLinearPCMIsFloatKey] = false
            outputSettings[AVLinearPCMIsBigEndianKey] = false
            outputSettings[AVLinearPCMIsNonInterleaved] = false
        case .alac:
            outputSettings[AVEncoderBitDepthHintKey] = 16
        case .aac:
            outputSettings[AVEncoderBitRateKey] = 256_000
            outputSettings[AVEncoderAudioQualityKey] = AVAudioQuality.max.rawValue
        default:
            throw AudioExportError.unsupported
        }

        let asset = AVURLAsset(url: source)
        guard let assetReader = try? AVAssetReader(asset: asset) else {
            throw AudioExportError.transcodingFailed("Cannot create asset reader")
        }

        let audioTracks = try await asset.loadTracks(withMediaType: .audio)
        guard let audioTrack = audioTracks.first else {
            throw AudioExportError.transcodingFailed("No audio track in source file")
        }

        let readerOutputSettings: [String: Any] = [
            AVFormatIDKey: kAudioFormatLinearPCM,
            AVSampleRateKey: outputSampleRate,
            AVNumberOfChannelsKey: channelCount,
            AVLinearPCMBitDepthKey: 32,
            AVLinearPCMIsFloatKey: true,
            AVLinearPCMIsNonInterleaved: false,
        ]

        let readerOutput = AVAssetReaderTrackOutput(track: audioTrack, outputSettings: readerOutputSettings)
        assetReader.add(readerOutput)

        let fileType = try avFileType(for: format)
        guard let assetWriter = try? AVAssetWriter(outputURL: destination, fileType: fileType) else {
            throw AudioExportError.transcodingFailed("Cannot create asset writer")
        }

        // sourceFormatHint describes the PCM samples we feed in, not the output codec.
        // Passing the output (compressed) format here was causing AVAssetWriter to fail.
        let writerInput = AVAssetWriterInput(mediaType: .audio, outputSettings: outputSettings)
        assetWriter.add(writerInput)
        assetWriter.metadata = metadata

        guard assetReader.startReading() else {
            throw AudioExportError.transcodingFailed(assetReader.error?.localizedDescription ?? "Cannot read the source")
        }
        guard assetWriter.startWriting() else {
            throw AudioExportError.transcodingFailed(
                assetWriter.error?.localizedDescription ?? "Cannot start writing")
        }
        assetWriter.startSession(atSourceTime: .zero)

        // AVFoundation pipeline objects are locally owned and don't escape beyond this
        // continuation. nonisolated(unsafe) asserts single-owner safety to Swift 6.
        nonisolated(unsafe) let wi = writerInput
        nonisolated(unsafe) let ro = readerOutput
        nonisolated(unsafe) let aw = assetWriter

        nonisolated(unsafe) let ar = assetReader
        nonisolated(unsafe) var lastPercent = -1
        nonisolated(unsafe) var finishedFeeding = false
        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
            wi.requestMediaDataWhenReady(on: DispatchQueue(label: "app.aer.cantis.export")) {
                guard !finishedFeeding else { return }
                while wi.isReadyForMoreMediaData {
                    if let sampleBuffer = ro.copyNextSampleBuffer() {
                        guard wi.append(sampleBuffer) else {
                            finishedFeeding = true
                            ar.cancelReading()
                            aw.cancelWriting()
                            continuation.resume(throwing: AudioExportError.transcodingFailed(
                                aw.error?.localizedDescription ?? "Could not encode audio"))
                            return
                        }
                        if let progress, duration > 0 {
                            let fraction = CMSampleBufferGetPresentationTimeStamp(sampleBuffer).seconds / duration
                            if fraction.isFinite {
                                let percent = Int(min(0.99, max(0, fraction)) * 100)
                                if percent > lastPercent {
                                    lastPercent = percent
                                    progress(Double(percent) / 100)
                                }
                            }
                        }
                    } else {
                        finishedFeeding = true
                        guard ar.status == .completed else {
                            aw.cancelWriting()
                            continuation.resume(throwing: AudioExportError.transcodingFailed(
                                ar.error?.localizedDescription ?? "Could not finish reading audio"))
                            return
                        }
                        wi.markAsFinished()
                        aw.finishWriting {
                            if aw.status == .completed {
                                continuation.resume()
                            } else {
                                continuation.resume(throwing: AudioExportError.transcodingFailed(
                                    aw.error?.localizedDescription ?? "Could not finish writing audio"))
                            }
                        }
                        return
                    }
                }
            }
        }
    }

    /// AVFoundation's common metadata for an M4A, which the writer stores as the file's song name and cover art. A
    /// missing or unreadable image is skipped.
    static func metadata(title: String?, artwork: URL?) -> [AVMetadataItem] {
        var items: [AVMetadataItem] = []
        if let title = title?.trimmingCharacters(in: .whitespacesAndNewlines), !title.isEmpty {
            let item = AVMutableMetadataItem()
            item.identifier = .commonIdentifierTitle
            item.value = title as NSString
            item.extendedLanguageTag = "und"
            items.append(item)
        }
        // M4A artwork is JPEG or PNG; a HEIC cover is re-encoded as JPEG for it.
        if let artwork, let data = (TakeCoverFile.isCover(named: artwork.lastPathComponent)
                                        ? TakeCoverFile.jpegData(of: artwork) : try? Data(contentsOf: artwork)),
           let dataType = artworkDataType(data) {
            let item = AVMutableMetadataItem()
            item.identifier = .commonIdentifierArtwork
            item.dataType = dataType
            item.value = data as NSData
            items.append(item)
        }
        return items
    }

    /// Whether `url` is a WAVE file, by its contents rather than its name.
    static func isWAVE(_ url: URL) -> Bool {
        guard let handle = try? FileHandle(forReadingFrom: url) else { return false }
        defer { try? handle.close() }
        guard let header = try? handle.read(upToCount: 12), header.count == 12 else { return false }
        return header.starts(with: Array("RIFF".utf8)) && header.dropFirst(8).starts(with: Array("WAVE".utf8))
    }

    /// Copies an M4A's audio without re-encoding it and sets its metadata, with AVFoundation's passthrough export.
    private static func passthrough(source: URL, destination: URL, metadata: [AVMetadataItem]) async throws {
        let asset = AVURLAsset(url: source)
        guard let session = AVAssetExportSession(asset: asset, presetName: AVAssetExportPresetPassthrough) else {
            throw AudioExportError.transcodingFailed("Cannot copy the audio")
        }
        session.metadata = metadata
        try await session.export(to: destination, as: .m4a)
    }

    /// The metadata data type for JPEG or PNG image data, read from its signature.
    private static func artworkDataType(_ data: Data) -> String? {
        if data.starts(with: [0xFF, 0xD8, 0xFF]) { return kCMMetadataBaseDataType_JPEG as String }
        if data.starts(with: [0x89, 0x50, 0x4E, 0x47]) { return kCMMetadataBaseDataType_PNG as String }
        return nil
    }

    private func avFileType(for format: AudioExportFormat) throws -> AVFileType {
        switch format {
        case .wav, .stored: return .wav
        case .flac:
            // AVAssetWriter does not support FLAC output — public.flac is absent from
            // its supported-UTI list and attempting to use it crashes with NSInvalidArgumentException.
            throw AudioExportError.unsupported
        case .mp3:
            // AVAssetWriter does not support MP3 encoding (licensed codec, not
            // shipped by Apple). public.mp3 is absent from its supported-UTI list.
            throw AudioExportError.unsupported
        case .aac: return .m4a
        case .alac: return .m4a
        }
    }

    private func sanitizedFilename(_ title: String) -> String {
        let illegal = CharacterSet(charactersIn: "/\\:*?\"<>|")
        let sanitized = title
            .components(separatedBy: illegal)
            .joined(separator: "_")
            .replacingOccurrences(of: " ", with: "_")
            .trimmingCharacters(in: CharacterSet(charactersIn: "_"))
        let limited = String(sanitized.prefix(80))
        return limited.isEmpty ? "track" : limited
    }
}

@preconcurrency import AVFoundation
import Foundation

enum AudioExportFormat: String, CaseIterable, Identifiable, Codable {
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

    var fileExtension: String {
        switch self {
        case .aac, .alac: return "m4a"
        default: return rawValue
        }
    }

    var audioFormatID: AudioFormatID {
        switch self {
        case .wav: return kAudioFormatLinearPCM
        case .flac: return kAudioFormatFLAC
        case .mp3: return kAudioFormatMPEGLayer3
        case .aac: return kAudioFormatMPEG4AAC
        case .alac: return kAudioFormatAppleLossless
        }
    }

    var fileType: AudioFileTypeID {
        switch self {
        case .wav: return kAudioFileWAVEType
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
        let name = "\(sanitizedFilename(configuration.title))_\(UUID().uuidString.prefix(8)).\(configuration.format.fileExtension)"
        let destination = destinationDirectory.appendingPathComponent(name)
        return try await export(
            sourceURL: sourceURL,
            destinationURL: destination,
            format: configuration.format,
            sampleRate: configuration.sampleRate
        )
    }

    /// Exports to a caller-chosen URL. Pass `sampleRate <= 0` to keep the source rate.
    @concurrent func export(sourceURL: URL, destinationURL: URL, format: AudioExportFormat, sampleRate: Double = 0,
                            progress: (@Sendable (Double) -> Void)? = nil) async throws -> URL {
        let manager = FileManager.default
        guard manager.fileExists(atPath: sourceURL.path) else { throw AudioExportError.invalidSource }
        guard format.isAvailable else { throw AudioExportError.unsupported }
        let scoped = destinationURL.startAccessingSecurityScopedResource()
        defer { if scoped { destinationURL.stopAccessingSecurityScopedResource() } }
        guard sourceURL.resolvingSymlinksInPath().standardizedFileURL != destinationURL.resolvingSymlinksInPath().standardizedFileURL else {
            if format == .wav { return sourceURL }
            throw AudioExportError.wouldReplaceSource
        }

        let staging = try manager.url(for: .itemReplacementDirectory, in: .userDomainMask,
                                      appropriateFor: destinationURL, create: true)
        defer { try? manager.removeItem(at: staging) }
        let output = staging.appending(path: "Export." + format.fileExtension)
        if format == .wav {
            try manager.copyItem(at: sourceURL, to: output)
        } else {
            try await transcode(source: sourceURL, destination: output, format: format,
                                sampleRate: sampleRate, progress: progress)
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

    private func avFileType(for format: AudioExportFormat) throws -> AVFileType {
        switch format {
        case .wav: return .wav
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

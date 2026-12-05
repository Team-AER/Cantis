import AVFoundation
import ImageIO
import UniformTypeIdentifiers
import XCTest
@testable import Cantis

final class AudioExportServiceTests: XCTestCase {

    private var service: AudioExportService!
    private var sourceURL: URL!
    private var outputDir: URL!

    override func setUp() async throws {
        try await super.setUp()
        service = AudioExportService()
        sourceURL = try AudioFixtures.sineWave(duration: 0.5)
        outputDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("CantisExportTests-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: outputDir, withIntermediateDirectories: true)
    }

    override func tearDown() async throws {
        try? FileManager.default.removeItem(at: sourceURL)
        try? FileManager.default.removeItem(at: outputDir)
        service = nil
        sourceURL = nil
        outputDir = nil
        try await super.tearDown()
    }

    // MARK: - Helpers

    private func config(_ format: AudioExportFormat) -> AudioExportConfiguration {
        AudioExportConfiguration(format: format, sampleRate: 44100, title: "Test Track", tags: [])
    }

    private func assertExportedFile(_ url: URL, format: AudioExportFormat) throws {
        XCTAssertTrue(FileManager.default.fileExists(atPath: url.path), "\(format.rawValue) file not found")
        XCTAssertEqual(url.pathExtension, format.fileExtension,
                       "\(format.rawValue) should have extension .\(format.fileExtension)")
        let attrs = try FileManager.default.attributesOfItem(atPath: url.path)
        let size = attrs[.size] as? Int ?? 0
        XCTAssertGreaterThan(size, 0, "\(format.rawValue) file should not be empty")
        // Verify the file is readable by AVAudioFile.
        XCTAssertNoThrow(try AVAudioFile(forReading: url),
                         "\(format.rawValue) file should be readable by AVAudioFile")
    }

    // MARK: - Per-format export

    func testExportWAV() async throws {
        let url = try await service.export(
            sourceURL: sourceURL, destinationDirectory: outputDir, configuration: config(.wav))
        try assertExportedFile(url, format: .wav)
    }

    func testExportFLACIsUnsupported() async {
        do {
            _ = try await service.export(
                sourceURL: sourceURL, destinationDirectory: outputDir, configuration: config(.flac))
            XCTFail("Expected AudioExportError.unsupported for FLAC")
        } catch AudioExportError.unsupported {
            // expected — AVAssetWriter does not support public.flac
        } catch {
            XCTFail("Expected .unsupported, got \(error)")
        }
    }

    func testExportAAC() async throws {
        let url = try await service.export(
            sourceURL: sourceURL, destinationDirectory: outputDir, configuration: config(.aac))
        try assertExportedFile(url, format: .aac)
        // AAC uses the MP4 container — verify the extension is .m4a not .aac
        XCTAssertEqual(url.pathExtension, "m4a")
    }

    func testExportALAC() async throws {
        let url = try await service.export(
            sourceURL: sourceURL, destinationDirectory: outputDir, configuration: config(.alac))
        try assertExportedFile(url, format: .alac)
        XCTAssertEqual(url.pathExtension, "m4a")
    }

    func testAACAndALACCarryTheTakesNameAndCover() async throws {
        let cover = outputDir.appending(path: "cover.jpg")
        let pixel = try XCTUnwrap(CGContext(data: nil, width: 64, height: 64, bitsPerComponent: 8, bytesPerRow: 0,
                                            space: CGColorSpace(name: CGColorSpace.sRGB)!,
                                            bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue))
        pixel.setFillColor(CGColor(srgbRed: 0.12, green: 0.36, blue: 1, alpha: 1))
        pixel.fill(CGRect(x: 0, y: 0, width: 64, height: 64))
        // A JPEG cover's bytes go into the file unchanged.
        let encoded = NSMutableData()
        let destination = try XCTUnwrap(CGImageDestinationCreateWithData(encoded, UTType.jpeg.identifier as CFString, 1, nil))
        CGImageDestinationAddImage(destination, try XCTUnwrap(pixel.makeImage()), nil)
        XCTAssertTrue(CGImageDestinationFinalize(destination))
        try (encoded as Data).write(to: cover)
        let jpeg = try Data(contentsOf: cover)

        for format in [AudioExportFormat.aac, .alac] {
            let destination = outputDir.appending(path: "take-\(format.rawValue).m4a")
            _ = try await service.export(sourceURL: sourceURL, destinationURL: destination, format: format,
                                         title: "Neon on wet streets", artwork: cover)
            let metadata = try await AVURLAsset(url: destination).load(.metadata)
            let artwork = AVMetadataItem.metadataItems(from: metadata, filteredByIdentifier: .commonIdentifierArtwork).first
                ?? AVMetadataItem.metadataItems(from: metadata, filteredByIdentifier: .iTunesMetadataCoverArt).first
            let artworkData = try await artwork?.load(.dataValue)
            XCTAssertEqual(artworkData, jpeg, "\(format.rawValue) carries the cover as its artwork")
            let title = AVMetadataItem.metadataItems(from: metadata, filteredByIdentifier: .commonIdentifierTitle).first
                ?? AVMetadataItem.metadataItems(from: metadata, filteredByIdentifier: .iTunesMetadataSongName).first
            let titleValue = try await title?.load(.stringValue)
            XCTAssertEqual(titleValue, "Neon on wet streets")
        }
        // No cover, no artwork.
        let plain = outputDir.appending(path: "plain.m4a")
        _ = try await service.export(sourceURL: sourceURL, destinationURL: plain, format: .aac)
        let metadata = try await AVURLAsset(url: plain).load(.metadata)
        XCTAssertTrue(AVMetadataItem.metadataItems(from: metadata, filteredByIdentifier: .iTunesMetadataCoverArt).isEmpty)
        XCTAssertTrue(AudioExportService.metadata(title: nil, artwork: outputDir.appending(path: "missing.jpg")).isEmpty)
    }

    func testAPNGCoverIsEmbeddedAsIs() async throws {
        let pixel = try XCTUnwrap(CGContext(data: nil, width: 48, height: 48, bitsPerComponent: 8, bytesPerRow: 0,
                                            space: CGColorSpace(name: CGColorSpace.sRGB)!,
                                            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue))
        pixel.setFillColor(CGColor(srgbRed: 1, green: 0.36, blue: 0.61, alpha: 1))
        pixel.fill(CGRect(x: 0, y: 0, width: 48, height: 48))
        let png = NSMutableData()
        let destination = try XCTUnwrap(CGImageDestinationCreateWithData(png, UTType.png.identifier as CFString, 1, nil))
        CGImageDestinationAddImage(destination, try XCTUnwrap(pixel.makeImage()), nil)
        XCTAssertTrue(CGImageDestinationFinalize(destination))
        let cover = outputDir.appending(path: "cover.png")
        try (png as Data).write(to: cover)

        let output = outputDir.appending(path: "take-png.m4a")
        _ = try await service.export(sourceURL: sourceURL, destinationURL: output, format: .aac, title: "Pink", artwork: cover)
        let metadata = try await AVURLAsset(url: output).load(.metadata)
        let artwork = AVMetadataItem.metadataItems(from: metadata, filteredByIdentifier: .commonIdentifierArtwork).first
            ?? AVMetadataItem.metadataItems(from: metadata, filteredByIdentifier: .iTunesMetadataCoverArt).first
        let artworkData = try await artwork?.load(.dataValue)
        XCTAssertEqual(artworkData, png as Data, "The PNG goes in byte for byte")
    }

    func testExportMP3IsUnsupported() async {
        do {
            _ = try await service.export(
                sourceURL: sourceURL, destinationDirectory: outputDir, configuration: config(.mp3))
            XCTFail("Expected AudioExportError.unsupported for MP3")
        } catch AudioExportError.unsupported {
            // expected — AVAssetWriter does not ship an MP3 encoder (licensed codec)
        } catch {
            XCTFail("Expected .unsupported, got \(error)")
        }
    }

    // MARK: - Error cases

    func testExportMissingSourceThrows() async {
        let missing = outputDir.appendingPathComponent("nonexistent.wav")
        await XCTAssertThrowsErrorAsync(
            try await service.export(
                sourceURL: missing, destinationDirectory: outputDir, configuration: config(.wav))
        )
    }

    // MARK: - Filename sanitization

    func testExportSanitizesTitle() async throws {
        let dirty = AudioExportConfiguration(
            format: .wav, sampleRate: 44100,
            title: "My/Track: \"Best?\"",
            tags: []
        )
        let url = try await service.export(
            sourceURL: sourceURL, destinationDirectory: outputDir, configuration: dirty)
        XCTAssertFalse(url.lastPathComponent.contains("/"), "Slash must be stripped from filename")
        XCTAssertFalse(url.lastPathComponent.contains(":"), "Colon must be stripped from filename")
        XCTAssertFalse(url.lastPathComponent.contains("\""), "Quote must be stripped from filename")
    }
}

// MARK: - XCTest async throw helper

private func XCTAssertThrowsErrorAsync<T>(
    _ expression: @autoclosure () async throws -> T,
    _ message: @autoclosure () -> String = "",
    file: StaticString = #filePath,
    line: UInt = #line
) async {
    do {
        _ = try await expression()
        XCTFail("Expected error but none was thrown. \(message())", file: file, line: line)
    } catch {
        // expected
    }
}

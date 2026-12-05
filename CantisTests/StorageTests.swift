import AVFoundation
import CoreGraphics
import Darwin
import ImageIO
import SwiftData
import UniformTypeIdentifiers
import XCTest
@testable import Cantis

/// Storage formats, encoders, housekeeping and the Storage settings' mapping. Every test works in its own temporary
/// folder and defaults suite; none reads or writes the musician's Application Support or preferences.
final class StorageTests: XCTestCase {
    private var folder: URL!
    private var suiteName: String!
    private var defaults: UserDefaults!

    override func setUpWithError() throws {
        folder = FileManager.default.temporaryDirectory.appending(path: "StorageTests-\(UUID())", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        suiteName = "StorageTests-\(UUID())"
        defaults = try XCTUnwrap(UserDefaults(suiteName: suiteName))
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: folder)
        defaults.removePersistentDomain(forName: suiteName)
    }

    // MARK: Fixtures

    /// Two seconds of a stereo chord with some noise, interleaved, on the 16-bit grid unless `loud`.
    private func music(seconds: Double = 2, rate: Int = 48_000, peak: Float = 0.7) -> [Float] {
        var seed: UInt64 = 7
        let frames = Int(seconds * Double(rate))
        var pcm = [Float](repeating: 0, count: frames * 2)
        for frame in 0..<frames {
            seed = seed &* 6364136223846793005 &+ 1442695040888963407
            let noise = Float(Int64(bitPattern: seed) >> 40) / Float(1 << 23) * 0.02
            let time = Double(frame) / Double(rate)
            let chord = [220.0, 277.18, 329.63].map { sin(2 * .pi * $0 * time) }.reduce(0, +) / 3
            let left = Float(chord) * peak + noise
            let right = Float(chord) * peak * 0.8 - noise
            pcm[frame * 2] = (left * 32767).rounded() / 32767
            pcm[frame * 2 + 1] = (right * 32767).rounded() / 32767
        }
        return pcm
    }

    private func read(_ url: URL) throws -> (frames: Int64, left: [Float], format: AudioFormatID) {
        let file = try AVAudioFile(forReading: url, commonFormat: .pcmFormatFloat32, interleaved: false)
        let buffer = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: AVAudioFrameCount(file.length)))
        try file.read(into: buffer)
        let left = Array(UnsafeBufferPointer(start: buffer.floatChannelData![0], count: Int(buffer.frameLength)))
        return (file.length, left, file.fileFormat.streamDescription.pointee.mFormatID)
    }

    private func size(_ url: URL) throws -> Int {
        try XCTUnwrap(url.resourceValues(forKeys: [.fileSizeKey]).fileSize)
    }

    private func image(side: Int = 1024) -> CGImage {
        let context = CGContext(data: nil, width: side, height: side, bitsPerComponent: 8, bytesPerRow: 0,
                                space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
        for band in 0..<16 {
            context.setFillColor(CGColor(srgbRed: Double(band) / 16, green: 0.36, blue: 1 - Double(band) / 16, alpha: 1))
            context.fill(CGRect(x: band * side / 16, y: 0, width: side / 16, height: side))
        }
        return context.makeImage()!
    }

    // MARK: Settings mapping

    func testPreferencesDefaultToCompressedFormats() {
        let preferences = StoragePreferences(defaults: defaults)
        XCTAssertEqual(preferences.takes, .balanced)
        XCTAssertEqual(preferences.working, .lossless)
        XCTAssertEqual(preferences.covers, .efficient)
        XCTAssertEqual(preferences.recordings, .storeLossless)
        XCTAssertEqual(preferences.cacheLimit, 1_000_000_000)
    }

    func testPreferencesRoundTripAndIgnoreUnknownValues() {
        var chosen = StoragePreferences()
        chosen.takes = .lossless
        chosen.working = .uncompressed
        chosen.covers = .high
        chosen.recordings = .keepOriginal
        chosen.cacheLimit = 5_000_000_000
        chosen.save(to: defaults)
        XCTAssertEqual(StoragePreferences(defaults: defaults), chosen)

        defaults.set("flac", forKey: StoragePreferences.Keys.takes)
        defaults.set(Int64(123), forKey: StoragePreferences.Keys.cacheLimit)
        let fallback = StoragePreferences(defaults: defaults)
        XCTAssertEqual(fallback.takes, .balanced, "An unknown format falls back to the default")
        XCTAssertEqual(fallback.cacheLimit, 1_000_000_000, "Only the offered limits are accepted")
        XCTAssertEqual(fallback.covers, .high)
    }

    func testCurrentFollowsTheDefaultsTheAppChose() {
        let previous = StoragePreferences.defaults
        defer { StoragePreferences.use(previous) }
        StoragePreferences.use(defaults)
        defaults.set(TakeAudioFormat.smallest.rawValue, forKey: StoragePreferences.Keys.takes)
        XCTAssertEqual(StoragePreferences.current.takes, .smallest)
    }

    func testFormatsMapToTheRightCodecsAndExtensions() {
        XCTAssertEqual(TakeAudioFormat.allCases.map(\.fileExtension), ["m4a", "m4a", "m4a", "wav"])
        XCTAssertEqual(TakeAudioFormat.balanced.settings(sampleRate: 48_000, channels: 2)[AVFormatIDKey] as? AudioFormatID,
                       kAudioFormatMPEG4AAC)
        XCTAssertEqual(TakeAudioFormat.balanced.settings(sampleRate: 48_000, channels: 2)[AVEncoderBitRateKey] as? Int, 256_000)
        XCTAssertEqual(TakeAudioFormat.smallest.settings(sampleRate: 48_000, channels: 2)[AVEncoderBitRateKey] as? Int, 128_000)
        XCTAssertEqual(TakeAudioFormat.lossless.settings(sampleRate: 48_000, channels: 2)[AVFormatIDKey] as? AudioFormatID,
                       kAudioFormatAppleLossless)
        XCTAssertEqual(TakeAudioFormat.uncompressed.settings(sampleRate: 48_000, channels: 2)[AVFormatIDKey] as? AudioFormatID,
                       kAudioFormatLinearPCM)
        let estimates = TakeAudioFormat.allCases.map(\.bytesPerMinute)
        XCTAssertEqual(estimates, estimates.sorted(), "Each step up costs more space")
        XCTAssertEqual(TakeAudioFormat.uncompressed.bytesPerMinute, 48_000 * 2 * 2 * 60)
    }

    // MARK: Takes

    func testEveryTakeFormatRoundTripsWithItsDurationAndCodec() throws {
        let pcm = music()
        var sizes: [TakeAudioFormat: Int] = [:]
        for format in TakeAudioFormat.allCases {
            let url = folder.appending(path: "take-\(format.rawValue).\(format.fileExtension)")
            let written = try AudioStorageEncoder.writeTake(pcm: pcm, channels: 2, sampleRate: 48_000, format: format, to: url)
            XCTAssertEqual(written, 96_000)
            let decoded = try read(url)
            XCTAssertEqual(decoded.frames, 96_000, "\(format) keeps the take's length")
            XCTAssertEqual(decoded.format, [kAudioFormatMPEG4AAC, kAudioFormatMPEG4AAC, kAudioFormatAppleLossless,
                                            kAudioFormatLinearPCM][TakeAudioFormat.allCases.firstIndex(of: format)!])
            sizes[format] = try size(url)
        }
        XCTAssertLessThan(sizes[.smallest]!, sizes[.balanced]!)
        XCTAssertLessThan(sizes[.balanced]!, sizes[.lossless]!)
        XCTAssertLessThan(sizes[.lossless]!, sizes[.uncompressed]!)
        XCTAssertLessThan(Double(sizes[.balanced]!), Double(sizes[.uncompressed]!) * 0.3, "The default is far smaller than WAV")
        let hidden = try FileManager.default.contentsOfDirectory(atPath: folder.path).filter { $0.hasPrefix(".") }
        XCTAssertEqual(hidden, [], "No staging file is left behind")
    }

    func testLosslessTakesKeepEverySixteenBitSample() throws {
        let pcm = music()
        let lossless = folder.appending(path: "take.m4a")
        let wave = folder.appending(path: "take.wav")
        try AudioStorageEncoder.writeTake(pcm: pcm, channels: 2, sampleRate: 48_000, format: .lossless, to: lossless)
        try AudioStorageEncoder.writeTake(pcm: pcm, channels: 2, sampleRate: 48_000, format: .uncompressed, to: wave)
        XCTAssertEqual(try read(lossless).left, try read(wave).left, "Apple Lossless decodes to the WAV's samples")
    }

    func testLossyTakesLeaveHeadroomSoDecodingNeverClips() throws {
        let loud = music(peak: 0.99)
        let url = folder.appending(path: "loud.m4a")
        try AudioStorageEncoder.writeTake(pcm: loud, channels: 2, sampleRate: 48_000, format: .balanced, to: url)
        let peak = try read(url).left.map(abs).max() ?? 0
        XCTAssertLessThan(peak, 1, "AAC is kept below full scale")
        XCTAssertGreaterThan(peak, 0.7, "but not made quiet")
    }

    func testInvalidAudioIsRefusedAndNothingIsWritten() {
        let url = folder.appending(path: "bad.m4a")
        XCTAssertThrowsError(try AudioStorageEncoder.writeTake(pcm: [0, .nan], channels: 2, sampleRate: 48_000, format: .balanced, to: url))
        XCTAssertThrowsError(try AudioStorageEncoder.writeTake(pcm: [0, 0, 0], channels: 2, sampleRate: 48_000, format: .balanced, to: url))
        XCTAssertFalse(FileManager.default.fileExists(atPath: url.path))
    }

    func testAFailedWriteNeverReplacesTheExistingFile() throws {
        let url = folder.appending(path: "take.m4a")
        try AudioStorageEncoder.writeTake(pcm: music(), channels: 2, sampleRate: 48_000, format: .balanced, to: url)
        let original = try Data(contentsOf: url)

        struct Interrupted: Error {}
        XCTAssertThrowsError(try AudioStorageEncoder.writeAtomically(to: url) { staging in
            try Data("half a file".utf8).write(to: staging)
            throw Interrupted()
        })
        // A file that doesn't decode to the promised length is refused too.
        XCTAssertThrowsError(try AudioStorageEncoder.writeAtomically(to: url) { staging in
            try AudioStorageEncoder.writeTake(pcm: self.music(seconds: 1), channels: 2, sampleRate: 48_000, format: .balanced,
                                              to: self.folder.appending(path: "short.m4a"))
            try FileManager.default.copyItem(at: self.folder.appending(path: "short.m4a"), to: staging)
            return 96_000
        }) { error in
            guard case AudioStorageError.unverifiable = error else { return XCTFail("\(error)") }
        }
        XCTAssertEqual(try Data(contentsOf: url), original, "The take is untouched")
        let hidden = try FileManager.default.contentsOfDirectory(atPath: folder.path).filter { $0.hasPrefix(".") }
        XCTAssertEqual(hidden, [])
    }

    @MainActor
    func testADemoTakeIsSavedInTheChosenFormat() throws {
        let url = try DemoRender.writeTones(seed: 3, in: folder, format: .balanced)
        XCTAssertEqual(url.pathExtension, "m4a")
        XCTAssertEqual(try read(url).frames, 15 * 48_000)
        XCTAssertEqual(AudioStorageEncoder.codecName(of: url), "AAC")
    }

    // MARK: Mix lanes and stems

    func testMixLanesAreStoredLosslessAndFallBackToFloatWhenLouderThanFullScale() throws {
        let format = try XCTUnwrap(AVAudioFormat(standardFormatWithSampleRate: 48_000, channels: 1))
        let buffer = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 4800))
        buffer.frameLength = 4800
        for frame in 0..<4800 { buffer.floatChannelData![0][frame] = Float((Int(sin(Double(frame) / 9) * 8_000_000)) ) / 8_388_608 }

        let quiet = folder.appending(path: "quiet.caf")
        let writer = try WorkingAudioWriter(url: quiet, format: format, storage: .lossless, integerBits: 24)
        try writer.write(from: buffer)
        writer.close()
        XCTAssertFalse(writer.isFloat)
        let stored = try read(quiet)
        XCTAssertEqual(stored.format, kAudioFormatAppleLossless)
        XCTAssertEqual(stored.left, Array(UnsafeBufferPointer(start: buffer.floatChannelData![0], count: 4800)),
                       "24-bit Apple Lossless keeps every 24-bit sample")

        let loud = folder.appending(path: "loud.caf")
        let switching = try WorkingAudioWriter(url: loud, format: format, storage: .lossless, integerBits: 24)
        try switching.write(from: buffer)
        let hot = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 100))
        hot.frameLength = 100
        for frame in 0..<100 { hot.floatChannelData![0][frame] = 1.5 }
        try switching.write(from: hot)
        switching.close()
        XCTAssertTrue(switching.isFloat)
        let kept = try read(loud)
        XCTAssertEqual(kept.format, kAudioFormatLinearPCM)
        XCTAssertEqual(kept.frames, 4900)
        XCTAssertEqual(Array(kept.left.prefix(4800)), stored.left, "What was written before the switch is unchanged")
        XCTAssertEqual(kept.left.last, 1.5, "Overs are kept, never clipped")
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: folder.path).filter { $0.hasPrefix(".") }, [])
    }

    func testUncompressedMixLanesStayFloat() throws {
        let format = try XCTUnwrap(AVAudioFormat(standardFormatWithSampleRate: 48_000, channels: 2))
        let url = folder.appending(path: "lane.caf")
        let writer = try WorkingAudioWriter(url: url, format: format, storage: .uncompressed)
        let buffer = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 10))
        buffer.frameLength = 10
        try writer.write(from: buffer)
        writer.close()
        XCTAssertEqual(try read(url).format, kAudioFormatLinearPCM)
    }

    func testLaneDepthFollowsTheSource() {
        func pcm(bits: UInt32, float: Bool = false, rate: Double = 48_000) -> AudioStreamBasicDescription {
            var description = AudioStreamBasicDescription()
            description.mFormatID = kAudioFormatLinearPCM
            description.mBitsPerChannel = bits
            description.mSampleRate = rate
            description.mFormatFlags = float ? kAudioFormatFlagIsFloat : kAudioFormatFlagIsSignedInteger
            return description
        }
        XCTAssertEqual(MixSessionStore.integerBits(for: pcm(bits: 16)), 16)
        XCTAssertEqual(MixSessionStore.integerBits(for: pcm(bits: 16, rate: 44_100)), 24, "Resampled audio needs more depth")
        XCTAssertEqual(MixSessionStore.integerBits(for: pcm(bits: 24)), 24)
        XCTAssertEqual(MixSessionStore.integerBits(for: pcm(bits: 32, float: true)), 24)
        var aac = AudioStreamBasicDescription()
        aac.mFormatID = kAudioFormatMPEG4AAC
        aac.mSampleRate = 48_000
        XCTAssertEqual(MixSessionStore.integerBits(for: aac), 16)
    }

    func testImportingATakeIntoMixStoresAnAppleLosslessLaneThatPlaysBack() throws {
        let previous = StoragePreferences.defaults
        defer { StoragePreferences.use(previous) }
        StoragePreferences.use(defaults)
        let take = folder.appending(path: "take.m4a")
        try AudioStorageEncoder.writeTake(pcm: music(), channels: 2, sampleRate: 48_000, format: .balanced, to: take)
        let store = MixSessionStore(root: folder.appending(path: "Mixes", directoryHint: .isDirectory))
        let session = MixSession()
        let tracks = try store.importAudio(take, into: session.id, name: "Take")
        let asset = store.sourceURL(for: try XCTUnwrap(tracks.first), in: session.id)
        let lane = try read(asset)
        XCTAssertEqual(lane.format, kAudioFormatAppleLossless)
        XCTAssertEqual(lane.frames, 96_000)
        XCTAssertLessThan(try size(asset), 96_000 * 2 * 4, "Smaller than the float lane it replaces")
    }

    // MARK: Recordings

    private func wave(bits: Int, float: Bool = false, named name: String) throws -> URL {
        let url = folder.appending(path: name)
        let settings: [String: Any] = [AVFormatIDKey: kAudioFormatLinearPCM, AVSampleRateKey: 44_100, AVNumberOfChannelsKey: 2,
                                       AVLinearPCMBitDepthKey: bits, AVLinearPCMIsFloatKey: float, AVLinearPCMIsBigEndianKey: false]
        let file = try AVAudioFile(forWriting: url, settings: settings, commonFormat: .pcmFormatFloat32, interleaved: false)
        let format = file.processingFormat
        let buffer = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 44_100))
        buffer.frameLength = 44_100
        for channel in 0..<2 {
            for frame in 0..<44_100 {
                buffer.floatChannelData![channel][frame] = Float(sin(Double(frame) * 0.05 * Double(channel + 1))) * 0.5
            }
        }
        try file.write(from: buffer)
        file.close()
        return url
    }

    func testUncompressedRecordingsBecomeBitExactAppleLossless() throws {
        for bits in [16, 24] {
            let source = try wave(bits: bits, named: "Take \(bits).wav")
            let original = try read(source).left
            let stored = try RecordingStorage.store(source, policy: .storeLossless)
            XCTAssertEqual(stored.lastPathComponent, "Take \(bits).m4a")
            XCTAssertFalse(FileManager.default.fileExists(atPath: source.path), "The PCM copy goes once the lossless one is checked")
            let decoded = try read(stored)
            XCTAssertEqual(decoded.format, kAudioFormatAppleLossless)
            XCTAssertEqual(decoded.left, original, "\(bits)-bit samples are kept exactly")
        }
    }

    func testFloatAndCompressedRecordingsAndKeepOriginalAreLeftAlone() throws {
        let float = try wave(bits: 32, float: true, named: "Float.wav")
        XCTAssertEqual(try RecordingStorage.store(float, policy: .storeLossless), float)
        let aac = folder.appending(path: "Phone.m4a")
        try AudioStorageEncoder.writeTake(pcm: music(), channels: 2, sampleRate: 48_000, format: .smallest, to: aac)
        XCTAssertEqual(try RecordingStorage.store(aac, policy: .storeLossless), aac)
        let pcm = try wave(bits: 16, named: "Keep.wav")
        XCTAssertEqual(try RecordingStorage.store(pcm, policy: .keepOriginal), pcm)
        XCTAssertTrue(FileManager.default.fileExists(atPath: pcm.path))
    }

    func testTheLibraryKeepsALosslessCopyAndStillSpotsTheSameFileAgain() async throws {
        let store = RecordingLibraryStore(root: folder.appending(path: "Recordings", directoryHint: .isDirectory), policy: .storeLossless)
        let source = try wave(bits: 16, named: "Morning take.wav")
        let first = try await store.importRecording(from: source)
        XCTAssertFalse(first.reused)
        XCTAssertEqual(first.recording.originalName, "Morning take.wav")
        XCTAssertEqual(first.recording.storedName, "Morning take.m4a")
        let audio = store.audioURL(first.recording)
        XCTAssertEqual(audio.pathExtension, "m4a")
        XCTAssertEqual(try read(audio).frames, 44_100)
        XCTAssertTrue(FileManager.default.fileExists(atPath: source.path), "The musician's own file is never touched")

        let again = try await store.importRecording(from: source)
        XCTAssertTrue(again.reused, "A second import of the same file reuses the first")
        let contents = await store.contents()
        XCTAssertEqual(contents.recordings.map(\.id), [first.recording.id])
        XCTAssertTrue(contents.missingAudio.isEmpty)
    }

    // MARK: Covers

    func testCoversAreHEICWhereTheSystemCanEncodeItAndJPEGOtherwise() throws {
        let data = try XCTUnwrap(TakeCoverFile.encoded(image(), quality: .efficient))
        XCTAssertEqual(TakeCoverFile.fileExtension(of: data), TakeCoverFile.canEncodeHEIC ? "heic" : "jpg")
        let url = try TakeCoverFile.write(data, in: folder, besideAudioNamed: "generated-A.m4a")
        XCTAssertEqual(url.pathExtension, TakeCoverFile.canEncodeHEIC ? "heic" : "jpg")
        XCTAssertTrue(TakeCoverFile.isCover(named: url.lastPathComponent))
        XCTAssertEqual(TakeCoverFile.load(url)?.width, 1024, "Efficient keeps the pressed sleeve's own size")

        let high = try XCTUnwrap(TakeCoverFile.encoded(image(side: 2048), quality: .high))
        XCTAssertGreaterThan(high.count, data.count / 2)
        if TakeCoverFile.canEncodeHEIC {
            let jpeg = try XCTUnwrap(CGImageDestinationCopyTypeIdentifiers() as? [String]).contains(UTType.jpeg.identifier)
            XCTAssertTrue(jpeg)
        }
    }

    func testAJPEGCoverKeepsItsNameAndUnknownBytesAreRefused() throws {
        let output = NSMutableData()
        let destination = try XCTUnwrap(CGImageDestinationCreateWithData(output, UTType.jpeg.identifier as CFString, 1, nil))
        CGImageDestinationAddImage(destination, image(side: 64), nil)
        XCTAssertTrue(CGImageDestinationFinalize(destination))
        let url = try TakeCoverFile.write(output as Data, in: folder)
        XCTAssertEqual(url.pathExtension, "jpg", "A cover put back by undo keeps its own format")
        XCTAssertEqual(TakeCoverFile.jpegData(of: url), output as Data)
        XCTAssertThrowsError(try TakeCoverFile.write(Data("not an image".utf8), in: folder))
        XCTAssertFalse(TakeCoverFile.isCover(named: "cover-1.png"))
    }

    func testExportedArtworkIsJPEGEvenFromAHEICCover() throws {
        let cover = try TakeCoverFile.write(image(side: 256), in: folder, quality: .efficient)
        let items = AudioExportService.metadata(title: "Night drive", artwork: cover)
        let artwork = try XCTUnwrap(items.first { $0.identifier == .commonIdentifierArtwork })
        XCTAssertEqual(artwork.dataType, kCMMetadataBaseDataType_JPEG as String)
        XCTAssertEqual(TakeCoverFile.fileExtension(of: try XCTUnwrap(artwork.dataValue)), "jpg")
    }

    // MARK: Export

    func testExportAsStoredCopiesWithoutReencodingAndWAVDecodes() async throws {
        let take = folder.appending(path: "take.m4a")
        try AudioStorageEncoder.writeTake(pcm: music(), channels: 2, sampleRate: 48_000, format: .balanced, to: take)
        let stored = try await AudioExportService().export(sourceURL: take, destinationURL: folder.appending(path: "Out.m4a"),
                                                            format: .stored)
        XCTAssertEqual(try read(stored).format, kAudioFormatMPEG4AAC)
        XCTAssertEqual(try read(stored).frames, 96_000)

        let titled = try await AudioExportService().export(sourceURL: take, destinationURL: folder.appending(path: "Titled.m4a"),
                                                            format: .stored, title: "Night drive")
        let asset = AVURLAsset(url: titled)
        let metadata = try await asset.load(.commonMetadata)
        let title = try await metadata.first { $0.commonKey == .commonKeyTitle }?.load(.stringValue)
        XCTAssertEqual(title, "Night drive")

        let wave = try await AudioExportService().export(sourceURL: take, destinationURL: folder.appending(path: "Out.wav"), format: .wav)
        XCTAssertTrue(AudioExportService.isWAVE(wave), "WAV export decodes a compressed take rather than renaming it")
        XCTAssertEqual(try read(wave).format, kAudioFormatLinearPCM)
        XCTAssertEqual(AudioExportFormat.stored.fileExtension(for: take), "m4a")
        XCTAssertEqual(AudioExportFormat.wav.fileExtension(for: take), "wav")
    }

    // MARK: Drag

    @MainActor
    func testADraggedM4ATakePromisesAnM4A() throws {
        let take = folder.appending(path: "generated-1.m4a")
        try AudioStorageEncoder.writeTake(pcm: music(seconds: 0.5), channels: 2, sampleRate: 48_000, format: .balanced, to: take)
        let item = LibraryDragItem(source: take, title: "Night drive", isRecording: false)
        XCTAssertEqual(UTType(item.fileType)?.conforms(to: .mpeg4Audio), true)
        XCTAssertEqual(item.filePromiseProvider(item, fileNameForType: item.fileType), "Night drive.m4a")
        let copy = try LibraryDragItem.writeCopy(of: take, to: folder.appending(path: "Night drive.m4a"))
        XCTAssertEqual(try Data(contentsOf: copy), try Data(contentsOf: take))
    }

    // MARK: Sweep and leftovers

    @MainActor
    func testTheSweepKeepsNewFormatsATakeUsesAndListsTheRest() async throws {
        let container = try ModelContainer(for: GeneratedTrack.self, configurations: ModelConfiguration(isStoredInMemoryOnly: true))
        let service = HistoryService(context: container.mainContext)
        let kept = folder.appending(path: "generated-kept.m4a")
        let keptCover = folder.appending(path: "generated-kept.cover-0a1b2c3d.heic")
        let orphan = folder.appending(path: "generated-gone.m4a")
        let orphanCover = folder.appending(path: "generated-gone.cover-ffffffff.heic")
        let partial = folder.appending(path: ".generated-x.partial-1234abcd.m4a")
        for file in [kept, keptCover, orphan, orphanCover, partial] {
            try Data("data".utf8).write(to: file)
            try FileManager.default.setAttributes([.modificationDate: Date.now.addingTimeInterval(-3600)], ofItemAtPath: file.path)
        }
        let track = GeneratedTrack(title: "Kept", prompt: "", lyrics: "", tags: [], duration: 30, variance: 0.5, seed: nil,
                                   generationID: UUID().uuidString, audioFilePath: kept.path)
        track.coverFilePath = keptCover.path
        try service.insert(track)

        let found = try await service.orphans(in: folder)
        XCTAssertEqual(Set(found.map(\.name)), [orphan.lastPathComponent, orphanCover.lastPathComponent, partial.lastPathComponent])
        XCTAssertEqual(found.first { $0.url.lastPathComponent == partial.lastPathComponent }?.reason, "Unfinished save")
        XCTAssertTrue(FileManager.default.fileExists(atPath: orphan.path), "Finding removes nothing")

        try await service.reconcileOrphans(in: folder)
        XCTAssertEqual(Set(try FileManager.default.contentsOfDirectory(atPath: folder.path)),
                       [kept.lastPathComponent, keptCover.lastPathComponent])
    }

    func testUnfinishedWorkOfEndedSessionsIsSweptButRunningWorkStays() throws {
        let own = try TemporaryWork.folder("separation", in: folder)
        // A pid that cannot be running.
        let ended = folder.appending(path: "\(TemporaryWork.prefix)99999999-tempo-\(UUID().uuidString)", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: ended, withIntermediateDirectories: true)
        let unrelated = folder.appending(path: "Something-else", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: unrelated, withIntermediateDirectories: true)

        XCTAssertEqual(TemporaryWork.leftovers(in: folder).map(\.lastPathComponent), [ended.lastPathComponent])
        TemporaryWork.sweep(in: folder)
        XCTAssertTrue(FileManager.default.fileExists(atPath: own.path), "This session's work stays while it runs")
        XCTAssertFalse(FileManager.default.fileExists(atPath: ended.path))
        TemporaryWork.sweep(in: folder, includingOwn: true)
        XCTAssertFalse(FileManager.default.fileExists(atPath: own.path), "At quit, this session's work goes too")
        XCTAssertTrue(FileManager.default.fileExists(atPath: unrelated.path), "Nothing else in the folder is touched")
    }

    func testCachesAreTrimmedOldestFirstToTheirLimit() throws {
        let cache = folder.appending(path: "Caches", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: cache, withIntermediateDirectories: true)
        var files: [URL] = []
        for index in 0..<4 {
            let file = cache.appending(path: "entry-\(index)")
            try Data(repeating: UInt8(index), count: 200_000).write(to: file)
            let date = Date.now.addingTimeInterval(Double(index - 10) * 3600)
            try FileManager.default.setAttributes([.modificationDate: date], ofItemAtPath: file.path)
            files.append(file)
        }
        let before = StorageMeter.allocatedSize(of: cache)
        XCTAssertGreaterThanOrEqual(before, 800_000)
        let freed = StorageMeter.trim([cache], to: before - 300_000)
        XCTAssertGreaterThanOrEqual(freed, 300_000)
        XCTAssertLessThanOrEqual(StorageMeter.allocatedSize(of: cache), before - 300_000)
        XCTAssertFalse(FileManager.default.fileExists(atPath: files[0].path), "The oldest entry goes first")
        XCTAssertTrue(FileManager.default.fileExists(atPath: files[3].path), "The newest stays")
        XCTAssertEqual(StorageMeter.trim([cache], to: .max), 0, "Nothing goes under the limit")
        StorageMeter.empty([cache])
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: cache.path), [])
        XCTAssertTrue(FileManager.default.fileExists(atPath: cache.path), "Clearing keeps the folder")
    }

    func testDiagnosticsKeepTheNewestReportsWithinTwoWeeks() throws {
        let now = Date.now
        for index in 0..<25 {
            let report = folder.appending(path: "playback-\(index).json")
            try Data("{}".utf8).write(to: report)
            try FileManager.default.setAttributes([.modificationDate: now.addingTimeInterval(-Double(index) * 60)], ofItemAtPath: report.path)
        }
        let stale = folder.appending(path: "playback-old.json")
        try Data("{}".utf8).write(to: stale)
        try FileManager.default.setAttributes([.modificationDate: now.addingTimeInterval(-15 * 24 * 3600)], ofItemAtPath: stale.path)
        DiagnosticsRotation.rotate(folder, now: now)
        let left = try FileManager.default.contentsOfDirectory(atPath: folder.path)
        XCTAssertEqual(left.count, 20)
        XCTAssertTrue(left.contains("playback-0.json"))
        XCTAssertFalse(left.contains("playback-old.json"))
    }

    // MARK: Usage and leftovers on a whole library

    private func locations() throws -> StorageLocations {
        func make(_ name: String) throws -> URL {
            let url = folder.appending(path: name, directoryHint: .isDirectory)
            try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
            return url
        }
        return StorageLocations(generated: try make("Generated"), mixes: try make("Mixes"), recordings: try make("Recordings"),
                                sounds: try make("Sounds"), models: try make("Models"), packs: try make("CoreAIPacks"),
                                caches: try make("Caches"), diagnostics: try make("Diagnostics"), temporary: try make("Temporary"))
    }

    private func fill(_ url: URL, _ bytes: Int) throws {
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try Data(repeating: 1, count: bytes).write(to: url)
    }

    func testUsageIsMeasuredByKindWithModelsApart() throws {
        let places = try locations()
        try fill(places.generated.appending(path: "generated-a.m4a"), 400_000)
        try fill(places.generated.appending(path: "generated-a.cover-12345678.heic"), 100_000)
        let session = MixSession()
        let lane = UUID(), stem = UUID()
        var mix = session
        mix.tracks = [MixTrack(name: "Lane", assetID: lane, sourceDuration: 1, channels: [0], channelPeaks: [[0]], trimEnd: 1),
                      MixTrack(name: "Stem", assetID: stem, sourceDuration: 1, channels: [0], channelPeaks: [[0]], trimEnd: 1)]
        mix.tracks[1].isStem = true
        let sessionFolder = places.mixes.appending(path: session.id.uuidString, directoryHint: .isDirectory)
        try fill(sessionFolder.appending(path: lane.uuidString + ".caf"), 300_000)
        try fill(sessionFolder.appending(path: stem.uuidString + ".caf"), 200_000)
        try JSONEncoder().encode(mix).write(to: sessionFolder.appending(path: "Session.json"))
        let sound = places.sounds.appending(path: UUID().uuidString, directoryHint: .isDirectory)
        try fill(sound.appending(path: "Adapter/Versions/\(UUID().uuidString).safetensors"), 250_000)
        try fill(sound.appending(path: "Clips/a.wav"), 150_000)
        try fill(sound.appending(path: "Adapter/Training/Examples/\(String(repeating: "a", count: 64)).safetensors"), 50_000)
        try fill(places.caches.appending(path: "com.apple.e5rt/model"), 120_000)
        try fill(places.models.appending(path: "turbo/dit/dit_weights.safetensors"), 900_000)

        let usage = Dictionary(uniqueKeysWithValues: places.measure().map { ($0.kind, $0.bytes) })
        func near(_ kind: StorageKind, _ bytes: Int64, file: StaticString = #filePath, line: UInt = #line) {
            XCTAssertEqual(Double(usage[kind] ?? 0), Double(bytes), accuracy: 16_384, "\(kind)", file: file, line: line)
        }
        near(.takes, 400_000)
        near(.covers, 100_000)
        near(.stems, 200_000)
        XCTAssertGreaterThanOrEqual(usage[.mixes] ?? 0, 300_000)
        near(.soundVersions, 250_000)
        near(.soundTraining, 150_000)
        near(.caches, 170_000)
        near(.models, 900_000)
        XCTAssertEqual(StorageKind.allCases.filter(\.isModel), [.models])
    }

    func testLeftoversNeverIncludeSavedVersionsOrThePausedRunsCheckpoint() throws {
        let places = try locations()
        let adapter = places.sounds.appending(path: "\(UUID().uuidString)/Adapter", directoryHint: .isDirectory)
        let version = adapter.appending(path: "Versions/\(UUID().uuidString).safetensors")
        try fill(version, 10_000)
        let job = SoundTrainingWorkspace.Job(id: UUID(), recipe: "r", totalSteps: 100, seed: 1, completedSteps: 40)
        try fill(adapter.appending(path: "Training/job.json"), 0)
        try JSONEncoder().encode(job).write(to: adapter.appending(path: "Training/job.json"))
        let resume = adapter.appending(path: "Training/Checkpoints/\(job.id.uuidString)-40.safetensors")
        let stale = adapter.appending(path: "Training/Checkpoints/\(UUID().uuidString)-90.safetensors")
        let staged = adapter.appending(path: "Training/publish-\(UUID().uuidString).safetensors")
        for file in [resume, stale, staged] { try fill(file, 5_000) }
        let halfDeleted = places.recordings.appending(path: ".deleting-\(UUID().uuidString)", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: halfDeleted, withIntermediateDirectories: true)

        let found = Set(places.leftovers().map(\.url.lastPathComponent))
        XCTAssertEqual(found, [stale.lastPathComponent, staged.lastPathComponent, halfDeleted.lastPathComponent])
        XCTAssertFalse(found.contains(version.lastPathComponent), "Saved sound versions are never leftovers")
        XCTAssertFalse(found.contains(resume.lastPathComponent), "A paused run keeps the checkpoint it resumes from")

        // Clear caches leaves the paused run's encoded examples alone.
        let examples = adapter.appending(path: "Training/Examples", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: examples, withIntermediateDirectories: true)
        XCTAssertFalse(places.clearableCaches.contains(examples))
    }

    @MainActor
    func testStorageCenterSavesChoicesAndRemovesOnlyWhatItListed() async throws {
        let places = try locations()
        let previous = StoragePreferences.defaults
        defer { StoragePreferences.use(previous) }
        let center = StorageCenter(locations: places, defaults: defaults)
        center.preferences.takes = .lossless
        XCTAssertEqual(StoragePreferences(defaults: defaults).takes, .lossless)
        XCTAssertEqual(StoragePreferences.current.takes, .lossless, "Writers see the choice at once")

        let stale = places.temporary.appending(path: "\(TemporaryWork.prefix)99999999-x-\(UUID().uuidString)", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: stale, withIntermediateDirectories: true)
        let leftovers = await center.findLeftovers()
        XCTAssertEqual(leftovers.map(\.url.lastPathComponent), [stale.lastPathComponent])
        await center.remove(leftovers)
        XCTAssertFalse(FileManager.default.fileExists(atPath: stale.path))
        XCTAssertNotNil(center.report)

        try fill(places.caches.appending(path: "entry"), 50_000)
        await center.clearCaches()
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: places.caches.path), [])
        XCTAssertEqual(center.bytes(.caches), 0)
    }
}

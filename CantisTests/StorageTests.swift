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

    /// A WAV written byte by byte: WAVE_FORMAT_EXTENSIBLE with `valid` bits in `container`-bit words, a channel mask,
    /// noise on every bit the format holds, a different signal in each channel, and any `chunks` before the audio.
    private func handWAV(named name: String, container: Int, valid: Int, channels: Int, mask: UInt32,
                         frames: Int = 70_000, chunks: [(String, Data)] = []) throws -> URL {
        var data = Data()
        func u32(_ value: UInt32) { withUnsafeBytes(of: value.littleEndian) { data.append(contentsOf: $0) } }
        func u16(_ value: UInt16) { withUnsafeBytes(of: value.littleEndian) { data.append(contentsOf: $0) } }
        func id(_ name: String) { data.append(contentsOf: Array(name.utf8)) }
        let width = container / 8
        id("RIFF"); u32(0); id("WAVE")
        id("fmt "); u32(40); u16(0xFFFE); u16(UInt16(channels)); u32(48_000); u32(UInt32(48_000 * width * channels))
        u16(UInt16(width * channels)); u16(UInt16(container)); u16(22); u16(UInt16(valid)); u32(mask)
        data.append(contentsOf: [0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71])
        for (name, payload) in chunks {
            id(name); u32(UInt32(payload.count)); data.append(payload)
            if payload.count % 2 == 1 { data.append(0) }
        }
        var audio = Data(capacity: frames * channels * width)
        var seed = UInt64(valid * 31 + channels)
        for _ in 0..<frames {
            for channel in 0..<channels {
                seed = seed &* 6364136223846793005 &+ 1442695040888963407
                let sample = ((Int64(Int32(truncatingIfNeeded: seed >> 32)) >> (32 - valid)) / Int64(channel + 1)) << (container - valid)
                for byte in 0..<width { audio.append(UInt8(truncatingIfNeeded: sample >> (8 * byte))) }
            }
        }
        id("data"); u32(UInt32(audio.count)); data.append(audio)
        withUnsafeBytes(of: UInt32(data.count - 8).littleEndian) { data.replaceSubrange(4..<8, with: $0) }
        let url = folder.appending(path: name)
        try data.write(to: url)
        return url
    }

    /// Every channel's integer samples, decoded through Core Audio.
    private func integerChannels(_ url: URL) throws -> [[Int32]] {
        let file = try AVAudioFile(forReading: url, commonFormat: .pcmFormatInt32, interleaved: false)
        let buffer = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: AVAudioFrameCount(file.length)))
        try file.read(into: buffer)
        return (0..<Int(buffer.format.channelCount)).map {
            Array(UnsafeBufferPointer(start: buffer.int32ChannelData![$0], count: Int(buffer.frameLength)))
        }
    }

    func testTwentyAndThirtyTwoBitRecordingsKeepEveryChannelExactly() throws {
        for (container, valid) in [(24, 20), (32, 32)] {
            let source = try handWAV(named: "Deep \(valid).wav", container: container, valid: valid, channels: 2, mask: 3)
            let original = try integerChannels(source)
            XCTAssertNotEqual(original[0], original[1])
            let stored = try RecordingStorage.store(source, policy: .storeLossless)
            XCTAssertEqual(stored.pathExtension, "m4a", "\(valid)-bit PCM is stored lossless")
            XCTAssertEqual(AudioStorageEncoder.codecName(of: stored), "Apple Lossless")
            XCTAssertEqual(try integerChannels(stored), original, "\(valid)-bit samples are identical in both channels")
            XCTAssertFalse(FileManager.default.fileExists(atPath: source.path))
        }
    }

    func testRecordingsWithMetadataChunksAreKeptAsTheyCame() throws {
        let padded = try handWAV(named: "Padded.wav", container: 24, valid: 24, channels: 2, mask: 3, frames: 4_800,
                                 chunks: [("JUNK", Data(count: 28))])
        XCTAssertEqual(try RecordingStorage.store(padded, policy: .storeLossless).pathExtension, "m4a", "Padding is not metadata")
        for chunk in ["bext", "cue ", "smpl", "iXML", "LIST"] {
            let name = "With \(chunk.trimmingCharacters(in: .whitespaces)).wav"
            let source = try handWAV(named: name, container: 24, valid: 24, channels: 2, mask: 3, frames: 4_800,
                                     chunks: [(chunk, Data(repeating: 0x20, count: 64))])
            let before = try Data(contentsOf: source)
            XCTAssertFalse(RecordingStorage.onlyAudioChunks(in: source), chunk)
            XCTAssertEqual(try RecordingStorage.store(source, policy: .storeLossless), source, "A \(chunk) chunk keeps the original")
            XCTAssertEqual(try Data(contentsOf: source), before)
            XCTAssertFalse(FileManager.default.fileExists(atPath: source.deletingPathExtension().appendingPathExtension("m4a").path))
        }
    }

    /// A 24-bit CAF whose layout names each channel's speaker, with a different signal per channel.
    private func describedCAF(named name: String, labels: [AudioChannelLabel]) throws -> URL {
        let size = MemoryLayout<AudioChannelLayout>.offset(of: \AudioChannelLayout.mChannelDescriptions)!
            + labels.count * MemoryLayout<AudioChannelDescription>.stride
        let raw = UnsafeMutableRawPointer.allocate(byteCount: size, alignment: MemoryLayout<AudioChannelLayout>.alignment)
        defer { raw.deallocate() }
        raw.initializeMemory(as: UInt8.self, repeating: 0, count: size)
        let pointer = raw.assumingMemoryBound(to: AudioChannelLayout.self)
        pointer.pointee.mChannelLayoutTag = kAudioChannelLayoutTag_UseChannelDescriptions
        pointer.pointee.mNumberChannelDescriptions = UInt32(labels.count)
        let descriptions = raw.advanced(by: size - labels.count * MemoryLayout<AudioChannelDescription>.stride)
            .assumingMemoryBound(to: AudioChannelDescription.self)
        for (index, label) in labels.enumerated() { descriptions[index].mChannelLabel = label }
        let layout = AVAudioChannelLayout(layout: pointer)
        let data = RecordingStorage.layoutData(layout)
        XCTAssertEqual(data.count, size, "The layout is passed with every channel description")

        let url = folder.appending(path: name)
        let settings: [String: Any] = [AVFormatIDKey: kAudioFormatLinearPCM, AVSampleRateKey: 48_000, AVNumberOfChannelsKey: labels.count,
                                       AVLinearPCMBitDepthKey: 24, AVLinearPCMIsFloatKey: false, AVLinearPCMIsBigEndianKey: false,
                                       AVChannelLayoutKey: data]
        let file = try AVAudioFile(forWriting: url, settings: settings, commonFormat: .pcmFormatInt32, interleaved: false)
        let buffer = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: 9_600))
        buffer.frameLength = 9_600
        for channel in 0..<labels.count {
            for frame in 0..<9_600 {
                buffer.int32ChannelData![channel][frame] = Int32(truncatingIfNeeded: (frame &* 7_919 &+ channel &* 104_729) &* 2_654_435_761) & ~0xFF
            }
        }
        try file.write(from: buffer)
        file.close()
        return url
    }

    func testMultichannelRecordingsAreStoredOnlyWhenEveryChannelKeepsItsSpeaker() throws {
        // Already in Apple Lossless's 5.1 order: every channel and its speaker survive.
        let ordered = try describedCAF(named: "Room 5.1.caf", labels: [kAudioChannelLabel_Center, kAudioChannelLabel_Left,
            kAudioChannelLabel_Right, kAudioChannelLabel_LeftSurround, kAudioChannelLabel_RightSurround, kAudioChannelLabel_LFEScreen])
        let original = try integerChannels(ordered)
        let stored = try RecordingStorage.store(ordered, policy: .storeLossless)
        XCTAssertEqual(stored.pathExtension, "m4a")
        XCTAssertEqual(try integerChannels(stored), original, "All six channels are identical")
        XCTAssertEqual(try AVAudioFile(forReading: stored).fileFormat.channelLayout?.layoutTag, kAudioChannelLayoutTag_MPEG_5_1_D)

        // In film order, Apple Lossless would relabel the channels: the original stays.
        let film = try describedCAF(named: "Film 5.1.caf", labels: [kAudioChannelLabel_Left, kAudioChannelLabel_Right,
            kAudioChannelLabel_Center, kAudioChannelLabel_LFEScreen, kAudioChannelLabel_LeftSurround, kAudioChannelLabel_RightSurround])
        XCTAssertEqual(try RecordingStorage.store(film, policy: .storeLossless), film)
        // A WAV's 5.1 and four unnamed channels can't be stored exactly either.
        let wave = try handWAV(named: "Surround.wav", container: 24, valid: 24, channels: 6, mask: 0x3F, frames: 9_600)
        XCTAssertEqual(try RecordingStorage.store(wave, policy: .storeLossless), wave)
        let quad = try handWAV(named: "Quad.wav", container: 32, valid: 32, channels: 4, mask: 0, frames: 9_600)
        XCTAssertEqual(try RecordingStorage.store(quad, policy: .storeLossless), quad)
        let names = try FileManager.default.contentsOfDirectory(atPath: folder.path)
        XCTAssertFalse(names.contains { $0.hasSuffix(".m4a") && $0 != "Room 5.1.m4a" }, "No half-made copy is left: \(names)")
        XCTAssertEqual(names.filter { $0.hasPrefix(".") }, [])
    }

    func testVerificationComparesEveryChannel() throws {
        let original = try handWAV(named: "A.wav", container: 24, valid: 24, channels: 2, mask: 3, frames: 9_600)
        var bytes = try Data(contentsOf: original)
        // The last sample of the right channel, one bit off.
        bytes[bytes.count - 3] ^= 0x01
        let changed = folder.appending(path: "B.wav")
        try bytes.write(to: changed)
        let layout = try AVAudioFile(forReading: original).fileFormat.channelLayout
        XCTAssertNoThrow(try RecordingStorage.verify(original, against: original, common: .pcmFormatInt32, sourceLayout: layout))
        XCTAssertThrowsError(try RecordingStorage.verify(changed, against: original, common: .pcmFormatInt32, sourceLayout: layout))
    }

    func testAFailedConversionKeepsTheOriginalAndOnlyCancellingStopsTheImport() throws {
        let source = try wave(bits: 16, named: "Kept.wav")
        struct Broken: Error {}
        XCTAssertEqual(try RecordingStorage.store(source, policy: .storeLossless) { _ in throw Broken() }, source)
        XCTAssertTrue(FileManager.default.fileExists(atPath: source.path))
        XCTAssertThrowsError(try RecordingStorage.store(source, policy: .storeLossless) { _ in throw CancellationError() }) { error in
            XCTAssertTrue(error is CancellationError)
        }
        // A real failure: the folder can't take the lossless copy.
        let locked = folder.appending(path: "Locked", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: locked, withIntermediateDirectories: true)
        let inside = locked.appending(path: "Kept.wav")
        try FileManager.default.copyItem(at: source, to: inside)
        try FileManager.default.setAttributes([.posixPermissions: 0o555], ofItemAtPath: locked.path)
        defer { try? FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: locked.path) }
        XCTAssertEqual(try RecordingStorage.store(inside, policy: .storeLossless), inside)
        XCTAssertTrue(FileManager.default.fileExists(atPath: inside.path))
    }

    func testARecordingThatCantBeConvertedStillImports() async throws {
        let store = RecordingLibraryStore(root: folder.appending(path: "Recordings", directoryHint: .isDirectory), policy: .storeLossless)
        let source = try handWAV(named: "Surround take.wav", container: 24, valid: 24, channels: 6, mask: 0x3F, frames: 9_600)
        let imported = try await store.importRecording(from: source)
        XCTAssertNil(imported.recording.storedName, "The file is kept as it came")
        XCTAssertEqual(store.audioURL(imported.recording).lastPathComponent, "Surround take.wav")
        XCTAssertEqual(try Data(contentsOf: store.audioURL(imported.recording)), try Data(contentsOf: source))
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
        let ended = folder.appending(path: "\(TemporaryWork.prefix)99999999.1-tempo-\(UUID().uuidString)", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: ended, withIntermediateDirectories: true)
        // This process's ID, but an earlier start: a dead session whose ID came round again.
        let reused = folder.appending(path: "\(TemporaryWork.prefix)\(TemporaryWork.mark(pid: getpid(), started: 1))-export-\(UUID().uuidString)",
                                      directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: reused, withIntermediateDirectories: true)
        let unrelated = folder.appending(path: "Something-else", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: unrelated, withIntermediateDirectories: true)

        XCTAssertNotEqual(TemporaryWork.ownMark, TemporaryWork.mark(pid: getpid(), started: 0), "This process's start time is known")
        XCTAssertEqual(Set(TemporaryWork.leftovers(in: folder).map(\.lastPathComponent)), [ended.lastPathComponent, reused.lastPathComponent])
        XCTAssertTrue(TemporaryWork.file("clip.wav").lastPathComponent.hasPrefix(TemporaryWork.prefix + TemporaryWork.ownMark + "-"))
        XCTAssertFalse(TemporaryWork.isLeftover(TemporaryWork.file("clip.wav").lastPathComponent))
        TemporaryWork.sweep(in: folder)
        XCTAssertTrue(FileManager.default.fileExists(atPath: own.path), "This session's work stays while it runs")
        XCTAssertFalse(FileManager.default.fileExists(atPath: ended.path))
        TemporaryWork.sweep(in: folder, includingOwn: true)
        XCTAssertFalse(FileManager.default.fileExists(atPath: own.path), "At quit, this session's work goes too")
        XCTAssertTrue(FileManager.default.fileExists(atPath: unrelated.path), "Nothing else in the folder is touched")
    }

    /// Sets when `url` was last read and written.
    private func use(_ url: URL, at date: Date) throws {
        var values = URLResourceValues()
        values.contentAccessDate = date
        values.contentModificationDate = date
        var target = url
        try target.setResourceValues(values)
    }

    func testCachesAreTrimmedOldestFirstToTheirLimit() throws {
        let cache = folder.appending(path: "Caches", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: cache, withIntermediateDirectories: true)
        var files: [URL] = []
        for index in (0..<4).reversed() {
            let file = cache.appending(path: "entry-\(index)")
            try Data(repeating: UInt8(index), count: 200_000).write(to: file)
            try use(file, at: Date.now.addingTimeInterval(Double(index - 10) * 3600))
            files.insert(file, at: 0)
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

    func testAFolderEntryCountsAsUsedWhenAnythingInsideItWas() throws {
        let cache = folder.appending(path: "Caches", directoryHint: .isDirectory)
        // A compiled model: an old file and one just used, in a folder that itself looks old.
        let model = cache.appending(path: "model-a", directoryHint: .isDirectory)
        try fill(model.appending(path: "graph/old.bin"), 200_000)
        try fill(model.appending(path: "graph/fresh.bin"), 200_000)
        try use(model.appending(path: "graph/old.bin"), at: .now.addingTimeInterval(-10 * 3600))
        try use(model.appending(path: "graph/fresh.bin"), at: .now)
        try use(model.appending(path: "graph"), at: .now.addingTimeInterval(-10 * 3600))
        try use(model, at: .now.addingTimeInterval(-10 * 3600))
        // A single entry last used five hours ago.
        let stale = cache.appending(path: "model-b")
        try fill(stale, 200_000)
        try use(stale, at: .now.addingTimeInterval(-5 * 3600))

        let total = StorageMeter.allocatedSize(of: cache)
        StorageMeter.trim([cache], to: total - 100_000)
        XCTAssertFalse(FileManager.default.fileExists(atPath: stale.path), "The entry used longest ago goes")
        XCTAssertTrue(FileManager.default.fileExists(atPath: model.appending(path: "graph/old.bin").path),
                      "A model in use goes whole or not at all, and this one was used just now")
        XCTAssertTrue(FileManager.default.fileExists(atPath: model.appending(path: "graph/fresh.bin").path))
    }

    func testCoreAICompiledModelsAreFoundUnderTheAppsOwnName() throws {
        let caches = folder.appending(path: "Caches", directoryHint: .isDirectory)
        let current = caches.appending(path: "coreai-cache/26B131/app.test", directoryHint: .isDirectory)
        let earlier = caches.appending(path: "coreai-cache/26A100/app.test", directoryHint: .isDirectory)
        try fill(current.appending(path: "\(String(repeating: "9", count: 64))/OPTIONS/model.aimodelx/main.odix"), 10_000)
        try fill(earlier.appending(path: "\(String(repeating: "1", count: 64))/OPTIONS/model.aimodelx/main.odix"), 10_000)
        try fill(caches.appending(path: "coreai-cache/26B131/com.other.app/x/model.aimodelx/main.odix"), 10_000)
        try fill(caches.appending(path: "coreai-cache/sync/26B131/lock.lock"), 0)
        let found = AppCaches.compiledModels(in: caches, named: "app.test").map(\.standardizedFileURL.path).sorted()
        XCTAssertEqual(found, [earlier, current].map(\.standardizedFileURL.path).sorted())

        var places = try locations()
        places.caches = caches
        places.cacheName = "app.test"
        let clearable = Set(places.clearableCaches.map(\.standardizedFileURL.path))
        let bounded = Set(places.boundedCaches.map(\.standardizedFileURL.path))
        let own = AppCaches.own(in: caches, named: "app.test").standardizedFileURL.path
        XCTAssertTrue(clearable.isSuperset(of: [own, current.standardizedFileURL.path, earlier.standardizedFileURL.path]))
        XCTAssertTrue(bounded.contains(current.standardizedFileURL.path))
        XCTAssertFalse(bounded.contains(own), "URL loading bounds its own cache")
        XCTAssertFalse(places.clearableCaches.contains { $0.path.contains("com.other.app") }, "Another app's models are never touched")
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
        try fill(places.caches.appending(path: "coreai-cache/26B131/\(places.cacheName)/\(UUID().uuidString)/model.aimodelx/main.odix"), 100_000)
        try fill(AppCaches.own(in: places.caches, named: places.cacheName).appending(path: "Cache.db"), 20_000)
        try fill(places.caches.appending(path: "com.apple.SomethingElse/cache"), 500_000)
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
        // A running job saves its next checkpoint before its marker moves on to it.
        let next = adapter.appending(path: "Training/Checkpoints/\(job.id.uuidString)-50.safetensors")
        let superseded = adapter.appending(path: "Training/Checkpoints/\(job.id.uuidString)-30.safetensors")
        let stale = adapter.appending(path: "Training/Checkpoints/\(UUID().uuidString)-90.safetensors")
        let staged = adapter.appending(path: "Training/publish-\(UUID().uuidString).safetensors")
        for file in [resume, next, superseded, stale, staged] { try fill(file, 5_000) }
        let halfDeleted = places.recordings.appending(path: ".deleting-\(UUID().uuidString)", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: halfDeleted, withIntermediateDirectories: true)
        try fill(halfDeleted.appending(path: ".Kitchen.partial-1234abcd.m4a"), 1_000)
        // A save a crash interrupted, outside Generated, and one still under way.
        let interrupted = places.mixes.appending(path: "\(UUID().uuidString)/.Lane.partial-1234abcd.caf")
        let saving = places.recordings.appending(path: "\(UUID().uuidString)/Audio/.Take.partial-5678abcd.m4a")
        try fill(interrupted, 2_000)
        try fill(saving, 2_000)
        try use(interrupted, at: .now.addingTimeInterval(-120))

        let found = Set(places.leftovers().map(\.url.lastPathComponent))
        XCTAssertEqual(found, [superseded.lastPathComponent, stale.lastPathComponent, staged.lastPathComponent,
                               halfDeleted.lastPathComponent, interrupted.lastPathComponent])
        XCTAssertFalse(found.contains(version.lastPathComponent), "Saved sound versions are never leftovers")
        XCTAssertFalse(found.contains(resume.lastPathComponent), "A paused run keeps the checkpoint it resumes from")
        XCTAssertFalse(found.contains(next.lastPathComponent), "and the one a running job is about to commit")
        XCTAssertFalse(found.contains(saving.lastPathComponent), "A save from the last minute may still be under way")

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

        let stale = places.temporary.appending(path: "\(TemporaryWork.prefix)99999999.1-x-\(UUID().uuidString)", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: stale, withIntermediateDirectories: true)
        let leftovers = await center.findLeftovers()
        XCTAssertEqual(leftovers.map(\.url.lastPathComponent), [stale.lastPathComponent])
        await center.remove(leftovers)
        XCTAssertFalse(FileManager.default.fileExists(atPath: stale.path))
        XCTAssertNotNil(center.report)

        let own = AppCaches.own(in: places.caches, named: places.cacheName)
        try fill(own.appending(path: "entry"), 50_000)
        try fill(places.caches.appending(path: "coreai-cache/26B131/\(places.cacheName)/\(UUID().uuidString)/model.aimodelx/main.odix"), 50_000)
        let unrelated = places.caches.appending(path: "com.apple.SomethingElse/cache")
        try fill(unrelated, 50_000)
        await center.measureClearable()
        XCTAssertEqual(Double(center.clearableBytes), 100_000, accuracy: 16_384, "The confirmation shows what Clear caches frees")
        await center.clearCaches()
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: own.path), [])
        XCTAssertTrue(AppCaches.compiledModels(in: places.caches, named: places.cacheName)
            .allSatisfy { (try? FileManager.default.contentsOfDirectory(atPath: $0.path))?.isEmpty == true })
        XCTAssertTrue(FileManager.default.fileExists(atPath: unrelated.path), "Nothing else in Caches is touched")
        XCTAssertEqual(center.bytes(.caches), 0)
        XCTAssertEqual(center.clearableBytes, 0)
    }

    @MainActor
    func testRemovalLooksAgainAndSkipsWhatIsNoLongerALeftover() async throws {
        let places = try locations()
        let center = StorageCenter(locations: places, defaults: defaults)
        defer { StoragePreferences.use(.standard) }
        let training = places.sounds.appending(path: "\(UUID().uuidString)/Adapter/Training", directoryHint: .isDirectory)
        let job = SoundTrainingWorkspace.Job(id: UUID(), recipe: "r", totalSteps: 100, seed: 1, completedSteps: 20)
        let checkpoint = training.appending(path: "Checkpoints/\(job.id.uuidString)-20.safetensors")
        try fill(checkpoint, 5_000)
        let listed = await center.findLeftovers()
        XCTAssertEqual(listed.map(\.url.lastPathComponent), [checkpoint.lastPathComponent], "Without its marker the checkpoint looks unneeded")

        // The run commits its marker while the list is on screen.
        try JSONEncoder().encode(job).write(to: training.appending(path: "job.json"))
        await center.remove(listed)
        XCTAssertTrue(FileManager.default.fileExists(atPath: checkpoint.path), "The run's checkpoint stays")
        XCTAssertEqual(center.report, "Removed 0 items, Zero KB freed.")
    }

    @MainActor
    func testCleanUpWaitsWhileARenderOrTrainingRuns() async throws {
        let places = try locations()
        let center = StorageCenter(locations: places, defaults: defaults)
        defer { StoragePreferences.use(.standard) }
        var running = true
        center.workInProgress = { running }
        let stale = places.temporary.appending(path: "\(TemporaryWork.prefix)99999999.1-x-\(UUID().uuidString)", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: stale, withIntermediateDirectories: true)
        let cached = AppCaches.own(in: places.caches, named: places.cacheName).appending(path: "entry")
        try fill(cached, 1_000)

        XCTAssertTrue(center.isWorkRunning)
        let leftovers = await center.findLeftovers()
        await center.remove(leftovers)
        await center.clearCaches()
        XCTAssertTrue(FileManager.default.fileExists(atPath: stale.path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: cached.path))

        running = false
        await center.remove(leftovers)
        XCTAssertFalse(FileManager.default.fileExists(atPath: stale.path))
    }

    @MainActor
    func testACancelledMeasurementStopsAndKeepsTheLastFigures() async throws {
        let places = try locations()
        try fill(places.generated.appending(path: "generated-a.m4a"), 100_000)
        let center = StorageCenter(locations: places, defaults: defaults)
        defer { StoragePreferences.use(.standard) }
        let measuring = Task { await center.measure() }
        measuring.cancel()
        await measuring.value
        XCTAssertNil(center.activity, "A cancelled measurement frees the actions")
        XCTAssertTrue(center.usage.isEmpty, "Partial figures are never shown")
        await center.measure()
        XCTAssertGreaterThan(center.bytes(.takes), 0)
    }

    func testADebugSessionNeverSweepsTheMusiciansTakes() {
        let musicians = URL(fileURLWithPath: "/Users/someone/Library/Application Support/Cantis/Generated", isDirectory: true)
        let demo = URL(fileURLWithPath: "/tmp/Cantis-Demo-Takes-1", isDirectory: true)
        let empty = URL(fileURLWithPath: "/tmp/Cantis-Audit-Storage-1/Generated", isDirectory: true)
        XCTAssertEqual(CantisApp.sessionTakes(demoTakes: demo, musiciansTakes: musicians) { empty }, demo,
                       "A session with temporary demo takes measures and sweeps those")
        XCTAssertEqual(CantisApp.sessionTakes(demoTakes: musicians, musiciansTakes: musicians) { empty }, empty,
                       "When the demo would write to the real Generated folder, Storage looks at an empty one instead")
        XCTAssertEqual(CantisApp.sessionTakes(demoTakes: musicians.appending(path: "."), musiciansTakes: musicians) { empty }, empty)
    }
}

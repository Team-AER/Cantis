import AVFAudio
import XCTest
@testable import Cantis

final class MixSessionStoreTests: XCTestCase {
    private var folder: URL!
    private var store: MixSessionStore!

    override func setUpWithError() throws {
        folder = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: false)
        store = MixSessionStore(root: folder.appending(path: "Mixes"))
    }

    override func tearDownWithError() throws {
        try FileManager.default.removeItem(at: folder)
    }

    private func fixture(_ name: String, channels: Int, rate: Double = 48_000,
                         duration: Double = 1, sample: (Int, Int) -> Float) throws -> URL {
        let url = folder.appending(path: name + ".caf")
        let layout = try XCTUnwrap(AVAudioChannelLayout(layoutTag: kAudioChannelLayoutTag_DiscreteInOrder | UInt32(channels)))
        let format = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: rate, interleaved: false, channelLayout: layout)
        var settings = format.settings
        settings[AVLinearPCMIsNonInterleaved] = false
        let file = try AVAudioFile(forWriting: url, settings: settings)
        let count = Int(rate * duration)
        let buffer = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(count)))
        buffer.frameLength = buffer.frameCapacity
        let samples = try XCTUnwrap(buffer.floatChannelData)
        for c in 0..<channels {
            for i in 0..<count { samples[c][i] = sample(c, i) }
        }
        try file.write(from: buffer)
        return url
    }

    private func samples(_ fileURL: URL) throws -> [[Float]] {
        let file = try AVAudioFile(forReading: fileURL, commonFormat: .pcmFormatFloat32, interleaved: false)
        XCTAssertEqual(file.processingFormat.sampleRate, 48_000)
        XCTAssertEqual(file.processingFormat.channelCount, 2)
        XCTAssertEqual(file.fileFormat.streamDescription.pointee.mBitsPerChannel, 24)
        let buffer = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: AVAudioFrameCount(file.length)))
        try file.read(into: buffer)
        let samples = try XCTUnwrap(buffer.floatChannelData)
        return (0..<2).map { Array(UnsafeBufferPointer(start: samples[$0], count: Int(buffer.frameLength))) }
    }

    func testSplitStereoRemixesSampleAccuratelyWithTrimOffsetPanAndGain() throws {
        let source = try fixture("Stereo", channels: 2) { channel, i in
            Float(sin(Double(i) * (channel == 0 ? 0.12 : 0.05))) / 3
        }
        var session = MixSession(title: "Split")
        var track = try XCTUnwrap(store.importAudio(source, into: session.id).first)
        track.trimStart = 0.12
        track.trimEnd = 0.83
        track.offset = 0.05
        track.pan = -0.36
        track.gainDB = 5
        session.tracks = [track]
        let before = folder.appending(path: "Before.wav")
        try store.render(session, to: before)
        let joined = try samples(before)
        XCTAssertEqual(joined[0].count, 36_480)
        XCTAssertLessThan(joined[0][..<(2_400)].map(abs).max()!, 0.000001)
        let expectedLeft = Float(sin(Double(5_760) * 0.12) / 3 * pow(10, 0.25))
        XCTAssertEqual(joined[0][2_400], expectedLeft, accuracy: 0.000001)
        XCTAssertEqual(track.peaks.count, 192)
        session.tracks = try store.splitChannels(track)
        XCTAssertEqual(session.tracks.map(\.pan), [-1, 1])
        try store.save(session)
        try FileManager.default.removeItem(at: source)
        let reopened = try XCTUnwrap(MixSessionStore(root: folder.appending(path: "Mixes")).load())
        XCTAssertEqual(reopened, session)
        let after = folder.appending(path: "After.wav")
        try store.render(reopened, to: after)
        let separated = try samples(after)
        for c in 0..<2 {
            let difference = zip(joined[c], separated[c]).lazy.map { abs($0 - $1) }.max()!
            XCTAssertLessThan(difference, 0.000001)
        }
    }

    func testMultichannelResampleSoloAndMuteKeepIndependentChannelsAndDuration() throws {
        let source = try fixture("Four mics", channels: 4, rate: 44_100) { channel, frame in
            let signed = frame < 22_050 ? 1.0 : -1.0
            return Float(signed) * Float(channel + 1) / 8
        }
        var session = MixSession()
        session.tracks = try store.importAudio(source, into: session.id)
        XCTAssertEqual(session.tracks.count, 4)
        XCTAssertEqual(session.tracks.map(\.channelCount), [1, 1, 1, 1])
        XCTAssertEqual(Set(session.tracks.map(\.assetID)).count, 4)
        XCTAssertEqual(session.duration, 1, accuracy: 0.001)
        session.tracks[2].isSolo = true
        session.tracks[2].pan = 1
        session.tracks[2].trimStart = 0.5
        let out = folder.appending(path: "Mix.wav")
        try store.render(session, to: out)
        let solo = try samples(out)
        XCTAssertEqual(solo[0][1_000], 0, accuracy: 0.000001)
        XCTAssertEqual(solo[1][1_000], -0.375, accuracy: 0.0001)
        XCTAssertEqual(solo[1][40_000], 0, accuracy: 0.000001)
        session.tracks[2].isMuted = true
        try store.render(session, to: out)
        let muted = try samples(out)
        XCTAssertLessThan(muted[1].map(abs).max()!, 0.000001)
        XCTAssertEqual(muted[0].count, solo[0].count)
    }

    func testOverloadProtectionUsesOneGainAndFailedExportPreservesPreviousFile() throws {
        let source = try fixture("Level", channels: 2) { side, i in
            (side == 0 ? Float(0.75) : Float(0.25)) * (i < 24_000 ? 1 : -1)
        }
        var session = MixSession()
        let track = try XCTUnwrap(store.importAudio(source, into: session.id).first)
        var double = track
        double.id = UUID()
        session.tracks = [track, double]
        let out = folder.appending(path: "Loud.wav")
        let result = try store.render(session, to: out)
        XCTAssertEqual(result.attenuationDB, 20 * log10(1.5), accuracy: 0.0001)
        let mix = try samples(out)
        XCTAssertEqual(mix[0][100], 1, accuracy: 0.000001)
        XCTAssertEqual(mix[1][36_000], -1.0 / 3, accuracy: 0.000001)
        let published = try Data(contentsOf: out)
        try FileManager.default.removeItem(at: store.sourceURL(for: track, in: session.id))
        XCTAssertThrowsError(try store.render(session, to: out))
        XCTAssertEqual(try Data(contentsOf: out), published)
    }

    func testMixCheckLocatesHeadroomAndAgreesWithExport() throws {
        let file = try fixture("Peak", channels: 2, duration: 1.4) { side, frame in
            if frame == 35_040 { return side == 0 ? 0.625 : -0.625 }
            return 0.0625
        }
        var session = MixSession()
        var original = try XCTUnwrap(store.importAudio(file, into: session.id).first)
        original.trimStart = 0.125
        original.offset = 0.4
        var second = original
        second.id = UUID()
        session.tracks = [original, second]
        let check = try MixCheck.analyze(session, selectedID: original.id, near: 0, store: store)
        let headroom = try XCTUnwrap(check.headroom)
        XCTAssertEqual(headroom.position, 0.4 + 0.73 - 0.125, accuracy: 1.0 / 48_000)
        XCTAssertEqual(headroom.attenuationDB, 20 * log10(1.25), accuracy: 0.0001)
        let export = try store.render(session, to: folder.appending(path: "Checked.wav"))
        XCTAssertEqual(headroom.attenuationDB, export.attenuationDB, accuracy: 0.0001)
        let fixed = try XCTUnwrap(headroom.fix.preview(of: session))
        XCTAssertEqual(fixed.tracks.map(\.gainDB), [-3, -3])
        XCTAssertEqual(try store.render(fixed, to: folder.appending(path: "Fixed.wav")).attenuationDB, 0, accuracy: 0.0001)

        session.tracks[1].isMuted = true
        XCTAssertNil(try MixCheck.analyze(session, selectedID: nil, near: 0, store: store).headroom)
    }

    func testMixCheckRequiresSustainedAudibleMonoLoss() throws {
        let antiPhase = try fixture("Opposite stereo", channels: 2, duration: 1.2) { side, frame in
            let sample = 0.35 * Float(sin(Double(frame) * 2 * .pi * 110 / 48_000))
            return side == 0 ? sample : -sample
        }
        var session = MixSession()
        var lane = try XCTUnwrap(store.importAudio(antiPhase, into: session.id).first)
        lane.offset = 0.35
        session.tracks = [lane]
        let report = try MixCheck.analyze(session, selectedID: nil, near: 0, store: store)
        let mono = try XCTUnwrap(report.monoLoss)
        XCTAssertEqual(mono.lowerBound, 0.35, accuracy: 0.0001)
        XCTAssertEqual(mono.upperBound, 1.55, accuracy: 0.0001)
        XCTAssertEqual(report.monoFix, .reversePolarity(lane.id))
        let fixed = try XCTUnwrap(report.monoFix?.preview(of: session))
        XCTAssertNil(try MixCheck.analyze(fixed, selectedID: nil, near: 0, store: store).monoLoss)
        var split = fixed
        split.tracks = try store.splitChannels(fixed.tracks[0])
        XCTAssertNil(split.tracks[0].isPolarityInverted)
        XCTAssertEqual(split.tracks[1].isPolarityInverted, true)
        XCTAssertNil(try MixCheck.analyze(split, selectedID: nil, near: 0, store: store).monoLoss)

        session.tracks[0].pan = -1
        XCTAssertNil(try MixCheck.analyze(session, selectedID: nil, near: 0, store: store).monoLoss)
        session.tracks[0].pan = 0
        session.tracks[0].trimEnd = 0.4
        XCTAssertNil(try MixCheck.analyze(session, selectedID: nil, near: 0, store: store).monoLoss)
        session.tracks[0].trimEnd = 1.2
        session.tracks[0].gainDB = -60
        XCTAssertNil(try MixCheck.analyze(session, selectedID: nil, near: 0, store: store).monoLoss)
        session.tracks[0].isMuted = true
        XCTAssertFalse(try MixCheck.analyze(session, selectedID: nil, near: 0, store: store).hasAudibleSignal)
    }

    func testMixCheckFindsOnlyPersistentFrictionInAudibleOverlap() throws {
        var session = MixSession()
        func tone(_ frequency: Double) throws -> MixTrack {
            let file = try fixture("Tone \(frequency)", channels: 1, duration: 1.8) { _, frame in
                0.3 * Float(sin(Double(frame) * 2 * .pi * frequency / 48_000))
            }
            return try XCTUnwrap(store.importAudio(file, into: session.id).first)
        }
        let piano = try tone(440)
        var tension = try tone(466.16)
        tension.offset = 0.55
        session.tracks = [piano, tension]
        let answer = try MixCheck.analyze(session, selectedID: piano.id, near: 1, store: store)
        let tones = try XCTUnwrap(answer.tones)
        let friction = try XCTUnwrap(tones.friction)
        XCTAssertEqual(tones.accompaniment, tension.name)
        XCTAssertGreaterThanOrEqual(friction.lowerBound, 0.55)
        XCTAssertLessThanOrEqual(friction.upperBound, 1.8)
        let softer = try XCTUnwrap(tones.fix.preview(of: session))
        XCTAssertEqual(softer.tracks[0].gainDB, piano.gainDB - 3)
        XCTAssertEqual(softer.tracks[1], tension)

        session.tracks[1].isMuted = true
        XCTAssertNil(try MixCheck.analyze(session, selectedID: piano.id, near: 1, store: store).tones)
        session.tracks = [piano, tension]
        session.tracks[0].isSolo = true
        XCTAssertNil(try MixCheck.analyze(session, selectedID: piano.id, near: 1, store: store).tones)
        session.tracks = [piano, tension]
        session.tracks[1].offset = 2
        XCTAssertNil(try MixCheck.analyze(session, selectedID: piano.id, near: 1, store: store).tones)
        session.tracks = [piano, tension]
        session.tracks[1].gainDB = -24
        XCTAssertNil(try MixCheck.analyze(session, selectedID: piano.id, near: 1, store: store).tones?.friction)
        session.tracks = [piano, tension]
        session.tracks[0].pan = -1
        session.tracks[1].pan = 1
        XCTAssertNil(try MixCheck.analyze(session, selectedID: piano.id, near: 1, store: store).tones?.friction)
        session.tracks = [piano, tension]
        session.tracks[1].trimEnd = 0.2
        XCTAssertNil(try MixCheck.analyze(session, selectedID: piano.id, near: 1, store: store).tones?.friction)

        for frequency in [440.0, 660.0, 880.0] {
            session.tracks = [piano, try tone(frequency)]
            XCTAssertNil(try MixCheck.analyze(session, selectedID: piano.id, near: 1, store: store).tones?.friction)
        }
        var random: UInt32 = 1
        let noise = try fixture("Broadband", channels: 1, duration: 1.8) { _, _ in
            random = random &* 1_664_525 &+ 1_013_904_223
            return Float(Double(random) / Double(UInt32.max) - 0.5) * 0.6
        }
        session.tracks = [piano, try XCTUnwrap(store.importAudio(noise, into: session.id).first)]
        XCTAssertNil(try MixCheck.analyze(session, selectedID: piano.id, near: 1, store: store).tones?.friction)
    }

    func testStreamingCursorReflectsFaderSoloAndSeekOnNextRead() throws {
        let source = try fixture("Two notes", channels: 2) { c, i in
            Float(c + 1) * (i < 24_000 ? 0.125 : -0.125)
        }
        var session = MixSession()
        let stereo = try XCTUnwrap(store.importAudio(source, into: session.id).first)
        session.tracks = try store.splitChannels(stereo)
        let reader = try MixTimelineReader(session: session, store: store)
        let block = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: reader.format, frameCapacity: 64))
        let data = try XCTUnwrap(block.floatChannelData)
        _ = try reader.read(into: block, at: 25_000, count: 64)
        XCTAssertEqual(data[0][0], -0.125, accuracy: 0.00001)
        XCTAssertEqual(data[1][0], -0.25, accuracy: 0.00001)

        session.tracks[1].isSolo = true
        session.tracks[1].pan = -1
        session.tracks[1].gainDB = -6.0206
        try reader.update(session)
        _ = try reader.read(into: block, at: 2_000, count: 64)
        XCTAssertEqual(data[0][0], 0.125, accuracy: 0.00001)
        XCTAssertEqual(data[1][0], 0, accuracy: 0.00001)

        session.tracks[1].isMuted = true
        try reader.update(session)
        _ = try reader.read(into: block, at: 2_064, count: 64)
        XCTAssertEqual(data[0][0], 0)
    }

    func testStemInputPreservesSelectedMonoAtUnityAndPositionedTrim() throws {
        let source = try fixture("Four channels", channels: 4) { c, i in
            Float(c + 1) * (i < 24_000 ? 0.125 : -0.125)
        }
        var session = MixSession()
        var lane = try store.importAudio(source, into: session.id)[3]
        lane.trimStart = 0.5
        lane.trimEnd = 0.8
        lane.offset = 2.7
        lane.pan = 1
        lane.gainDB = -6.0206
        lane.isMuted = true
        let sourceWAV = folder.appending(path: "Stem input.wav")
        try store.renderClip(lane, in: session.id, to: sourceWAV)
        let file = try AVAudioFile(forReading: sourceWAV)
        XCTAssertEqual(file.processingFormat.channelCount, 1)
        XCTAssertEqual(file.length, 14_400)
        let buffer = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: 32))
        try file.read(into: buffer)
        XCTAssertEqual(buffer.floatChannelData![0][0], -0.5, accuracy: 0.000001)
        var rebuilt = try XCTUnwrap(store.importAudio(sourceWAV, into: session.id).first)
        rebuilt.pan = lane.pan
        rebuilt.gainDB = lane.gainDB
        rebuilt.offset = lane.offset
        session.tracks = [rebuilt]
        let output = folder.appending(path: "Rebuilt.wav")
        try store.render(session, to: output)
        let bounced = try samples(output)
        XCTAssertEqual(bounced[0][129_605], 0, accuracy: 0.000001)
        XCTAssertEqual(bounced[1][129_605], -0.25, accuracy: 0.000001)
    }

    func testProjectsRemainRecoverableAndOnlyUnreferencedAssetsAreReclaimedOnReopen() throws {
        let source = try fixture("Notes", channels: 1, duration: 0.1) { _, _ in 0.5 }
        var first = MixSession(title: "First")
        first.tracks = try store.importAudio(source, into: first.id)
        let retained = store.sourceURL(for: first.tracks[0], in: first.id)
        let unused = try XCTUnwrap(store.importAudio(source, into: first.id).first)
        let orphan = store.sourceURL(for: unused, in: first.id)
        try store.save(first)
        let second = MixSession(title: "Second")
        try store.save(second)
        let root = folder.appending(path: "Mixes")
        do {
            let secondWindow = MixSessionStore(root: root)
            XCTAssertEqual(try secondWindow.load()?.id, second.id)
            XCTAssertEqual(try secondWindow.load(first.id), first)
            XCTAssertEqual(Set(try secondWindow.sessions().map(\.id)), [first.id, second.id])
            XCTAssertTrue(FileManager.default.fileExists(atPath: orphan.path))
        }
        store = nil
        store = MixSessionStore(root: root)
        XCTAssertTrue(FileManager.default.fileExists(atPath: retained.path))
        XCTAssertFalse(FileManager.default.fileExists(atPath: orphan.path))
    }
}

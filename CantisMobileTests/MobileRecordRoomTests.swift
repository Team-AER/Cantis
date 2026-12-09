import XCTest
@testable import CantisMobile

/// The Record room's shared pieces on iPhone and iPad: a take's link to its recording and "Follow the recording".
final class MobileRecordRoomTests: XCTestCase {
    private func take(from recording: MobilePersonalRecording?, mode: GenerationMode = .cover,
                      status: RenderMeasurement.Status = .complete) -> RenderMeasurement {
        var run = RenderMeasurement(id: UUID(), started: .now, preset: .short, prompt: "Warm lo-fi band", lyrics: "", seed: 7,
                                    profile: .sft, steps: 60, guidanceScale: 15, decoderCompute: .gpu, pairedGuidance: true)
        var composition = MobileComposition()
        composition.mode = mode
        if let recording {
            composition.source = MobileAudioInput(recording: recording, url: URL(fileURLWithPath: "/tmp/part.caf"), duration: 21)
        }
        run.composition = composition
        run.status = status
        return run
    }

    func testTakesAreFoundByTheirRecording() {
        let hum = MobilePersonalRecording(id: UUID(), originalName: "Kitchen hum.wav", createdAt: .now, duration: 24)
        let riff = MobilePersonalRecording(id: UUID(), originalName: "Riff.wav", createdAt: .now, duration: 48)
        let history = [take(from: hum), take(from: riff), take(from: hum), take(from: hum, status: .failed),
                       take(from: hum, mode: .text2music), take(from: nil)]
        XCTAssertEqual(RenderMeasurement.takes(from: hum.id, in: history).map(\.id), [history[0].id, history[2].id])
        XCTAssertEqual(RenderMeasurement.takeCounts(in: history), [hum.id: 2, riff.id: 1])
        XCTAssertEqual(history[0].composition?.source?.duration, 21, "A cut part keeps its own length.")
        XCTAssertEqual(history[0].composition?.source?.name, "Kitchen hum.wav")
    }

    func testOlderInputsAndDraftsDecodeWithoutTheNewFields() throws {
        let recording = MobilePersonalRecording(id: UUID(), originalName: "Hum.wav", createdAt: .now, duration: 9)
        var draft = MobileComposition()
        draft.source = MobileAudioInput(recording: recording, url: URL(fileURLWithPath: "/tmp/Hum.wav"))
        draft.coverFollow = .loosely
        let data = try JSONEncoder().encode(draft)
        let decoded = try JSONDecoder().decode(MobileComposition.self, from: data)
        XCTAssertEqual(decoded.coverFollow, .loosely)
        XCTAssertEqual(decoded.source?.recordingID, recording.id)

        var fields = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        fields.removeValue(forKey: "coverFollow")
        var source = try XCTUnwrap(fields["source"] as? [String: Any])
        source.removeValue(forKey: "recordingID")
        fields["source"] = source
        let older = try JSONDecoder().decode(MobileComposition.self, from: JSONSerialization.data(withJSONObject: fields))
        XCTAssertEqual(older.coverFollow, .closely)
        XCTAssertNil(older.source?.recordingID)
        XCTAssertEqual(older.source?.name, "Hum.wav")
    }

    func testFollowSetsTheCoverStrengthOnlyForCovers() {
        var draft = MobileComposition()
        draft.prompt = "Warm lo-fi band"
        draft.coverFollow = .somewhat
        XCTAssertEqual(draft.request(seed: 1).coverStrength, 1, "Words alone have no clip to follow.")
        draft.mode = .cover
        XCTAssertEqual(draft.request(seed: 1).coverStrength, 0.6)
        draft.coverFollow = .closely
        XCTAssertEqual(draft.request(seed: 1).coverStrength, 1)
    }
}

import SwiftUI

/// The moment a finished run's version reaches the shelf.
///
/// 1. `pressing` (about 1.9 s): the panel's record spins down, slides home and the sleeve prints,
///    as a finished render does in Compose. The new row is held back.
/// 2. `slot` (0.3 s): the row opens at the top of the shelf with an empty, dashed sleeve slot.
/// 3. `flight` (spring, 0.6 s): a copy of the sleeve lifts off the press and settles into the slot.
/// 4. `landed` (1.4 s): the row is lit, the Active mark moves to it and VoiceOver hears the news.
///
/// With Reduce Motion the row fades in after the print and nothing travels.
@MainActor @Observable
final class SoundShelfArrival {
    enum Stage { case pressing, slot, flight, landed }

    /// The coordinate space shared by the training panel, the shelf and the flight.
    nonisolated static let space = "sound-detail"

    private(set) var stage: Stage?
    private(set) var version: SoundVersion?
    private(set) var projectID: UUID?
    /// The active version before the run, shown as active until the new one lands.
    private(set) var previousActiveID: UUID?
    /// The pressing's jacket, and the arriving row's sleeve slot, in `space`.
    var source: CGRect = .zero
    var destination: CGRect = .zero
    var flight = 0.0
    /// The last version greeted, so returning to the page doesn't greet it again.
    private var greeted: UUID?
    private var run = 0
    private var choreography: Task<Void, Never>?

    static let jacketRotation = -6.0

    func hides(_ id: UUID) -> Bool { version?.id == id && stage == .pressing }
    func awaitsSleeve(_ id: UUID) -> Bool { version?.id == id && (stage == .slot || stage == .flight) }
    func isFresh(_ id: UUID) -> Bool { version?.id == id && stage == .landed }
    func isArriving(_ id: UUID) -> Bool { version?.id == id && stage != nil }

    /// The version the panel shows as just pressed, from the run's finish until it lands.
    func pressed(in projectID: UUID, latest: SoundTrainingService.Pressing?) -> SoundVersion? {
        if let version, stage != nil, self.projectID == projectID { return version }
        guard let latest, latest.projectID == projectID, latest.version.id != greeted else { return nil }
        return latest.version
    }

    func activeID(in project: SoundProject) -> UUID? {
        guard project.id == projectID, let stage, stage != .landed else { return project.activeVersion?.id }
        return previousActiveID
    }

    /// The active version for `model`: until a new pressing for that model lands, the one it replaces.
    func activeID(in project: SoundProject, model: DiTVariant) -> UUID? {
        guard project.id == projectID, let stage, stage != .landed, version?.knownModel == model else {
            return project.activeVersion(for: model)?.id
        }
        return previousActiveID
    }

    /// Mark a pressing as seen without the moment, when its page wasn't on screen.
    func acknowledge(_ pressing: SoundTrainingService.Pressing?) {
        guard stage == nil, let pressing else { return }
        greeted = pressing.version.id
    }

    /// Start the moment. The new row is held back from this call on, so a library reload that brings
    /// the version in can't show it before its sleeve is pressed.
    func greet(_ pressing: SoundTrainingService.Pressing, previousActiveID: UUID?, reduceMotion: Bool) {
        run &+= 1
        let token = run
        greeted = pressing.version.id
        version = pressing.version
        projectID = pressing.projectID
        self.previousActiveID = previousActiveID
        flight = 0
        stage = .pressing
        choreography?.cancel()
        choreography = Task { await play(pressing.version, token: token, reduceMotion: reduceMotion) }
    }

    private func play(_ version: SoundVersion, token: Int, reduceMotion: Bool) async {
        func wait(_ seconds: Double) async -> Bool {
            try? await Task.sleep(for: .seconds(seconds))
            return token == run && !Task.isCancelled
        }
        if reduceMotion {
            // StudioPressing fades its print in over 0.3 s with Reduce Motion.
            guard await wait(0.4) else { return }
            withAnimation(StudioMotion.reduced) { stage = .landed }
            announce(version)
            guard await wait(1.8) else { return }
            withAnimation(StudioMotion.settle) { finish() }
            return
        }
        // Spin-down 0.6 s, the record's 0.5 s spring home, then the 0.7 s print.
        guard await wait(1.9) else { return }
        withAnimation(StudioMotion.layout) { stage = .slot }
        guard await wait(0.34) else { return }
        stage = .flight
        // Commit the sleeve over the press before it moves, or it would appear already landed.
        guard await wait(0.024) else { return }
        withAnimation(StudioMotion.travel) { flight = 1 }
        // Land once the spring has settled, so the swap to the row's own sleeve can't be seen.
        guard await wait(0.75) else { return }
        withAnimation(StudioMotion.select) { stage = .landed }
        announce(version)
        // Hold the landed shelf and the panel's "pressed" line long enough to read.
        guard await wait(1.8) else { return }
        withAnimation(StudioMotion.settle) { finish() }
    }

    /// Leave the moment at once, as when the musician leaves the sound.
    func cancel() {
        run &+= 1
        choreography?.cancel()
        choreography = nil
        finish()
    }

    private func finish() {
        stage = nil
        version = nil
        projectID = nil
        previousActiveID = nil
        flight = 0
    }

    private func announce(_ version: SoundVersion) {
        AccessibilityNotification.Announcement("\(version.name) is pressed. It is now the active version for \(version.knownModel?.plainName ?? "its model").").post()
    }
}

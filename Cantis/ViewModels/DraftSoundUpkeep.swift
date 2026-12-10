import Foundation

extension NativeInferenceEngine {
    /// What stops a render with the draft's sound on the current model, checked live: the engine's own reason, or a
    /// version file that isn't on this Mac. Compose and Record refuse to generate while this is set.
    var draftSoundBlocker: SoundAdapterError? {
        if let issue = draftSoundIssue { return issue }
        guard let sound = draftSound, let version = sound.version(for: currentVariant) else { return nil }
        if !FileManager.default.fileExists(atPath: version.url.path) {
            return .unavailable(sound: sound.name, version: version.name)
        }
        return nil
    }

    /// What the draft card shows: the blocker, or the last load's complaint about the version this model uses. The
    /// complaint never blocks a render: the file may have been replaced since, and the next render checks it again.
    var draftSoundProblem: SoundAdapterError? {
        if let blocker = draftSoundBlocker { return blocker }
        guard let sound = draftSound, let version = sound.version(for: currentVariant),
              let error = lastSoundError, error.names(sound: sound.name, version: version.name) else { return nil }
        return error
    }
}

extension SoundAdapterError {
    /// Whether this error is about that version of that sound.
    func names(sound: String, version: String) -> Bool {
        switch self {
        case let .unavailable(s, v), let .damaged(s, v): s == sound && v == version
        case let .wrongModel(s, v, _, _), let .differentBase(s, v, _): s == sound && v == version
        case .notTuned, .customModel: false
        }
    }
}

/// Keeps the sound in Compose's and Record's draft in step with the library, which other devices change too: a sound
/// deleted elsewhere leaves the draft, a changed list of versions or active versions is picked up, and a version
/// whose file has changed since a failed load is checked afresh.
@MainActor
enum DraftSoundUpkeep {
    enum Outcome: Equatable {
        case unchanged
        case reselected
        /// The sound left the draft, with the sentence that says why.
        case removed(String)
    }

    static func refresh(engine: NativeInferenceEngine, store: SoundLibraryStore) async -> Outcome {
        guard let sound = engine.draftSound, engine.canBeginModelOperation else { return .unchanged }
        let folder = store.directory(sound.id)
        guard FileManager.default.fileExists(atPath: folder.path) else {
            return remove(sound, from: engine, saying: "“\(sound.name)” was deleted, so this draft no longer uses it.")
        }
        // A sound that can't be read right now (mid-sync, say) stays as it is until the next change.
        guard let project = try? await store.project(sound.id), engine.draftSound?.id == sound.id else { return .unchanged }
        guard !project.versions.isEmpty else {
            return remove(sound, from: engine, saying: "“\(project.name)” has no versions left, so this draft no longer uses it.")
        }
        let next = SoundSelection(project: project, chosen: sound.chosenVersionID) { store.versionURL($0, in: project.id) }
        // The same selection again also clears a load error about a file that has been replaced since.
        let used = sound.version(for: engine.currentVariant)
        let stale = used.flatMap { version in engine.lastSoundError.map { $0.names(sound: sound.name, version: version.name) } } ?? false
        guard next != sound || stale else { return .unchanged }
        do {
            try engine.selectSound(next)
            return .reselected
        } catch {
            return .unchanged
        }
    }

    private static func remove(_ sound: SoundSelection, from engine: NativeInferenceEngine, saying reason: String) -> Outcome {
        guard (try? engine.selectSound(nil)) != nil else { return .unchanged }
        return .removed(reason)
    }
}

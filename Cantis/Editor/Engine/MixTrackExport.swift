import Foundation

extension MixSessionStore {
    /// All files start at timeline zero. Mono stays mono and linked stereo stays stereo.
    /// The saved tracks contain the edited signal before mute, solo, pan or fader processing.
    func exportTracks(_ mix: MixSession, into directory: URL) throws -> URL {
        try Self.validate(mix)
        let scoped = directory.startAccessingSecurityScopedResource()
        defer { if scoped { directory.stopAccessingSecurityScopedResource() } }
        let manager = FileManager.default
        let staging = directory.appending(path: ".cantis-\(UUID().uuidString)", directoryHint: .isDirectory)
        try manager.createDirectory(at: staging, withIntermediateDirectories: false)
        defer { try? manager.removeItem(at: staging) }
        let length = mix.tracks.map {
            Self.frame($0.offset) + Self.frame($0.trimEnd) - Self.frame($0.trimStart)
        }.max() ?? 0
        for (index, track) in mix.tracks.enumerated() {
            try Task.checkCancellation()
            let prefix = String(format: "%02d", index + 1)
            let name = prefix + " " + Self.exportName(track.name) + ".wav"
            try renderClip(track, in: mix.id, to: staging.appending(path: name), timelineLength: length)
        }
        let base = Self.exportName(mix.title) + " - tracks"
        var number = 1
        while true {
            try Task.checkCancellation()
            let destination = directory.appending(path: number == 1 ? base : "\(base) (\(number))", directoryHint: .isDirectory)
            do {
                try manager.moveItem(at: staging, to: destination)
                return destination
            } catch let error as CocoaError where error.code == .fileWriteFileExists {
                number += 1
            }
        }
    }

    static func exportName(_ name: String) -> String {
        let forbidden = CharacterSet.controlCharacters.union(CharacterSet(charactersIn: "/:"))
        let words = name.components(separatedBy: forbidden).joined(separator: " ")
            .split(whereSeparator: \.isWhitespace).joined(separator: " ")
        var result = ""
        for character in words {
            guard result.utf8.count + String(character).utf8.count <= 160 else { break }
            result.append(character)
        }
        result = result.trimmingCharacters(in: CharacterSet(charactersIn: ". "))
        return result.isEmpty ? "Untitled" : result
    }
}

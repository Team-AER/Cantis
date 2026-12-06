import Foundation
import SwiftData

@MainActor
final class PresetService {
    private let context: ModelContext

    init(context: ModelContext) {
        self.context = context
    }

    /// Earlier builds copied the bundled starters into the store, which froze them there: the shelves showed the
    /// stored copies ahead of the bundle. The shelves now read the starters from the bundle
    /// (`StudioStarterPreset.bundled`), so the copies of the retired starters go. The Mac cannot save or edit a
    /// preset, so a stored row with a retired starter's name and brief can only be one of those copies.
    func retireSeededStarters() throws {
        let stored = try context.fetch(FetchDescriptor<Preset>())
        let copies = stored.filter { Self.retiredStarters[$0.name] == $0.prompt }
        guard !copies.isEmpty else { return }
        for copy in copies { context.delete(copy) }
        try context.save()
    }

    /// The starters earlier builds seeded, by name, with their briefs.
    static let retiredStarters = [
        "Cinematic Lift": "cinematic orchestral build with deep percussion and hopeful climax",
        "Late Night Lofi": "lofi beat with dusty drums, soft keys, and tape wobble",
        "Neon Drive": "synthwave track with pulsing bass arpeggios and gated snare",
    ]

    func fetchAll() throws -> [Preset] {
        try context.fetch(
            FetchDescriptor<Preset>(
                sortBy: [SortDescriptor(\Preset.updatedAt, order: .reverse)]
            )
        )
    }

    func save(_ preset: Preset) throws {
        preset.updatedAt = .now
        if preset.modelContext == nil {
            context.insert(preset)
        }
        try context.save()
    }

    func delete(_ preset: Preset) throws {
        context.delete(preset)
        try context.save()
    }
}

import SwiftUI

/// A brief that can be written into the draft from a printed jacket. Saved
/// presets and the bundled starters share this value so the Compose shelf and
/// the empty libraries draw the same sleeves.
struct StudioStarterPreset: Identifiable, Equatable {
    let id: String
    let name: String
    let summary: String
    let prompt: String
    let lyricTemplate: String
    let tags: [String]
    let duration: TimeInterval
    let variance: Double

    init(_ preset: Preset) {
        id = preset.id.uuidString
        name = preset.name
        summary = preset.summary
        prompt = preset.prompt
        lyricTemplate = preset.lyricTemplate
        tags = preset.tags
        duration = preset.duration
        variance = preset.variance
    }

    /// The jackets bundled with the app, in the order the studio shows them.
    static let bundled: [Self] = {
        #if SWIFT_PACKAGE
        let bundle = Bundle.module
        #else
        let bundle = Bundle.main
        #endif
        guard let url = bundle.url(forResource: "starter_presets", withExtension: "json", subdirectory: "Presets")
                ?? bundle.url(forResource: "starter_presets", withExtension: "json"),
              let data = try? Data(contentsOf: url),
              let seeds = try? JSONDecoder().decode([Seed].self, from: data) else { return [] }
        return seeds.reversed().map(Self.init)
    }()

    private struct Seed: Decodable {
        let name, summary, prompt, lyricTemplate: String
        let tags: [String]
        let duration: TimeInterval
        let variance: Double
    }

    private init(_ seed: Seed) {
        id = "starter." + seed.name
        name = seed.name
        summary = seed.summary
        prompt = seed.prompt
        lyricTemplate = seed.lyricTemplate
        tags = seed.tags
        duration = seed.duration
        variance = seed.variance
    }

    /// Stored presets first, topped up with the bundled starters so every shelf
    /// shows every starter, up to its limit. Compose and the empty libraries share this.
    static func shelf(from stored: [Preset], limit: Int) -> [Self] {
        var items = stored.prefix(limit).map(Self.init)
        let names = Set(items.map(\.name))
        for starter in bundled where items.count < min(max(3, bundled.count), limit) && !names.contains(starter.name) {
            items.append(starter)
        }
        return items
    }

    var styles: String { tags.prefix(2).map(\.capitalized).joined(separator: " · ") }
    var length: String { Duration.seconds(duration).formatted(.time(pattern: .minuteSecond)) }

    /// A brief that is still typing in counts as written.
    @MainActor
    func matches(_ draft: GenerationViewModel) -> Bool {
        (draft.typingBrief ?? draft.prompt) == prompt && draft.lyrics == lyricTemplate && draft.tags == tags
            && draft.duration == duration
    }

    @MainActor
    func apply(to draft: GenerationViewModel) {
        draft.prompt = prompt
        draft.lyrics = lyricTemplate
        draft.tags = tags
        draft.duration = duration
        draft.variance = variance
    }
}

/// A full-size printed jacket with its name underneath. Ghost jackets sit at
/// low ink in empty libraries and lift to full ink under the pointer.
struct StudioPresetJacket: View {
    let preset: StudioStarterPreset
    var selected = false
    /// Pressed in while its brief types into the draft.
    var pressed = false
    var ghost = false
    var hint = "Write this brief into your draft."
    let apply: () -> Void

    @State private var hovered = false
    #if DEBUG
    @Environment(\.studioDemoKey) private var demoKey
    #endif
    @Environment(\.studioDemoHovered) private var demoHovered
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        Button(action: apply) {
            VStack(alignment: .leading, spacing: 9) {
                RecordSleeve(name: preset.name, tags: preset.tags, lifted: hovered || selected)
                    .scaleEffect(pressed ? 0.98 : 1)
                    .opacity(ghost && !hovered ? 0.42 : 1)
                VStack(alignment: .leading, spacing: 3) {
                    HStack(spacing: 5) {
                        Text(preset.name).font(.headline).lineLimit(1)
                        if selected {
                            Image(systemName: "checkmark")
                                .font(.caption.weight(.bold))
                                .foregroundStyle(StudioPalette.ink)
                                .accessibilityHidden(true)
                        }
                    }
                    // Styles may truncate; the length never does.
                    HStack(spacing: 6) {
                        if !preset.styles.isEmpty {
                            Text(preset.styles).lineLimit(1).truncationMode(.tail)
                        }
                        Text(preset.length).monospacedDigit().fixedSize().layoutPriority(1)
                    }
                    .font(.caption)
                    .foregroundStyle(.secondary)
                }
                .opacity(ghost && !hovered ? 0.7 : 1)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .contentShape(.rect)
        }
        .buttonStyle(.plain)
        .onHover { hovered = $0 }
        #if DEBUG
        .onChange(of: hovered) { _, now in DemoMouse.noteHover(demoKey, now) }
        #endif
        .onAppear { if demoHovered { hovered = true } }
        .animation(reduceMotion ? nil : StudioMotion.hover, value: hovered)
        .animation(reduceMotion ? nil : StudioMotion.hover, value: selected)
        .animation(reduceMotion ? nil : StudioMotion.tapBounce, value: pressed)
        .help(preset.summary)
        .accessibilityLabel(preset.name)
        .accessibilityValue("\(preset.summary), \(Int(preset.duration)) seconds")
        .accessibilityAddTraits(selected ? .isSelected : [])
        .accessibilityHint(hint)
    }
}

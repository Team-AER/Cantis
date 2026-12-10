import SwiftUI

/// Rename a version, keep a note about it, and in Advanced read how it was trained.
struct SoundVersionEditSheet: View {
    enum Focus: Hashable { case name, note, details }

    let soundName: String
    let version: SoundVersion
    let parentName: String?
    let focus: Focus
    let editable: Bool
    let save: (_ name: String, _ note: String) async throws -> Void

    @Environment(SettingsViewModel.self) private var settings
    @Environment(\.dismiss) private var dismiss
    @State private var name: String
    @State private var note: String
    @State private var saving = false
    @State private var error: String?
    @FocusState private var focused: Focus?

    init(soundName: String, version: SoundVersion, parentName: String?, focus: Focus, editable: Bool,
         save: @escaping (String, String) async throws -> Void) {
        self.soundName = soundName
        self.version = version
        self.parentName = parentName
        self.focus = focus
        self.editable = editable
        self.save = save
        _name = State(initialValue: version.name)
        _note = State(initialValue: version.note)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            HStack(spacing: 14) {
                SoundVersionSleeve(soundName: soundName, number: version.number).frame(height: 54)
                VStack(alignment: .leading, spacing: 3) {
                    Text(version.name).font(.title2).lineLimit(2)
                    Text("\(soundName) · \(version.knownModel.map { "tuned for \($0.plainName)" } ?? "for a model this version of Cantis doesn’t know") · pressed \(version.createdAt.formatted(date: .abbreviated, time: .shortened))")
                        .font(.caption).foregroundStyle(.secondary)
                }
            }
            VStack(alignment: .leading, spacing: 6) {
                Text("Name").font(.headline)
                TextField("Version name", text: $name, prompt: Text(SoundVersion.defaultName(version.number)))
                    .textFieldStyle(.roundedBorder).focused($focused, equals: .name)
                    .accessibilityLabel("Version name")
                    .accessibilityHint("Leave empty to use \(SoundVersion.defaultName(version.number))")
            }
            if settings.advancedStudio || focus == .note || !version.note.isEmpty {
                VStack(alignment: .leading, spacing: 6) {
                    Text("Note").font(.headline)
                    TextField("Note", text: $note, prompt: Text("What this version is good for"), axis: .vertical)
                        .lineLimit(2...5).textFieldStyle(.roundedBorder).focused($focused, equals: .note)
                        .accessibilityLabel("Version note")
                }
            }
            if settings.advancedStudio { details }
            if let error { Text(error).foregroundStyle(StudioPalette.pink).font(.callout).textSelection(.enabled) }
            HStack {
                Spacer()
                Button("Cancel") { dismiss() }.keyboardShortcut(.cancelAction)
                Button("Save") {
                    saving = true
                    Task {
                        do { try await save(name, note) } catch { self.error = error.localizedDescription }
                        saving = false
                    }
                }
                .keyboardShortcut(.defaultAction)
                // An empty name returns the version to its default name.
                .disabled(!editable)
            }
        }
        .padding(24).frame(width: 470).disabled(saving)
        .interactiveDismissDisabled(saving)
        .onAppear { focused = focus == .details ? nil : focus }
    }

    @ViewBuilder private var details: some View {
        Divider()
        Grid(alignment: .leading, horizontalSpacing: 14, verticalSpacing: 6) {
            row("Model", version.knownModel?.plainName ?? "Unknown to this version of Cantis (\(version.modelName))")
            row("Updates", version.steps > 0 ? version.steps.formatted() : "Not recorded")
            row("Learning rate", "\(SoundTrainingRecipe.rateName(version.learningRate)) · \(SoundTrainingRecipe.rateText(version.learningRate))")
            row("Adapter", "Rank \(version.rank) · alpha \(version.alpha.formatted())")
            if let parentName { row("Continued from", parentName) }
            if version.origin != .trained { row("Origin", version.origin == .imported ? "Imported from a file" : "Saved before versions") }
            if let loss = version.finalLoss {
                GridRow {
                    Text("Final loss").foregroundStyle(.secondary)
                    HStack(spacing: 10) {
                        Text(loss, format: .number.precision(.fractionLength(4))).monospacedDigit()
                        if version.lossCurve.count > 1 { LossSparkline(values: version.lossCurve).frame(width: 140, height: 28) }
                    }
                }
                GridRow {
                    Color.clear.gridCellUnsizedAxes([.horizontal, .vertical])
                    Text(LossSparkline.help).font(.caption).foregroundStyle(.secondary)
                }
            }
        }
        .font(.callout)
        if !version.clips.isEmpty {
            VStack(alignment: .leading, spacing: 6) {
                Text("Trained on").font(.headline)
                ForEach(version.clips, id: \.id) { clip in
                    VStack(alignment: .leading, spacing: 1) {
                        Text(clip.name).font(.callout.weight(.medium)).lineLimit(1).truncationMode(.middle)
                        Text(clip.caption.isEmpty ? "No description" : clip.caption)
                            .font(.caption).foregroundStyle(.secondary).lineLimit(2)
                    }
                    .accessibilityElement(children: .combine)
                }
            }
        }
    }

    private func row(_ label: String, _ value: String) -> some View {
        GridRow {
            Text(label).foregroundStyle(.secondary)
            Text(value).textSelection(.enabled)
        }
    }
}

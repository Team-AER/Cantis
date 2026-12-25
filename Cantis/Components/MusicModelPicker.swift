import SwiftUI

extension DiTVariant {
    static let studioChoices = studioChoices(memory: AppConstants.physicalMemoryBytes)

    static func studioChoices(memory: UInt64) -> [Self] {
        [.flash, .sft, .turbo, .xlTurbo, .base].filter { $0.supportsMemory(memory) }
    }
}

struct MusicModelPicker: View {
    /// Settings draws its own label column, so it hides the inline label.
    var showsLabel = true
    @Environment(SettingsViewModel.self) private var settings
    @Environment(NativeInferenceEngine.self) private var engine

    private var selection: Binding<ModelID> {
        Binding {
            settings.activeCustomModelID.map(ModelID.custom) ?? .builtin(settings.ditVariant)
        } set: { choice in
            switch choice {
            case .builtin(let variant):
                _ = settings.selectModel(variant, engine: engine)
            case .custom(let id):
                if let model = engine.customModels.model(id: id) {
                    _ = settings.selectModel(model.baseVariant, customModelID: id, engine: engine)
                }
            }
        }
    }

    private var description: String {
        if let id = settings.activeCustomModelID {
            guard let model = engine.customModels.model(id: id) else { return "Choose an installed model or add your custom model again." }
            return "A custom model based on the " + model.baseVariant.modelName + "."
        }
        return settings.ditVariant.summary
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 5) {
            if showsLabel {
                LabeledContent("Music model") { picker }
            } else {
                picker
            }
            Text(description)
                .font(.callout)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    private var picker: some View {
        Picker("Music model", selection: selection) {
            ForEach(DiTVariant.studioChoices) { variant in
                Text(variant.plainName).tag(ModelID.builtin(variant))
            }
            if !engine.customModels.models.isEmpty {
                Section("Your models") {
                    ForEach(engine.customModels.models) { model in
                        Text(model.displayName).tag(ModelID.custom(model.id))
                    }
                }
            }
            if let id = settings.activeCustomModelID, engine.customModels.model(id: id) == nil {
                Text("Unavailable custom model").tag(ModelID.custom(id))
            } else if settings.activeCustomModelID == nil, !DiTVariant.studioChoices.contains(settings.ditVariant) {
                Text(settings.ditVariant.plainName).tag(ModelID.builtin(settings.ditVariant))
            }
        }
        .labelsHidden()
        .pickerStyle(.menu)
        .tint(StudioPalette.ink)
        .lineLimit(1)
        .frame(maxWidth: 205, alignment: showsLabel ? .trailing : .leading)
        .disabled(!engine.canBeginModelOperation)
        .accessibilityIdentifier("music-model-picker")
    }
}

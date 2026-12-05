import SwiftUI

extension DiTVariant {
    static let studioChoices: [Self] = [.sft, .turbo, .base]

    var studioRole: String {
        switch self {
        case .sft, .xlSft: "Detailed tracks"
        case .turbo, .xlTurbo: "Quick sketches"
        case .base, .xlBase: "Style exploration"
        }
    }

    var studioDescription: String {
        switch self {
        case .sft, .xlSft: "Recommended for detailed tracks that closely follow your prompt."
        case .turbo: "Hear ideas quickly, or generate with a personal sound from your library."
        case .xlTurbo: "Hear ideas quickly with fewer sampling steps."
        case .base, .xlBase: "Explore different takes on a style with an open-ended prompt."
        }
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
            return "Custom model based on " + model.baseVariant.shortName + "."
        }
        return settings.ditVariant.studioDescription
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
                Text("\(variant.shortName) · \(variant.studioRole)").tag(ModelID.builtin(variant))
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
                Text(settings.ditVariant.shortName).tag(ModelID.builtin(settings.ditVariant))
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

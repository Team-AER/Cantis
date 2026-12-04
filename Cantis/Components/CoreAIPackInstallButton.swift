import SwiftUI
import UniformTypeIdentifiers

struct CoreAIPackInstallButton: View {
    let replacing: Bool
    var builtinVariant: DiTVariant? = nil
    @Environment(NativeInferenceEngine.self) private var engine
    @State private var choosingPack = false
    @State private var errorMessage: String?

    var body: some View {
        Button {
            choosingPack = true
        } label: {
            if engine.modelWork == .installation {
                Label("Preparing Core AI…", systemImage: "hourglass")
            } else {
                Label(replacing ? "Replace Core AI pack…" : "Install Core AI pack…", systemImage: "shippingbox")
            }
        }
        .labelStyle(.titleAndIcon)
        .disabled(engine.isTraining || engine.isGenerating || engine.modelState.isLoading)
        .fileImporter(isPresented: $choosingPack, allowedContentTypes: [.folder]) { result in
            guard case .success(let url) = result else { return }
            Task {
                do { try await engine.installCoreAIPack(from: url, builtinVariant: builtinVariant) }
                catch { errorMessage = error.localizedDescription }
            }
        }
        .alert("Couldn’t install this pack", isPresented: Binding(
            get: { errorMessage != nil }, set: { if !$0 { errorMessage = nil } }
        )) {
            Button("OK") { errorMessage = nil }
        } message: { Text(errorMessage ?? "") }
    }
}

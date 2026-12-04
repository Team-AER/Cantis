import SwiftUI

@main
struct CantisMobileApp: App {
    @State private var studio = MobileStudio()
    @Environment(\.scenePhase) private var phase
    var body: some Scene {
        WindowGroup {
            MobileGenerationView(studio: studio)
                .onAppear { studio.open() }
                .onChange(of: phase) { _, value in
                    if value == .active { studio.refreshModel() }
                    if value == .background { studio.cancel() }
                }
        }
    }
}

struct MobileGenerationView: View {
    @Bindable var studio: MobileStudio

    var body: some View {
        NavigationStack {
            Form {
                Section("Music prompt") {
                    TextField("Describe your music", text: $studio.prompt, axis: .vertical).lineLimit(2...5)
                    TextField("Lyrics (optional)", text: $studio.lyrics, axis: .vertical).lineLimit(1...6)
                    Picker("Clip length", selection: $studio.preset) {
                        ForEach(MobilePreset.allCases) { Text("\($0.rawValue) seconds").tag($0) }
                    }.pickerStyle(.segmented)
                    Picker("Render profile", selection: $studio.profile) {
                        ForEach(MobileRenderProfile.selectable) { Text($0.label).tag($0) }
                    }
                    Picker("Denoiser", selection: $studio.compute) {
                        ForEach(MobileDecoderCompute.allCases) { Text($0.label).tag($0) }
                    }
                    LabeledContent("Seed") { TextField("Seed", value: $studio.seed, format: .number.grouping(.never))
                        .keyboardType(.numbersAndPunctuation).multilineTextAlignment(.trailing) }
                }.disabled(studio.active != nil)
                Section {
                    if let run = studio.active {
                        LabeledContent("Rendering", value: run.phase)
                        metrics(run)
                        Button("Cancel render", role: .cancel) { studio.cancel() }
                    } else if !MobileStudio.supportsInference {
                        Text("Run Cantis on an iPhone or iPad with iOS or iPadOS 27 to generate audio.")
                    } else if studio.installed {
                        Button { studio.start() } label: { Label("Generate music", systemImage: "waveform") }
                            .disabled(studio.prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                    } else {
                        Text(studio.profile == .turbo
                             ? "Copy the prepared SFT and Turbo folders into Cantis in Files or Finder."
                             : "Copy the prepared SFT folder into Cantis in Files or Finder.")
                        Button("Check model") { studio.refreshModel() }
                    }
                } header: { Text("ACE-Step \(studio.profile.label)") }
                if let message = studio.message { Text(message).foregroundStyle(.red) }
                if !studio.history.isEmpty {
                    Section("Recent renders") {
                        ForEach(studio.history) { run in
                            VStack(alignment: .leading, spacing: 8) {
                                Text("\(run.preset.rawValue) seconds · \(run.status.rawValue.capitalized)").font(.headline)
                                Text("\(run.renderProfile.label) · \((run.decoderCompute ?? .cpu).label)").font(.subheadline)
                                Text(run.prompt).font(.subheadline).lineLimit(2)
                                Text(run.started.formatted()).font(.caption).foregroundStyle(.secondary)
                                metrics(run)
                                if let error = run.error { Text(error).font(.footnote).foregroundStyle(.red) }
                                HStack(spacing: 20) {
                                    if run.status == .complete {
                                        Button("Play") { studio.play(run) }.disabled(studio.active != nil)
                                        ShareLink("Share WAV", item: run.audio)
                                    }
                                    ShareLink("Metrics", item: run.json)
                                }.buttonStyle(.borderless)
                            }.padding(.vertical, 4)
                        }
                    }
                }
            }.formStyle(.grouped).navigationTitle("Cantis")
        }
    }

    @ViewBuilder private func metrics(_ run: RenderMeasurement) -> some View {
        LabeledContent("Render time", value: Duration.seconds(run.elapsed).formatted(.time(pattern: .minuteSecond)))
        LabeledContent(run.peakIsExact ? "Peak memory" : "Peak memory (sampled)",
                       value: String(format: "%.2f GB", Double(run.peakBytes) / 1_000_000_000))
    }
}

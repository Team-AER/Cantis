import SwiftUI

struct ArrangementStageView: View {
    @Environment(GenerationViewModel.self) private var generation
    @Environment(SidebarViewModel.self) private var sidebar
    @Environment(HistoryViewModel.self) private var history
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        VStack(alignment: .leading, spacing: 20) {
            Label("Playback", systemImage: "waveform")
                .font(.callout.weight(.medium))
                .foregroundStyle(StudioPalette.ink)

            Spacer(minLength: 14)

            StudioTurntable(engagement: generation.state.isBusy ? 1 : 0)
                .frame(maxWidth: .infinity, maxHeight: 160)
                .animation(reduceMotion ? nil : .easeInOut(duration: 0.45), value: generation.state.isBusy)

            VStack(alignment: .leading, spacing: 9) {
                Text(generation.state.isBusy ? "Making your track." : "Ready to listen.")
                    .font(.system(size: 30, weight: .medium, design: .serif).italic())
                    .accessibilityAddTraits(.isHeader)
                if generation.state.isBusy {
                    Text(generation.progressMessage)
                        .font(.callout.monospacedDigit()).foregroundStyle(.secondary)
                    if generation.state == .generating {
                        ProgressView(value: generation.progress).tint(StudioPalette.ink)
                            .animation(reduceMotion ? nil : .easeOut(duration: 0.2), value: generation.progress)
                            .accessibilityLabel("Generation progress")
                    } else {
                        ProgressView().controlSize(.small)
                    }
                } else {
                    Text("Your finished track will open here.")
                        .font(.callout).foregroundStyle(.secondary)
                    if !history.tracks.isEmpty && sidebar.selectedSection != .history {
                        Button("Choose from Track library", systemImage: "clock.arrow.circlepath") {
                            sidebar.selectedSection = .history
                        }
                        .padding(.top, 5)
                    }
                }
            }

            Spacer(minLength: 14)
        }
        .padding(20)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .leading)
        .foregroundStyle(.white)
        .background(StudioGrid())
    }
}

import SwiftUI

struct ArrangementStageView: View {
    /// A narrow window docks the stage as a strip under the page.
    var docked = false

    @Environment(GenerationViewModel.self) private var generation
    @Environment(SidebarViewModel.self) private var sidebar
    @Environment(HistoryViewModel.self) private var history
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        Group {
            if docked {
                HStack(alignment: .center, spacing: 24) {
                    turntable.frame(width: 190)
                    VStack(alignment: .leading, spacing: 12) {
                        heading
                        status
                    }
                    .frame(maxWidth: 380, alignment: .leading)
                    Spacer(minLength: 0)
                }
                .padding(16)
            } else {
                VStack(alignment: .leading, spacing: 20) {
                    heading
                    Spacer(minLength: 14)
                    turntable
                    status
                    Spacer(minLength: 14)
                }
                .padding(20)
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .leading)
        .foregroundStyle(.white)
        .background(StudioGrid())
    }

    private var heading: some View {
        Label("Playback", systemImage: "waveform")
            .font(.callout.weight(.medium))
            .foregroundStyle(StudioPalette.ink)
    }

    private var turntable: some View {
        StudioTurntable(engagement: generation.state.isBusy ? 1 : 0)
            .frame(maxWidth: .infinity, maxHeight: 160)
            .animation(reduceMotion ? nil : StudioMotion.turntableEngagement, value: generation.state.isBusy)
    }

    private var status: some View {
        VStack(alignment: .leading, spacing: 9) {
            Text(generation.state.isBusy ? "Making your track." : "Ready to listen.")
                .font(.system(size: docked ? 24 : 30, weight: .medium, design: .serif).italic())
                .accessibilityAddTraits(.isHeader)
            if generation.state.isBusy {
                Text(generation.progressMessage)
                    .font(.callout.monospacedDigit()).foregroundStyle(.secondary)
                if generation.state == .generating {
                    ProgressView(value: generation.progress).tint(StudioPalette.ink)
                        .animation(reduceMotion ? nil : StudioMotion.progress, value: generation.progress)
                        .accessibilityLabel("Generation progress")
                } else {
                    ProgressView().controlSize(.small)
                }
            } else {
                Text("Your finished track will open here.")
                    .font(.callout).foregroundStyle(.secondary)
                if !history.tracks.isEmpty && sidebar.selectedSection != .history {
                    Button("Choose from Track library", systemImage: "clock.arrow.circlepath") {
                        history.collection = .takes
                        sidebar.selectedSection = .history
                    }
                    .padding(.top, 5)
                }
            }
        }
    }
}

import SwiftUI

/// The lane actions shared by the inspector's Track options menu and a lane's context menu.
/// Actions that work on the selection select this lane first.
struct MobileMixLaneMenu: View {
    let mix: MobileMixStudio
    let track: MixTrack
    var editTiming: (() -> Void)?
    var reimagine: (() -> Void)?

    var body: some View {
        if editTiming != nil || reimagine != nil {
            // The inspector's order: Mute, Solo, Trim, Split, Reimagine, then the track's other options.
            Section {
                flag(track.isMuted ? "Unmute" : "Mute", symbol: "speaker.slash", key: \.isMuted)
                flag(track.isSolo ? "Unsolo" : "Solo", symbol: "headphones", key: \.isSolo)
            }
            Section {
                if let editTiming {
                    Button("Trim and position", systemImage: "slider.horizontal.3") {
                        focus()
                        editTiming()
                    }
                    Button("Split at playhead", systemImage: "scissors") {
                        focus()
                        mix.splitAtPlayhead()
                    }
                    .disabled(!canSplit)
                }
                if let reimagine {
                    Button("Reimagine in Compose", systemImage: "sparkles") {
                        focus()
                        reimagine()
                    }
                }
            }
        }
        Section {
            if track.channelCount == 2 {
                Button("Split stereo channels", systemImage: "waveform.path") {
                    focus()
                    mix.splitStereo()
                }
            }
            Button("Split tonal and transient audio", systemImage: "waveform.path.ecg") {
                focus()
                mix.splitTonalAndTransients()
            }
            Button("Remove track", systemImage: "minus.circle", role: .destructive) {
                mix.adjusting(false)
                mix.remove(track)
            }
        }
    }

    private var canSplit: Bool {
        let time = MixSessionStore.frame(mix.playback.position)
        let range = track.timelineFrames
        return time > range.lowerBound && time < range.upperBound
    }

    private func flag(_ title: String, symbol: String, key: WritableKeyPath<MixTrack, Bool>) -> some View {
        Button(title, systemImage: symbol) {
            mix.adjusting(false)
            mix.update(track.id) { $0[keyPath: key].toggle() }
        }
    }

    private func focus() {
        mix.adjusting(false)
        mix.selectedID = track.id
    }
}

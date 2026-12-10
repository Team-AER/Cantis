import SwiftUI

/// Sounds with iCloud off: what turning it on does, the switch, and importing a file instead.
struct MobileSoundsIntro: View {
    let shelf: MobileSoundShelf
    /// Two columns: the picture and promise beside the facts and actions.
    let wide: Bool
    let importFile: () -> Void
    @Environment(\.dynamicTypeSize) private var typeSize

    private var sync: SoundSync { shelf.sync }

    var body: some View {
        Group {
            if wide {
                HStack(alignment: .top, spacing: 36) {
                    VStack(alignment: .leading, spacing: 18) {
                        MobileSoundsTravel().frame(height: 176)
                        promise
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                    VStack(alignment: .leading, spacing: 14) {
                        facts
                        actions
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                }
            } else {
                VStack(alignment: .leading, spacing: 14) {
                    if !typeSize.isAccessibilitySize { MobileSoundsTravel(scale: 0.78).frame(height: 112) }
                    promise
                    facts
                    actions
                }
            }
        }
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("sounds-intro")
    }

    private var promise: some View {
        Text("Your sounds, on every device you make music on.")
            .font(.system(.title2, design: .serif).italic())
            .fixedSize(horizontal: false, vertical: true)
            .accessibilityAddTraits(.isHeader)
    }

    private var facts: some View {
        VStack(alignment: .leading, spacing: 0) {
            fact("A sound is your recordings",
                 "They travel with every version you tune from them. Takes and mixes stay on the device that made them.")
            fact("Your iCloud, nobody else’s",
                 "Sounds go to your private iCloud storage. Cantis has no account and no servers.")
            fact("Off until you say so",
                 "Turn it on here and in Sounds on your Mac. You can turn it off on any device.")
        }
    }

    private func fact(_ title: String, _ detail: String) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(title).font(.headline)
            Text(detail)
                .font(.subheadline)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
        .padding(.vertical, 12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .overlay(alignment: .top) { Rectangle().fill(StudioPalette.rule).frame(height: 0.5) }
        .accessibilityElement(children: .combine)
    }

    @ViewBuilder private var actions: some View {
        VStack(alignment: .leading, spacing: 10) {
            if sync.isAvailableInThisBuild {
                Button {
                    sync.setEnabled(true)
                } label: {
                    Label("Keep my sounds in iCloud", systemImage: "icloud")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(MobileStudioButtonStyle(.primary))
                .accessibilityIdentifier("sounds-turn-on")
            } else {
                MobileSoundProblemCard(problem: MobileSoundProblem(.notInThisBuild, device: MobileSoundShelf.deviceName)) { _ in
                    importFile()
                }
            }
            if sync.isAvailableInThisBuild {
                Button(action: importFile) {
                    Text("Import a sound file…").frame(maxWidth: .infinity)
                }
                .buttonStyle(MobileStudioButtonStyle(.secondary))
                .accessibilityIdentifier("sounds-import-intro")
            }
        }
        .padding(.top, 6)
    }
}

/// A sound travelling to iCloud: the sleeve and the cloud float gently, and a dot runs between them along a
/// dotted line. Reduce Motion holds them still.
struct MobileSoundsTravel: View {
    var scale: CGFloat = 1
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        TimelineView(.animation(paused: reduceMotion)) { timeline in
            let time = reduceMotion ? 0 : timeline.date.timeIntervalSinceReferenceDate
            let drift = sin(time * .pi / 2) * 4
            let trip = (time / 2.2).truncatingRemainder(dividingBy: 1)
            HStack(spacing: 6 * scale) {
                MobileSoundSleeve(name: "Your sounds", out: 0.5, turning: true)
                    .frame(width: 156 * scale, height: 104 * scale)
                    .offset(y: drift)
                ZStack(alignment: .leading) {
                    Line()
                        .stroke(.white.opacity(0.3), style: StrokeStyle(lineWidth: 2, lineCap: .round, dash: [0.1, 5]))
                        .frame(height: 2)
                    Circle()
                        .fill(StudioPalette.pink)
                        .frame(width: 10, height: 10)
                        .offset(x: reduceMotion ? 33 : trip * 66)
                        .opacity(reduceMotion ? 1 : min(1, min(trip, 1 - trip) * 7))
                }
                .frame(width: 76, height: 20)
                Image(systemName: "icloud")
                    .font(.system(size: 52 * scale, weight: .light))
                    .offset(y: -drift)
            }
            .frame(maxWidth: .infinity)
        }
        .accessibilityHidden(true)
    }

    private struct Line: Shape {
        func path(in rect: CGRect) -> Path {
            Path { path in
                path.move(to: CGPoint(x: rect.minX, y: rect.midY))
                path.addLine(to: CGPoint(x: rect.maxX, y: rect.midY))
            }
        }
    }
}

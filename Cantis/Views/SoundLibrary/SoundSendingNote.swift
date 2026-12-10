import SwiftUI

/// The moment a freshly pressed version starts for iCloud: a dot travels a dotted line while it goes up, and the
/// line settles to "in iCloud" when it's there. A full iCloud says so and offers its storage settings.
struct SoundSendingNote: View {
    let version: SoundVersion
    let badge: SoundCloudBadge
    let keepOnThisMac: () -> Void

    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        HStack(spacing: 14) {
            SendingLine(moving: isSending && !reduceMotion, arrived: isSent)
                .frame(width: 76, height: 20)
                .accessibilityHidden(true)
            message
                .font(.callout)
                .fixedSize(horizontal: false, vertical: true)
                .frame(maxWidth: .infinity, alignment: .leading)
                .contentTransition(.opacity)
            action
        }
        .padding(.horizontal, 16).padding(.vertical, 12)
        .background(StudioPalette.ink.opacity(0.08), in: .rect(cornerRadius: 12))
        .overlay { RoundedRectangle(cornerRadius: 12).strokeBorder(StudioPalette.ink.opacity(isIssue ? 0 : 0.45)) }
        .overlay { if isIssue { RoundedRectangle(cornerRadius: 12).strokeBorder(StudioPalette.pink.opacity(0.5)) } }
        .animation(reduceMotion ? StudioMotion.reduced : StudioMotion.layout, value: badge)
        .accessibilityElement(children: .contain)
    }

    private var isSending: Bool { if case .sending = badge { true } else { false } }
    private var isSent: Bool { badge == .inCloud }
    private var isIssue: Bool { if case .issue = badge { true } else { false } }

    private var message: Text {
        let lead = Text("\(version.name) pressed.").fontWeight(.semibold)
        switch badge {
        case .sending(let bytes):
            let size = bytes > 0 ? " (\(StorageMeter.format(bytes)))" : ""
            return Text("\(lead) \(Text("Sending it to iCloud\(size). Your other devices get it the next time they open Cantis.").foregroundStyle(.secondary))")
        case .inCloud:
            return Text("\(lead) \(Text("It’s in iCloud, ready for your other devices.").foregroundStyle(.secondary))")
        case .issue(let failure):
            return Text("\(lead) \(Text("It stays on this Mac for now. \(failure.macMessage)").foregroundStyle(.secondary))")
        case .tooLarge:
            return Text("\(lead) \(Text("It’s too large for iCloud, so it stays on this Mac.").foregroundStyle(.secondary))")
        default:
            return Text("\(lead) \(Text("It’s on this Mac.").foregroundStyle(.secondary))")
        }
    }

    @ViewBuilder private var action: some View {
        switch badge {
        case .sending:
            Button("Keep this sound only on this Mac…", action: keepOnThisMac)
                .buttonStyle(.link).font(.callout.weight(.semibold))
                .fixedSize()
        case .issue(.storageFull):
            Button("Manage iCloud storage…", action: SystemSettingsLink.openCloudStorage)
                .buttonStyle(.link).font(.callout.weight(.semibold))
                .fixedSize()
        default:
            EmptyView()
        }
    }
}

/// A dotted line a pink dot travels along, again and again, while something goes up. It rests at the far end once
/// it has arrived, and in the middle with Reduce Motion.
private struct SendingLine: View {
    let moving: Bool
    let arrived: Bool
    @Environment(\.scenePhase) private var scenePhase

    var body: some View {
        GeometryReader { proxy in
            let width = proxy.size.width
            ZStack(alignment: .leading) {
                Path { path in
                    path.move(to: CGPoint(x: 0, y: proxy.size.height / 2))
                    path.addLine(to: CGPoint(x: width, y: proxy.size.height / 2))
                }
                .stroke(Color.white.opacity(0.3), style: StrokeStyle(lineWidth: 2, lineCap: .round, dash: [0.5, 4]))
                if moving {
                    TimelineView(.animation(minimumInterval: 1 / 60, paused: scenePhase != .active)) { context in
                        let cycle = 2.2
                        let t = context.date.timeIntervalSinceReferenceDate.truncatingRemainder(dividingBy: cycle) / cycle
                        let eased = t < 0.5 ? 2 * t * t : 1 - pow(-2 * t + 2, 2) / 2
                        let fade = t < 0.15 ? t / 0.15 : t > 0.85 ? (1 - t) / 0.15 : 1
                        dot.offset(x: (width - 10) * eased).opacity(fade)
                    }
                } else {
                    dot.offset(x: arrived ? width - 10 : (width - 10) / 2)
                }
            }
            .frame(height: proxy.size.height)
        }
    }

    private var dot: some View {
        Circle().fill(arrived ? StudioPalette.ink : StudioPalette.pink).frame(width: 10, height: 10)
            .overlay {
                if arrived {
                    Image(systemName: "checkmark").font(.system(size: 6, weight: .black)).foregroundStyle(StudioPalette.backdrop)
                }
            }
    }
}

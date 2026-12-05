import SwiftUI

/// The finished-render moment above the tabs. A completed take prints its sleeve from left to right
/// over 500 ms (Reduce Motion fades it in) and reports the sleeve's frame so the workspace can fly it
/// to Library when the pill is opened.
struct MobileTakeReadyPill: View {
    let result: RenderMeasurement
    /// The sleeve has already printed in another tab, so it appears settled.
    let printed: Bool
    /// The sleeve is in flight to Library and is drawn by the workspace instead.
    let sleeveHidden: Bool
    let didPrint: () -> Void
    /// The sleeve's frame in global coordinates, where a sleeve handed over from Compose lands.
    var located: (_ sleeve: CGRect) -> Void = { _ in }
    let open: (_ sleeve: CGRect) -> Void
    let dismiss: () -> Void

    static let sleeveSide: CGFloat = 32

    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var revealed = false
    @State private var sleeveFrame = CGRect.zero

    private var complete: Bool { result.status == .complete }

    var body: some View {
        MobileStatusPill {
            HStack(spacing: 4) {
                Button { open(sleeveFrame) } label: {
                    HStack(spacing: 10) {
                        if complete {
                            sleeve
                        } else {
                            Image(systemName: result.status.librarySymbol).foregroundStyle(StudioPalette.ink)
                        }
                        Text(complete ? "Take ready" : "Take \(result.status.libraryTitle.lowercased())")
                            .font(.subheadline.weight(.semibold))
                        Spacer(minLength: 0)
                        Image(systemName: "chevron.right").font(.caption.weight(.semibold)).foregroundStyle(.secondary)
                    }
                    .padding(.leading, complete ? 0 : 6)
                    .frame(minHeight: 44)
                    .contentShape(Capsule())
                }
                .buttonStyle(.plain)
                .accessibilityIdentifier("render-result")
                .accessibilityHint("Opens the take in Library.")
                Button("Dismiss", systemImage: "xmark", action: dismiss)
                    .labelStyle(.iconOnly)
                    .frame(minWidth: 44, minHeight: 44)
            }
        }
        .onAppear {
            guard complete, !printed else {
                revealed = true
                return
            }
            withAnimation(reduceMotion ? MobileStudioMotion.fade : StudioMotion.settle) { revealed = true }
            didPrint()
        }
    }

    private var sleeve: some View {
        RecordSleeve(name: result.libraryTitle, tags: result.libraryTags, cover: result.coverURL)
            .frame(width: Self.sleeveSide, height: Self.sleeveSide)
            // The print runs left to right like a press; Reduce Motion fades it in instead.
            .mask(alignment: .leading) {
                Rectangle().scaleEffect(x: revealed || reduceMotion ? 1 : 0.001, anchor: .leading)
            }
            .opacity(sleeveHidden || (reduceMotion && !revealed) ? 0 : 1)
            .onGeometryChange(for: CGRect.self, of: { $0.frame(in: .global) }) { frame in
                sleeveFrame = frame
                located(frame)
            }
            .accessibilityHidden(true)
    }
}

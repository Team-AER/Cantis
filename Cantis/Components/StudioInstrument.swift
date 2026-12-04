import SwiftUI

/// Small printed instruments identify workspaces without moving any controls.
struct StudioInstrument: View {
    enum Page { case audio, library, history, editor, settings }
    let page: Page
    var animatesEntrance = true
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var appeared = false

    var body: some View {
        GeometryReader { proxy in
            let unit = min(proxy.size.width / 160, proxy.size.height / 84)
            let settled = !animatesEntrance || reduceMotion || appeared
            Group {
                switch page {
                case .library, .history:
                    sleeves(open: settled)
                case .audio, .settings, .editor:
                    panel(open: settled)
                }
            }
            .frame(width: 160, height: 84)
            .scaleEffect(unit)
            .position(x: proxy.size.width / 2, y: proxy.size.height / 2)
        }
        .task {
            guard animatesEntrance, !appeared else { return }
            if !reduceMotion {
                try? await Task.sleep(for: .milliseconds(35))
                guard !Task.isCancelled else { return }
            }
            appeared = true
        }
        .animation(reduceMotion ? nil : .smooth(duration: 0.46), value: appeared)
        .accessibilityHidden(true)
        .allowsHitTesting(false)
    }

    private func sleeves(open: Bool) -> some View {
        let archived = page == .history
        return ZStack {
            RecordSleeve(print: .grooves)
                .rotationEffect(.degrees(open && !archived ? 10 : 0))
                .offset(x: open ? 26 : 0, y: archived ? -6 : 0)
            RecordSleeve(print: .folds)
                .offset(x: open ? 3 : 0)
            RecordSleeve(print: .horizon)
                .rotationEffect(.degrees(open && !archived ? -9 : 0))
                .offset(x: open ? -20 : 0, y: archived ? 6 : 0)
        }
        .frame(width: 64, height: 64)
    }

    private func panel(open: Bool) -> some View {
        ZStack {
            RoundedRectangle(cornerRadius: 5).fill(StudioPalette.cobalt)
            switch page {
            case .audio:
                HStack(spacing: 2) {
                    ForEach(0..<32, id: \.self) { i in
                        let height = 7 + abs(sin(Double(i) * 0.38) * cos(Double(i) * 0.17)) * 43
                        Capsule().fill(i < 16 ? Color.white : StudioPalette.pink)
                            .frame(width: 2, height: height)
                    }
                }
                .mask(alignment: .leading) { Rectangle().frame(width: open ? 130 : 0) }
            case .editor:
                VStack(alignment: .leading, spacing: 5) {
                    ForEach(0..<3, id: \.self) { i in
                        HStack(spacing: 3) {
                            Rectangle().fill(Color.white).frame(width: CGFloat(22 + i * 9))
                            Rectangle().fill(StudioPalette.pink).frame(width: CGFloat(34 - i * 6))
                        }
                        .frame(height: 10)
                        .offset(x: CGFloat(i * (open ? 15 : 4)))
                    }
                }
                .frame(width: 112, alignment: .leading)
                Rectangle().fill(.white.opacity(0.8)).frame(width: 1, height: 52)
                    .offset(x: open ? 26 : -50)
            case .settings:
                HStack(spacing: 21) {
                    ForEach(0..<4, id: \.self) { i in
                        ZStack {
                            Capsule().fill(Color.black.opacity(0.74)).frame(width: 3, height: 50)
                            Capsule().fill(i == 1 ? StudioPalette.pink : Color.white)
                                .frame(width: 14, height: 7)
                                .offset(y: open ? [-11.0, 9, -4, 13][i] : 0)
                        }
                    }
                }
            case .library, .history:
                EmptyView()
            }
        }
        .overlay { RoundedRectangle(cornerRadius: 5).strokeBorder(.white.opacity(0.3), lineWidth: 0.8) }
        .frame(width: 144, height: 68)
    }
}

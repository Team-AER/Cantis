import SwiftUI

/// Lyrics inking in as Apple Intelligence writes them, for the Mac's and iPhone and iPad's lyric fields.
///
/// Each new line is written from left to right in wet cobalt that dries to ink behind the pen and settles onto its
/// baseline, with a small nib riding the edge. Section labels are set in the studio's serif italic and ink in ahead
/// of their lines. While the writer is still thinking the nib rests at the start of the next line, rocking gently.
/// When the sheet is finished the nib lifts away and the labels quieten. Lines that arrive faster than they can be
/// written queue up and are written a little quicker, so the sheet never jumps. Reduce Motion fades each line in
/// place and keeps the nib still.
///
/// Use it on a lyric field with `.lyricInk(_:phase:)`, which lays the ink over the field and hides the field's own
/// text while it shows, then hands back to the editable text once the sheet is finished.
struct LyricInk: View {
    enum Phase: Equatable {
        /// Lines are still arriving.
        case writing
        /// The sheet is complete.
        case finished
    }

    let sheet: LyricSheet
    let phase: Phase
    var font: Font = .system(size: 16)
    var lineSpacing: CGFloat = 3

    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    /// How many rows have started to ink.
    @State private var started = 0
    /// A line is being written; the resting nib waits until it is done.
    @State private var penBusy = false

    private enum Row: Identifiable, Equatable {
        case label(section: Int, kind: LyricSheet.Kind)
        case line(section: Int, index: Int, text: String)

        var id: String {
            switch self {
            case .label(let section, _): "s\(section)"
            case .line(let section, let index, _): "s\(section)l\(index)"
            }
        }

        var isLabel: Bool { if case .label = self { true } else { false } }
    }

    private var rows: [Row] {
        var rows: [Row] = []
        for (index, section) in sheet.sections.enumerated() {
            rows.append(.label(section: index, kind: section.kind))
            for (line, text) in section.lines.enumerated() { rows.append(.line(section: index, index: line, text: text)) }
        }
        return rows
    }

    var body: some View {
        let rows = rows
        let shown = Array(rows.prefix(started))
        let caughtUp = started >= rows.count
        VStack(alignment: .leading, spacing: lineSpacing) {
            ForEach(shown) { row in
                switch row {
                case .label(let section, let kind):
                    InkLabel(title: kind.title, finished: phase == .finished && caughtUp)
                        .padding(.top, section == 0 ? 0 : 10)
                case .line(_, _, let text):
                    InkLine(text: text, font: font, duration: Self.writeDuration(for: text, backlog: rows.count - started))
                }
            }
            if phase == .writing && caughtUp && !penBusy {
                RestingNib()
                    .padding(.top, rows.last?.isLabel == true ? 0 : 1)
                    .transition(reduceMotion ? .opacity : .asymmetric(insertion: .opacity,
                                                                      removal: .opacity.combined(with: .offset(x: 10, y: -12))))
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .animation(reduceMotion ? StudioMotion.reduced : StudioMotion.quick, value: phase == .writing && caughtUp && !penBusy)
        .task(id: rows.count) { await reveal(upTo: rows) }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(phase == .writing ? "Writing lyrics" : "Lyrics")
        .accessibilityValue(sheet.sections.map { "\($0.kind.title). \($0.lines.joined(separator: ", "))" }.joined(separator: ". "))
    }

    /// Starts each waiting row after the one before it has had time to write, quicker when lines are queuing.
    private func reveal(upTo rows: [Row]) async {
        if started > rows.count { started = rows.count }
        var remainder = 0.0
        while started < rows.count {
            let row = rows[started]
            let backlog = rows.count - started
            started += 1
            let pause: Double
            switch row {
            case .label:
                pause = reduceMotion ? 0.12 : 0.16
                remainder = 0
            case .line(_, _, let text):
                let duration = Self.writeDuration(for: text, backlog: backlog)
                // The next line starts as this one's pen nears the end, so a run of lines reads as one hand.
                pause = duration * (reduceMotion ? 0.5 : 0.78)
                remainder = duration - pause
                penBusy = true
            }
            try? await Task.sleep(for: .seconds(pause))
            if Task.isCancelled { return }
        }
        try? await Task.sleep(for: .seconds(remainder + 0.05))
        if Task.isCancelled { return }
        penBusy = false
    }

    /// About the time a hand takes to write the line, shortened when lines are queuing.
    static func writeDuration(for text: String, backlog: Int) -> Double {
        let natural = min(0.85, 0.30 + 0.014 * Double(text.count))
        return backlog > 4 ? natural * 0.45 : backlog > 2 ? natural * 0.7 : natural
    }
}

/// A section label in the studio's serif italic, inking in ahead of its lines.
private struct InkLabel: View {
    let title: String
    let finished: Bool
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    /// 14 pt on the Mac; follows Dynamic Type on iPhone and iPad.
    @ScaledMetric(relativeTo: .subheadline) private var size = 14.0
    @State private var inked = false

    var body: some View {
        Text(title)
            .font(.system(size: size, design: .serif).italic())
            .foregroundStyle(StudioPalette.ink.opacity(finished ? 0.72 : 1))
            .opacity(inked ? 1 : 0)
            .offset(x: inked || reduceMotion ? 0 : -6)
            .onAppear {
                withAnimation(reduceMotion ? StudioMotion.reduced : StudioMotion.inkSettle) { inked = true }
            }
            .animation(StudioMotion.settle, value: finished)
    }
}

/// One line written left to right: wet cobalt at the pen, drying to ink behind it, with the nib on the edge.
private struct InkLine: View {
    let text: String
    let font: Font
    let duration: Double
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var written = 0.0
    @State private var settled = false
    /// The ink has dried: the line is plain text from here on.
    @State private var dry = false

    var body: some View {
        Group {
            if reduceMotion || dry {
                Text(text).font(font).foregroundStyle(.primary).opacity(dry ? 1 : written)
            } else {
                InkStroke(text: text, font: font, written: written)
                    .offset(y: settled ? 0 : 2.5)
                    .blur(radius: settled ? 0 : 0.35)
            }
        }
        .fixedSize(horizontal: false, vertical: true)
        .onAppear {
            if reduceMotion {
                withAnimation(StudioMotion.reduced) { written = 1 }
                return
            }
            withAnimation(.timingCurve(0.3, 0.05, 0.35, 1, duration: duration)) { written = 1 }
            withAnimation(StudioMotion.inkSettle.delay(duration * 0.55)) {
                settled = true
            } completion: {
                dry = true
            }
        }
    }
}

/// The animatable body of a written line.
private struct InkStroke: View, Animatable {
    let text: String
    let font: Font
    var written: Double

    nonisolated var animatableData: Double {
        get { written }
        set { written = newValue }
    }

    /// The share of the line that is still wet behind the pen.
    private static let wet = 0.34
    private static let feather = 0.06

    var body: some View {
        // At 1 the wet band has passed the line's end entirely, so the finished line is all dry ink.
        let edge = written * (1 + Self.wet + 2 * Self.feather)
        Text(text)
            .font(font)
            .foregroundStyle(.primary)
            .mask { InkMask(from: -1, to: edge - Self.wet, feather: Self.feather) }
            .overlay {
                Text(text)
                    .font(font)
                    .foregroundStyle(StudioPalette.ink)
                    .mask { InkMask(from: edge - Self.wet - Self.feather / 2, to: edge, feather: Self.feather) }
            }
            .overlay(alignment: .leading) {
                GeometryReader { proxy in
                    let x = proxy.size.width * min(1, max(0, edge))
                    // The pen arrives at the start and lifts off past the end of the line.
                    let presence = min(1, written / 0.08) * min(1, max(0, (1 - edge) / 0.12 + 0.35))
                    InkNib()
                        .frame(width: 8, height: 15)
                        .rotationEffect(.degrees(-32), anchor: .bottom)
                        .position(x: x + 3, y: proxy.size.height * 0.5 - 1)
                        .opacity(presence)
                }
                .allowsHitTesting(false)
            }
    }
}

/// A horizontal band of ink from `from` to `to`, in units of the line's width, with soft edges. A band that starts
/// left of the line is solid from the line's start.
private struct InkMask: View {
    let from: Double
    let to: Double
    let feather: Double

    var body: some View {
        Canvas { context, size in
            guard to > from, to + feather > 0 else { return }
            let width = max(1, size.width)
            let start = (from - feather) * width
            let end = (to + feather) * width
            let span = max(1, end - start)
            let soft = min(0.5, feather * width / span)
            context.fill(Path(CGRect(origin: .zero, size: size)),
                         with: .linearGradient(Gradient(stops: [.init(color: .clear, location: 0),
                                                                .init(color: .black, location: soft),
                                                                .init(color: .black, location: 1 - soft),
                                                                .init(color: .clear, location: 1)]),
                                               startPoint: CGPoint(x: start, y: 0), endPoint: CGPoint(x: end, y: 0)))
        }
    }
}

/// The nib waiting at the start of the next line while the model thinks.
private struct RestingNib: View {
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        Group {
            if reduceMotion {
                InkNib()
                    .frame(width: 8, height: 15)
                    .rotationEffect(.degrees(-32), anchor: .bottom)
                    .phaseAnimator([0.45, 1]) { nib, opacity in nib.opacity(opacity) } animation: { _ in .easeInOut(duration: 1.1) }
            } else {
                InkNib()
                    .frame(width: 8, height: 15)
                    .phaseAnimator([0, 1, 2, 3]) { nib, step in
                        // A slow rock and drift, as a pen hovers over the page while the next line is found.
                        nib.rotationEffect(.degrees([-32, -26, -34, -29][step]), anchor: .bottom)
                            .offset(x: [0, 2.5, 1, 3.5][step], y: [0, -1.5, 0.5, -0.5][step])
                    } animation: { _ in .easeInOut(duration: 0.7) }
            }
        }
        .frame(height: 20, alignment: .leading)
        .padding(.leading, 2)
        .accessibilityHidden(true)
    }
}

/// A fountain-pen nib in cobalt, pointing down to its tip.
struct InkNib: View {
    var body: some View {
        Canvas { context, size in
            let w = size.width, h = size.height
            var nib = Path()
            nib.move(to: CGPoint(x: w * 0.5, y: h))
            nib.addCurve(to: CGPoint(x: 0, y: h * 0.32), control1: CGPoint(x: w * 0.18, y: h * 0.78), control2: CGPoint(x: 0, y: h * 0.52))
            nib.addLine(to: CGPoint(x: w * 0.18, y: 0))
            nib.addLine(to: CGPoint(x: w * 0.82, y: 0))
            nib.addLine(to: CGPoint(x: w, y: h * 0.32))
            nib.addCurve(to: CGPoint(x: w * 0.5, y: h), control1: CGPoint(x: w, y: h * 0.52), control2: CGPoint(x: w * 0.82, y: h * 0.78))
            nib.closeSubpath()
            context.fill(nib, with: .linearGradient(Gradient(colors: [StudioPalette.ink, StudioPalette.cobalt]),
                                                    startPoint: .zero, endPoint: CGPoint(x: w, y: h)))
            var slit = Path()
            slit.move(to: CGPoint(x: w * 0.5, y: h * 0.42))
            slit.addLine(to: CGPoint(x: w * 0.5, y: h * 0.97))
            context.stroke(slit, with: .color(StudioPalette.backdrop.opacity(0.85)), lineWidth: 0.9)
            context.fill(Path(ellipseIn: CGRect(x: w * 0.38, y: h * 0.34, width: w * 0.24, height: w * 0.24)),
                         with: .color(StudioPalette.backdrop.opacity(0.9)))
            context.stroke(Path(CGRect(x: w * 0.18, y: 0, width: w * 0.64, height: 0.5)), with: .color(.white.opacity(0.6)), lineWidth: 0.6)
        }
        .shadow(color: StudioPalette.cobalt.opacity(0.55), radius: 3)
    }
}

extension EnvironmentValues {
    /// True while lyric ink lies over a lyric field, which then hides its own text and placeholder.
    @Entry var lyricInkCovers = false
}

extension LyricInk {
    /// The insets of the Mac's `StudioWritingField`, so ink lines up with the editor's text.
    static let fieldInsets = EdgeInsets(top: 12, leading: 16, bottom: 12, trailing: 16)
}

extension View {
    /// Lays lyric ink over a lyric field while `phase` is non-nil.
    ///
    /// While writing, the field's own text and placeholder are hidden (fields read `lyricInkCovers`;
    /// `StudioWritingField` does, and other fields apply `lyricInkConceals()`) and taps are held back. Once finished,
    /// the ink rests for a beat, scrolls back to the top and dissolves into the field's editable text; a tap hands back
    /// at once. `onHandOff` runs then: set the field's text to `LyricWriter.rendered` before, and the phase to nil after.
    func lyricInk(_ sheet: LyricSheet, phase: LyricInk.Phase?, insets: EdgeInsets = LyricInk.fieldInsets,
                  font: Font = .system(size: 16), onHandOff: @escaping () -> Void = {}) -> some View {
        modifier(LyricInkOverlay(sheet: sheet, phase: phase, insets: insets, font: font, onHandOff: onHandOff))
    }

    /// Hides a lyric field's own text while lyric ink covers it. Apply it to the text field itself, before its
    /// background, so the field's frame and chrome stay.
    func lyricInkConceals() -> some View {
        modifier(LyricInkConcealment())
    }
}

private struct LyricInkConcealment: ViewModifier {
    @Environment(\.lyricInkCovers) private var covered

    func body(content: Content) -> some View {
        // The field's text comes back a beat after the ink starts to dissolve, so the two rarely show at once.
        content.opacity(covered ? 0 : 1).disabled(covered)
            .animation(covered ? .easeOut(duration: 0.2) : .easeInOut(duration: 0.35).delay(0.18), value: covered)
    }
}

private struct LyricInkOverlay: ViewModifier {
    let sheet: LyricSheet
    let phase: LyricInk.Phase?
    let insets: EdgeInsets
    let font: Font
    let onHandOff: () -> Void

    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    /// The finished ink has dissolved into the field.
    @State private var handedOff = false
    @State private var position = ScrollPosition(edge: .top)

    private var covering: Bool { phase != nil && !handedOff }

    func body(content: Content) -> some View {
        content
            .environment(\.lyricInkCovers, covering)
            .overlay(alignment: .topLeading) {
                if let phase, !handedOff {
                    ScrollView {
                        LyricInk(sheet: sheet, phase: phase, font: font)
                            .padding(insets)
                            // Follow the pen down as written lines outgrow the field.
                            .onGeometryChange(for: CGFloat.self) { $0.size.height } action: { _ in
                                guard phase == .writing else { return }
                                withAnimation(reduceMotion ? nil : .smooth(duration: 0.35)) { position.scrollTo(edge: .bottom) }
                            }
                    }
                    .scrollPosition($position)
                    .scrollIndicators(.hidden)
                    .defaultScrollAnchor(.top, for: .alignment)
                    .contentShape(Rectangle())
                    .onTapGesture { if phase == .finished { handOff() } }
                    .task(id: phase) {
                        guard phase == .finished else { return }
                        // Let the last line dry, return to the top where the editor's text begins, then hand back.
                        try? await Task.sleep(for: .seconds(1.3))
                        guard !Task.isCancelled else { return }
                        withAnimation(reduceMotion ? nil : .smooth(duration: 0.6)) { position.scrollTo(edge: .top) }
                        try? await Task.sleep(for: .seconds(reduceMotion ? 0.1 : 0.65))
                        guard !Task.isCancelled else { return }
                        handOff()
                    }
                    .transition(.opacity)
                }
            }
            .animation(reduceMotion ? StudioMotion.reduced : .easeInOut(duration: 0.45), value: covering)
            .onChange(of: phase) { _, phase in
                if phase == .writing || phase == nil { handedOff = false }
                if phase == .writing { position = ScrollPosition(edge: .top) }
            }
    }

    private func handOff() {
        guard !handedOff else { return }
        handedOff = true
        onHandOff()
    }
}

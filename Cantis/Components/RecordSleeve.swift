import SwiftUI

/// Small-format sleeve prints, drawn in the same inks as the studio instruments.
/// Tags choose the print family. The title fixes its composition across launches.
///
/// The genre families came first: synth and driving music print a horizon, lofi and jazz grooves, cinematic music
/// folds. The starters' building blocks follow: piano prints keys, guitar the grooves of a sound hole, bells the
/// bright folds of a chime, drums a brush sweeping a snare head. A take tagged with one of these now prints its
/// family rather than the print its title chose.
///
/// A take with a generated cover passes its file as `cover`: the jacket then shows the cover, keeping the record, its
/// lift and its offset. A cover set while the jacket is on screen develops over the print (`DevelopingCover`); one
/// loaded from disk fades in, or shows at once when it is already decoded.
struct RecordSleeve: View {
    enum Print: CaseIterable {
        case horizon, grooves, folds, keys, brush
    }

    /// The prints a sleeve with no matching tag chooses from by its title: the first three, so adding a family
    /// never moves an untagged recording or sound to a different print.
    private static let titlePrints: [Print] = [.horizon, .grooves, .folds]

    private let printFamily: Print
    private let offset: CGFloat
    var lifted: Bool
    /// Nil draws the plain record. Otherwise the record carries its printed label, which turns at 33⅓ rpm while
    /// this is true, as Library's playing take does.
    var turning: Bool?
    /// The take's generated cover file, or nil for the procedural print.
    var cover: URL?
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.displayScale) private var displayScale
    @State private var loaded: LoadedCover?
    /// The cover the jacket was first shown with. Loading it is not an arrival, so it fades rather than develops.
    @State private var firstCover: URL??
    @State private var pixelSide = 256
    /// Once a cover has shown, the jacket keeps its develop stage so removing the cover fades back to the print.
    @State private var hadCover = false

    private struct LoadedCover {
        let url: URL
        let image: CGImage
        /// The pixel size it was decoded for.
        var side = 0
    }

    init(name: String, tags: [String], lifted: Bool = false, turning: Bool? = nil, cover: URL? = nil) {
        let sum = name.utf8.reduce(0) { ($0 * 31 + Int($1)) % 997 }
        let styles = Set(tags.map { $0.lowercased() })
        if !styles.isDisjoint(with: ["electronic", "synth", "driving"]) {
            printFamily = .horizon
        } else if !styles.isDisjoint(with: ["lofi", "jazz", "intimate"]) {
            printFamily = .grooves
        } else if !styles.isDisjoint(with: ["cinematic", "orchestral", "uplifting"]) {
            printFamily = .folds
        } else if !styles.isDisjoint(with: ["piano", "keys"]) {
            printFamily = .keys
        } else if !styles.isDisjoint(with: ["guitar", "acoustic"]) {
            printFamily = .grooves
        } else if !styles.isDisjoint(with: ["bells", "jingle", "music box"]) {
            printFamily = .folds
        } else if !styles.isDisjoint(with: ["soft drums", "drums", "groove"]) {
            printFamily = .brush
        } else {
            printFamily = Self.titlePrints[sum % Self.titlePrints.count]
        }
        offset = CGFloat(sum % 15) - 7
        self.lifted = lifted
        self.turning = turning
        self.cover = cover
    }

    init(print: Print, lifted: Bool = false) {
        self.printFamily = print
        self.lifted = lifted
        offset = 0
    }

    var body: some View {
        GeometryReader { geometry in
            let side = min(geometry.size.width, geometry.size.height)
            ZStack {
                Circle()
                    .fill(StudioPalette.backdrop)
                    .overlay { Circle().strokeBorder(.white.opacity(0.43), lineWidth: 0.6) }
                    .overlay { Circle().strokeBorder(.white.opacity(0.18), lineWidth: 0.6).padding(side * 0.09) }
                    .overlay { if let turning { SleeveRecordLabel(turning: turning) } }
                    .padding(side * 0.06)
                    .offset(x: lifted ? side * 0.23 : 0)
                art
                    .clipShape(.rect(cornerRadius: side * 0.055))
                .overlay { RoundedRectangle(cornerRadius: side * 0.055).strokeBorder(.white.opacity(0.2), lineWidth: 0.6) }
            }
            .frame(width: side, height: side)
            .animation(reduceMotion ? nil : StudioMotion.panel, value: lifted)
        }
        .aspectRatio(1, contentMode: .fit)
        .accessibilityHidden(true)
        .allowsHitTesting(false)
        .onGeometryChange(for: CGFloat.self, of: { min($0.size.width, $0.size.height) }) { side in
            pixelSide = max(64, Int(side * displayScale))
        }
        .onAppear { if firstCover == nil { firstCover = .some(cover) } }
        .task(id: CoverRequest(url: cover, side: pixelSide)) {
            guard let cover else {
                loaded = nil
                return
            }
            // Decoded already, at this size or larger: a jacket that grows past its decode loads a sharper one.
            if let loaded, loaded.url == cover, TakeCoverImages.bucket(loaded.side) >= TakeCoverImages.bucket(pixelSide) { return }
            hadCover = true
            if let image = await TakeCoverImages.shared.image(cover, side: pixelSide), !Task.isCancelled {
                loaded = LoadedCover(url: cover, image: image, side: pixelSide)
            }
        }
    }

    private struct CoverRequest: Equatable {
        let url: URL?
        let side: Int
    }

    @ViewBuilder private var art: some View {
        if cover == nil && !hadCover {
            procedural
        } else {
            let shown = cover.flatMap { url in
                loaded?.url == url ? loaded
                    : TakeCoverImages.shared.cached(url, side: pixelSide).map { LoadedCover(url: url, image: $0, side: pixelSide) }
            }
            // The cover the jacket opened with only loads; any other has just been made or chosen.
            let opening = shown != nil && shown?.url == firstCover.flatMap { $0 }
            DevelopingCover(cover: shown?.image, coverID: shown?.url, initialArrival: .instant,
                            arrival: opening ? .fade : .develop) {
                procedural
            }
        }
    }

    private var procedural: some View {
        Canvas { context, size in
            context.scaleBy(x: size.width / 100, y: size.height / 100)
            switch printFamily {
            case .horizon: drawHorizon(in: context)
            case .grooves: drawGrooves(in: context)
            case .folds: drawFolds(in: context)
            case .keys: drawKeys(in: context)
            case .brush: drawBrush(in: context)
            }
        }
    }

    private var square: Path { Path(CGRect(x: 0, y: 0, width: 100, height: 100)) }

    private func drawHorizon(in context: GraphicsContext) {
        context.fill(square, with: .color(StudioPalette.cobalt))
        context.fill(Path(ellipseIn: CGRect(x: 48 + offset, y: 17, width: 37, height: 37)), with: .color(.white))
        context.fill(Path(CGRect(x: 0, y: 56, width: 100, height: 44)), with: .color(StudioPalette.backdrop))
        var grid = Path()
        for y in [61, 68, 80, 97] {
            grid.move(to: CGPoint(x: 0, y: y))
            grid.addLine(to: CGPoint(x: 100, y: y))
        }
        for x in stride(from: -65, through: 160, by: 32) {
            grid.move(to: CGPoint(x: 58 + offset, y: 55))
            grid.addLine(to: CGPoint(x: x, y: 105))
        }
        context.stroke(grid, with: .color(StudioPalette.ink), lineWidth: 2)
    }

    private func drawGrooves(in context: GraphicsContext) {
        context.fill(square, with: .color(StudioPalette.pink))
        let center = CGPoint(x: 20 + offset, y: 29)
        func groove(_ radius: CGFloat) -> Path {
            Path(ellipseIn: CGRect(x: center.x - radius, y: center.y - radius, width: 2 * radius, height: 2 * radius))
        }
        context.fill(groove(64), with: .color(StudioPalette.backdrop))
        for radius in [34.0, 41.0, 48.0, 55.0] {
            context.stroke(groove(radius), with: .color(StudioPalette.pink.opacity(0.73)), lineWidth: 1.8)
        }
        context.fill(groove(18), with: .color(.white.opacity(0.9)))
        context.fill(groove(4), with: .color(StudioPalette.backdrop))
    }

    private func drawFolds(in context: GraphicsContext) {
        context.fill(square, with: .color(StudioPalette.paper))
        let vanishingPoint = CGPoint(x: 20 + offset, y: 94)
        for index in 0..<7 {
            let x = CGFloat(index) * 29 - 27
            var fold = Path()
            fold.move(to: vanishingPoint)
            fold.addLine(to: CGPoint(x: x, y: -2))
            fold.addLine(to: CGPoint(x: x + 15, y: -2))
            fold.closeSubpath()
            context.fill(fold, with: .color(index == 3 ? StudioPalette.cobalt : StudioPalette.backdrop))
        }
    }

    /// A run of piano keys under a strip of felt, one key held down in cobalt.
    private func drawKeys(in context: GraphicsContext) {
        context.fill(square, with: .color(StudioPalette.backdrop))
        context.fill(Path(CGRect(x: 0, y: 31, width: 100, height: 3)), with: .color(StudioPalette.pink))
        let width: CGFloat = 15
        let left = -11 + offset
        for index in 0..<8 {
            let key = CGRect(x: left + CGFloat(index) * width, y: 36, width: width - 1.6, height: 66)
            context.fill(Path(roundedRect: key, cornerRadius: 1.4),
                         with: .color(index == 4 ? StudioPalette.cobalt : StudioPalette.paper))
        }
        // Sharps sit between the white keys, in twos and threes: C♯ D♯, then F♯ G♯ A♯.
        for index in 0..<7 where index % 7 != 2 && index % 7 != 6 {
            let sharp = CGRect(x: left + CGFloat(index + 1) * width - 5.2, y: 36, width: 8.8, height: 38)
            context.fill(Path(roundedRect: sharp, cornerRadius: 1.2), with: .color(StudioPalette.backdrop))
        }
    }

    /// A snare head seen from above, a wire brush sweeping across it from a pink handle.
    private func drawBrush(in context: GraphicsContext) {
        context.fill(square, with: .color(StudioPalette.cobalt))
        let center = CGPoint(x: 60 + offset, y: 62)
        let head = Path(ellipseIn: CGRect(x: center.x - 44, y: center.y - 44, width: 88, height: 88))
        context.fill(head, with: .color(StudioPalette.paper))
        context.stroke(head, with: .color(StudioPalette.backdrop), lineWidth: 5)
        // The wires fan from the ferrule across the head, each a little longer than the last.
        let ferrule = CGPoint(x: 24, y: 26)
        var wires = Path()
        for index in 0..<9 {
            let angle = Angle.degrees(12 + Double(index) * 8).radians
            let length = 50 + CGFloat(index) * 1.8
            wires.move(to: ferrule)
            wires.addLine(to: CGPoint(x: ferrule.x + length * cos(angle), y: ferrule.y + length * sin(angle)))
        }
        context.stroke(wires, with: .color(StudioPalette.backdrop), lineWidth: 1.4)
        var handle = Path()
        handle.move(to: CGPoint(x: 0, y: 6))
        handle.addLine(to: ferrule)
        context.stroke(handle, with: .color(StudioPalette.pink), style: StrokeStyle(lineWidth: 7, lineCap: .round))
    }
}

extension View {
    /// The one shadow a printed sleeve casts on the page, shared by the pressing, Sounds' version sleeves and the
    /// sound press.
    func sleeveShadow() -> some View {
        shadow(color: .black.opacity(0.48), radius: 3, x: 3, y: 3)
    }
}

/// A small record's printed label. It turns with the record and coasts to rest when the record stops.
private struct SleeveRecordLabel: View {
    let turning: Bool
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.scenePhase) private var scenePhase
    @State private var platter = Platter()

    var body: some View {
        GeometryReader { proxy in
            let side = min(proxy.size.width, proxy.size.height)
            ZStack {
                Circle().fill(StudioPalette.pink).frame(width: side / 3, height: side / 3)
                mark
            }
            .frame(width: side, height: side)
        }
        .task(id: turning && !reduceMotion) {
            if turning && !reduceMotion {
                platter.set(rpm: Platter.rpm(for: 1), at: .now)
                return
            }
            platter.stop(at: .now)
            let remaining = platter.remainingSpin(at: .now)
            if remaining > 0 { try? await Task.sleep(for: .seconds(remaining)) }
            if !Task.isCancelled { platter.rest() }
        }
    }

    @ViewBuilder private var mark: some View {
        if platter.isIdle {
            VinylLabelMark().rotationEffect(.degrees(platter.angle))
        } else {
            TimelineView(.animation(minimumInterval: 1 / 30, paused: scenePhase == .background)) { context in
                VinylLabelMark().rotationEffect(.degrees(platter.angle(at: context.date)))
            }
        }
    }
}

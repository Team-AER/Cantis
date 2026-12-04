import SwiftUI

/// Small-format sleeve prints, drawn in the same inks as the studio instruments.
/// Tags choose the print family. The title fixes its composition across launches.
struct RecordSleeve: View {
    enum Print: CaseIterable {
        case horizon, grooves, folds
    }

    private let print: Print
    private let offset: CGFloat
    var lifted: Bool
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    init(name: String, tags: [String], lifted: Bool = false) {
        let sum = name.utf8.reduce(0) { ($0 * 31 + Int($1)) % 997 }
        let styles = Set(tags.map { $0.lowercased() })
        if !styles.isDisjoint(with: ["electronic", "synth", "driving"]) {
            print = .horizon
        } else if !styles.isDisjoint(with: ["lofi", "jazz", "intimate"]) {
            print = .grooves
        } else if !styles.isDisjoint(with: ["cinematic", "orchestral", "uplifting"]) {
            print = .folds
        } else {
            print = Print.allCases[sum % Print.allCases.count]
        }
        offset = CGFloat(sum % 15) - 7
        self.lifted = lifted
    }

    init(print: Print, lifted: Bool = false) {
        self.print = print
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
                    .padding(side * 0.06)
                    .offset(x: lifted ? side * 0.23 : 0)
                Canvas { context, size in
                    context.scaleBy(x: size.width / 100, y: size.height / 100)
                    switch print {
                    case .horizon: drawHorizon(in: context)
                    case .grooves: drawGrooves(in: context)
                    case .folds: drawFolds(in: context)
                    }
                }
                .clipShape(.rect(cornerRadius: side * 0.055))
                .overlay { RoundedRectangle(cornerRadius: side * 0.055).strokeBorder(.white.opacity(0.2), lineWidth: 0.6) }
            }
            .frame(width: side, height: side)
            .animation(reduceMotion ? nil : .spring(duration: 0.36, bounce: 0.12), value: lifted)
        }
        .aspectRatio(1, contentMode: .fit)
        .accessibilityHidden(true)
        .allowsHitTesting(false)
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
        let paper = Color(white: 0.91)
        context.fill(square, with: .color(paper))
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
}

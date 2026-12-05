import SwiftUI

struct MobileMixTimingView: View {
    private enum Boundary { case start, end }

    let track: MixTrack
    let mix: MobileMixStudio
    @Environment(\.dismiss) private var dismiss
    @State private var start: String
    @State private var end: String
    @State private var offset: String
    @State private var error: String?
    @State private var draggingBoundary: Boundary?

    init(track: MixTrack, mix: MobileMixStudio) {
        self.track = track
        self.mix = mix
        let format = Self.format
        _start = State(initialValue: track.trimStart.formatted(format))
        _end = State(initialValue: track.trimEnd.formatted(format))
        _offset = State(initialValue: track.offset.formatted(format))
    }

    private static let format = FloatingPointFormatStyle<Double>.number.grouping(.never).precision(.fractionLength(0...10))

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    sourceWaveform
                } header: {
                    Text(track.name)
                }
                Section {
                    field("Trim in", value: $start)
                    field("Trim out", value: $end)
                } header: {
                    Text("Trim")
                } footer: {
                    Text("Source duration \(track.sourceDuration.formatted(.number.precision(.fractionLength(0...2)))) s")
                }
                Section("Position") {
                    field("Timeline start", value: $offset)
                }
                if let error { Text(error).foregroundStyle(.red) }
            }
            .navigationTitle("Trim and position")
            .navigationBarTitleDisplayMode(.inline)
            .scrollDismissesKeyboard(.interactively)
            .scrollContentBackground(.hidden)
            .background(StudioPalette.backdrop)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) { Button("Cancel") { dismiss() } }
                ToolbarItem(placement: .confirmationAction) { Button("Apply", action: apply) }
            }
        }
    }

    private var sourceWaveform: some View {
        var source = track
        source.trimStart = 0
        source.trimEnd = track.sourceDuration
        source.offset = 0
        return GeometryReader { bounds in
            let width = bounds.size.width
            let span = trimRange
            let first = span.lowerBound / track.sourceDuration * width
            let last = span.upperBound / track.sourceDuration * width
            ZStack(alignment: .leading) {
                MobileMixWaveform(track: source, duration: track.sourceDuration, tint: StudioPalette.ink)
                Canvas { context, size in
                    let left = CGRect(x: 0, y: 0, width: first, height: size.height)
                    let right = CGRect(x: last, y: 0, width: width - last, height: size.height)
                    context.fill(Path(left), with: .color(.black.opacity(0.63)))
                    context.fill(Path(right), with: .color(.black.opacity(0.63)))
                }
                trimHandle(at: first, width: width)
                trimHandle(at: last, width: width)
            }
            .clipShape(RoundedRectangle(cornerRadius: 8))
            .contentShape(Rectangle())
            .gesture(DragGesture(minimumDistance: 0)
                .onChanged { value in adjustTrim(to: value.location.x, width: width) }
                .onEnded { _ in draggingBoundary = nil })
        }
        .frame(height: 72)
        .accessibilityHidden(true)
    }

    private var trimRange: ClosedRange<Double> {
        let limit = track.sourceDuration
        let parser = Self.format.parseStrategy
        let lower = (try? parser.parse(start)).flatMap { $0.isFinite ? $0 : nil } ?? track.trimStart
        let upper = (try? parser.parse(end)).flatMap { $0.isFinite ? $0 : nil } ?? track.trimEnd
        let first = max(0, min(limit, lower))
        return first...max(first, min(limit, upper))
    }

    private func trimHandle(at x: CGFloat, width: CGFloat) -> some View {
        RoundedRectangle(cornerRadius: 2)
            .fill(StudioPalette.pink)
            .frame(width: 4)
            .offset(x: max(0, min(width - 4, x - 2)))
            .allowsHitTesting(false)
    }

    private func adjustTrim(to x: CGFloat, width: CGFloat) {
        guard width > 0 else { return }
        let limit = track.sourceDuration
        let position = min(1, max(0, x / width)) * limit
        let span = trimRange
        let minimum = 1 / MixSessionStore.sampleRate
        let snapped = Double(MixSessionStore.frame(position)) * minimum

        if draggingBoundary == nil {
            draggingBoundary = abs(position - span.lowerBound) <= abs(position - span.upperBound) ? .start : .end
        }
        if draggingBoundary == .start {
            start = max(0, min(span.upperBound - minimum, snapped)).formatted(Self.format)
        } else {
            end = min(limit, max(span.lowerBound + minimum, snapped)).formatted(Self.format)
        }
    }

    private func field(_ name: String, value: Binding<String>) -> some View {
        HStack {
            Text(name)
            TextField(name, text: value)
                .keyboardType(.decimalPad)
                .multilineTextAlignment(.trailing)
            Text("s").foregroundStyle(.secondary)
                .accessibilityLabel("seconds")
        }
    }

    private func apply() {
        let parser = Self.format.parseStrategy
        guard let first = try? parser.parse(start), let last = try? parser.parse(end), let position = try? parser.parse(offset),
              first.isFinite, last.isFinite, position.isFinite else {
            error = "Enter each time in seconds."
            return
        }
        let duration = track.sourceDuration
        let preciseEnd = abs(duration - last) < 0.000_000_000_1 ? duration : last
        guard first >= 0, preciseEnd > first, preciseEnd <= duration, position >= 0 else {
            error = "Set trim in before trim out, within the source duration. Timeline start must be zero or later."
            return
        }
        do {
            try mix.setTiming(track.id, start: first, end: preciseEnd, offset: position)
            dismiss()
        } catch { self.error = error.localizedDescription }
    }
}


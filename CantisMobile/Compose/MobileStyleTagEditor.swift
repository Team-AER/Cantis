import SwiftUI

/// Style tags as removable chips with an add field and a few suggestions.
/// Reads and writes the draft's comma-separated `tagsText`, so presets, takes and requests are unchanged.
struct MobileStyleTagEditor: View {
    @Binding var tags: [String]
    /// Lives on the studio so Generate, ⌘↩ and collapsing the section can commit it.
    @Binding var pending: String
    var focus: FocusState<MobileComposeField?>.Binding
    /// Turns `pending` into tags in the draft.
    let commit: () -> Void
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    /// Simple instrumental building blocks first; the four not yet chosen show.
    private static let suggestions = ["piano", "guitar", "soft drums", "bells", "bass", "strings",
                                      "gentle", "calm", "warm", "ambient"]

    private var available: [String] {
        let chosen = Set(tags.map { $0.lowercased() })
        return Self.suggestions.filter { !chosen.contains($0) }.prefix(4).map { $0 }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            MobileFlowLayout(spacing: 8) {
                ForEach(tags, id: \.self) { tag in chip(tag) }
                addField
            }
            .padding(8)
            .frame(maxWidth: .infinity, minHeight: 44, alignment: .leading)
            // The box always takes the height its rows need. Offered less, a frame with only a minimum height took
            // the offer, and a second row of tags spilled over the heading and the suggestions.
            .fixedSize(horizontal: false, vertical: true)
            .background(StudioPalette.panel, in: .rect(cornerRadius: 9))
            .overlay {
                RoundedRectangle(cornerRadius: 9)
                    .strokeBorder(focus.wrappedValue == .tags ? StudioPalette.ink : StudioPalette.rule)
                    .allowsHitTesting(false)
            }
            if !available.isEmpty {
                MobileFlowLayout(spacing: 8) {
                    Text("Try")
                        .font(.footnote)
                        .foregroundStyle(.secondary)
                        .frame(minHeight: 44)
                        .accessibilityHidden(true)
                    ForEach(available, id: \.self) { suggestion in
                        Button { add(suggestion) } label: {
                            Label(suggestion, systemImage: "plus")
                                .font(.footnote.weight(.medium))
                                .padding(.horizontal, 12)
                                .frame(minHeight: 44)
                                .contentShape(Capsule())
                        }
                        .buttonStyle(.plain)
                        .foregroundStyle(StudioPalette.ink)
                        .overlay { Capsule().strokeBorder(StudioPalette.rule).padding(.vertical, 6).allowsHitTesting(false) }
                        .hoverEffect(.highlight)
                        .accessibilityLabel("Add style tag \(suggestion)")
                    }
                }
            }
        }
        .onChange(of: focus.wrappedValue) { old, new in
            if old == .tags, new != .tags { commitPending() }
        }
        .onDisappear { commitPending() }
    }

    private func chip(_ tag: String) -> some View {
        HStack(spacing: 2) {
            Text(tag)
                .font(.subheadline.weight(.medium))
                .padding(.leading, 12)
            Button { remove(tag) } label: {
                Image(systemName: "xmark")
                    .font(.caption2.weight(.bold))
                    .frame(width: 44, height: 44)
                    .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .foregroundStyle(.secondary)
            .accessibilityLabel("Remove \(tag)")
        }
        .background(.white.opacity(0.10), in: Capsule().inset(by: 4))
        .frame(minHeight: 44)
        .accessibilityElement(children: .contain)
        .accessibilityLabel(tag)
    }

    private var addField: some View {
        TextField("Add style tag", text: $pending, prompt: Text(tags.isEmpty ? "Add a style, like gentle" : "Add"))
            .font(.subheadline)
            .textInputAutocapitalization(.never)
            .autocorrectionDisabled()
            .submitLabel(.done)
            .focused(focus, equals: .tags)
            .frame(minWidth: 96, minHeight: 44)
            .fixedSize(horizontal: true, vertical: false)
            .padding(.horizontal, 6)
            .onSubmit {
                commitPending()
                // Keep the field open for the next tag.
                focus.wrappedValue = .tags
            }
            .onChange(of: pending) { _, text in
                // A typed or pasted comma completes a tag, as it did in the plain field.
                if text.contains(",") || text.contains("\n") { commitPending() }
            }
            .accessibilityIdentifier("compose-tag-field")
    }

    private func commitPending() {
        guard !pending.isEmpty else { return }
        withAnimation(reduceMotion ? nil : MobileStudioMotion.quick) { commit() }
    }

    private func add(_ tag: String) {
        guard !tags.contains(where: { $0.caseInsensitiveCompare(tag) == .orderedSame }) else { return }
        withAnimation(reduceMotion ? nil : MobileStudioMotion.quick) { tags.append(tag) }
    }

    private func remove(_ tag: String) {
        withAnimation(reduceMotion ? nil : MobileStudioMotion.quick) { tags.removeAll { $0 == tag } }
        AccessibilityNotification.Announcement("Removed \(tag)").post()
    }
}

/// Wraps its children onto as many rows as the width needs.
struct MobileFlowLayout: Layout {
    var spacing: CGFloat = 8

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        let rows = arrange(width: proposal.width ?? .infinity, subviews: subviews)
        let width = rows.map(\.width).max() ?? 0
        let height = rows.map(\.height).reduce(0, +) + spacing * CGFloat(max(0, rows.count - 1))
        return CGSize(width: proposal.width ?? width, height: height)
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        var y = bounds.minY
        for row in arrange(width: bounds.width, subviews: subviews) {
            var x = bounds.minX
            for index in row.indices {
                let size = subviews[index].sizeThatFits(.init(width: bounds.width, height: nil))
                subviews[index].place(at: CGPoint(x: x, y: y + (row.height - size.height) / 2),
                                      proposal: .init(width: min(size.width, bounds.width), height: size.height))
                x += min(size.width, bounds.width) + spacing
            }
            y += row.height + spacing
        }
    }

    private struct Row {
        var indices: [Int] = []
        var width: CGFloat = 0
        var height: CGFloat = 0
    }

    private func arrange(width: CGFloat, subviews: Subviews) -> [Row] {
        var rows: [Row] = []
        var row = Row()
        for index in subviews.indices {
            let size = subviews[index].sizeThatFits(.init(width: width.isFinite ? width : nil, height: nil))
            let itemWidth = min(size.width, width)
            let needed = row.indices.isEmpty ? itemWidth : row.width + spacing + itemWidth
            if !row.indices.isEmpty && needed > width {
                rows.append(row)
                row = Row()
            }
            row.width = row.indices.isEmpty ? itemWidth : row.width + spacing + itemWidth
            row.height = max(row.height, size.height)
            row.indices.append(index)
        }
        if !row.indices.isEmpty { rows.append(row) }
        return rows
    }
}

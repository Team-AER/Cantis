import SwiftUI

struct TagEditorView: View {
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    let tags: [String]
    @Binding var draftTag: String
    var onAddTag: (String) -> Void
    var onRemoveTag: (String) -> Void
    /// The heading above the chips. Without one (as in Record) "Add your own" joins the end of the chips.
    var title: String? = "Style & instruments"
    /// The styles offered, first `collapsedCount` of them until More styles opens the rest.
    var suggestions: [String] = AppConstants.suggestedTags
    var collapsedCount = 7
    @State private var allStyles = false
    @State private var addingTag = false
    @FocusState private var editingTag: Bool

    private var visibleTags: [String] {
        let shown = allStyles ? suggestions : Array(suggestions.prefix(collapsedCount))
        return shown + tags.filter { !shown.contains($0) }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 11) {
            if let title {
                HStack {
                    Text(title)
                        .font(.title3.weight(.semibold))
                        .accessibilityAddTraits(.isHeader)
                    Spacer()
                    addYourOwn
                }
            }
            StyleTagLayout(spacing: 6) {
                ForEach(visibleTags, id: \.self) { tag in
                    TagChip(tag: tag, selected: tags.contains(tag)) {
                        if tags.contains(tag) { onRemoveTag(tag) } else { onAddTag(tag) }
                    }
                    .transition(.opacity)
                }
                Button {
                    allStyles.toggle()
                } label: {
                    HStack(spacing: 5) {
                        Text(allStyles ? "Fewer styles" : "More styles")
                        Image(systemName: "chevron.down")
                            .font(.system(size: 8, weight: .bold))
                            .rotationEffect(.degrees(allStyles ? 180 : 0))
                    }
                    .padding(.horizontal, 6).frame(minHeight: 27).contentShape(.rect)
                }
                .font(.caption.weight(.medium))
                .foregroundStyle(.secondary)
                .buttonStyle(.plain)
                if title == nil {
                    addYourOwn.font(.caption.weight(.medium)).frame(minHeight: 27)
                }
            }
            .animation(reduceMotion ? nil : StudioMotion.quick, value: allStyles)
            .animation(reduceMotion ? nil : StudioMotion.quick, value: tags)
        }
        .padding(.vertical, 5)
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private var addYourOwn: some View {
        Button { addingTag = true } label: {
            Label("Add your own", systemImage: "plus")
        }
        .buttonStyle(.borderless)
        .foregroundStyle(StudioPalette.ink)
        .popover(isPresented: $addingTag) {
            VStack(alignment: .leading, spacing: 10) {
                Text("Add a style or instrument").font(.headline)
                HStack {
                    TextField("Genre, instrument, or mood", text: $draftTag)
                        .focused($editingTag)
                        .onSubmit(addDraftTag)
                    Button("Add", action: addDraftTag)
                        .disabled(draftTag.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                }
            }
            .padding(14).frame(width: 245)
            .onAppear { editingTag = true }
        }
    }

    private func addDraftTag() {
        let value = draftTag.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !value.isEmpty else { return }
        onAddTag(value)
        draftTag = ""
        addingTag = false
    }
}

/// Keeps style choices in reading order when the player reduces the editor width.
private struct StyleTagLayout: Layout {
    let spacing: CGFloat

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        positions(width: proposal.width ?? .infinity, subviews: subviews).size
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        let layout = positions(width: bounds.width, subviews: subviews)
        for (subview, rect) in zip(subviews, layout.frames) {
            subview.place(at: CGPoint(x: bounds.minX + rect.minX, y: bounds.minY + rect.minY),
                          proposal: ProposedViewSize(rect.size))
        }
    }

    private func positions(width: CGFloat, subviews: Subviews) -> (frames: [CGRect], size: CGSize) {
        var frames: [CGRect] = []
        var x: CGFloat = 0
        var y: CGFloat = 0
        var rowHeight: CGFloat = 0
        var maxX: CGFloat = 0
        for subview in subviews {
            let intrinsic = subview.sizeThatFits(.unspecified)
            let size = intrinsic.width <= width ? intrinsic : subview.sizeThatFits(ProposedViewSize(width: width, height: nil))
            if x > 0 && x + size.width > width {
                x = 0
                y += rowHeight + spacing
                rowHeight = 0
            }
            frames.append(CGRect(origin: CGPoint(x: x, y: y), size: size))
            x += size.width
            maxX = max(maxX, x)
            x += spacing
            rowHeight = max(rowHeight, size.height)
        }
        return (frames, CGSize(width: width.isFinite ? width : maxX, height: y + rowHeight))
    }
}

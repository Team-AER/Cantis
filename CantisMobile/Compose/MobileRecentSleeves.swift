import SwiftUI

/// A short row of small printed sleeves that Compose offers inline: recent recordings in an empty
/// audio slot, and recent takes beside the brief on iPad.
struct MobileRecentSleeves<Item: Identifiable>: View {
    let title: String
    let items: [Item]
    let name: (Item) -> String
    let tags: (Item) -> [String]
    let hint: String
    let choose: (Item) -> Void
    @Environment(\.dynamicTypeSize) private var typeSize

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(title)
                .font(.footnote.weight(.semibold))
                .foregroundStyle(.secondary)
                .accessibilityAddTraits(.isHeader)
            ScrollView(.horizontal) {
                HStack(alignment: .top, spacing: 12) {
                    ForEach(items) { item in sleeve(item) }
                }
            }
            .scrollIndicators(.hidden)
            .scrollClipDisabled()
        }
    }

    private func sleeve(_ item: Item) -> some View {
        let name = name(item)
        return Button { choose(item) } label: {
            VStack(alignment: .leading, spacing: 6) {
                RecordSleeve(name: name, tags: tags(item))
                    .frame(width: 64, height: 64)
                Text(name)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .lineLimit(typeSize.isAccessibilitySize ? 2 : 1)
            }
            .frame(width: typeSize.isAccessibilitySize ? 132 : 76, alignment: .leading)
            .contentShape(Rectangle())
        }
        .buttonStyle(MobileJacketButtonStyle())
        .accessibilityLabel(name)
        .accessibilityHint(hint)
    }
}

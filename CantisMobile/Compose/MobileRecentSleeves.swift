import SwiftUI

/// A short row of printed sleeves that Compose offers: small, inline, for recent recordings in an empty audio slot,
/// and as a section of its own for recent takes under the brief on iPad, set like the preset shelf beside it.
struct MobileRecentSleeves<Item: Identifiable>: View {
    enum Style { case inline, section }

    let title: String
    var style: Style = .inline
    let items: [Item]
    let name: (Item) -> String
    let tags: (Item) -> [String]
    let hint: String
    let choose: (Item) -> Void
    @Environment(\.dynamicTypeSize) private var typeSize

    var body: some View {
        VStack(alignment: .leading, spacing: style == .section ? 13 : 8) {
            Group {
                if style == .section {
                    Text(title).font(.system(.title2, design: .serif).italic())
                } else {
                    Text(title).font(.footnote.weight(.semibold)).foregroundStyle(.secondary)
                }
            }
            .accessibilityAddTraits(.isHeader)
            ScrollView(.horizontal) {
                HStack(alignment: .top, spacing: style == .section ? 16 : 12) {
                    ForEach(items) { item in sleeve(item) }
                }
            }
            .scrollIndicators(.hidden)
            // Small inline sleeves may lift past the row; a section keeps to its column, fading out at its edge so
            // the row reads as scrolling on rather than running under the column beside it.
            .scrollClipDisabled(style == .inline)
            .mask {
                if style == .section {
                    LinearGradient(stops: [.init(color: .black, location: 0), .init(color: .black, location: 0.9),
                                           .init(color: .black.opacity(0), location: 1)],
                                   startPoint: .leading, endPoint: .trailing)
                        .padding(.vertical, -12)
                } else {
                    Rectangle().padding(-40)
                }
            }
        }
    }

    private func sleeve(_ item: Item) -> some View {
        let name = name(item)
        return Button { choose(item) } label: {
            if style == .section {
                VStack(alignment: .leading, spacing: 8) {
                    RecordSleeve(name: name, tags: tags(item))
                        .frame(width: 104, height: 104)
                    Text(name)
                        .font(.subheadline)
                        .lineLimit(2, reservesSpace: true)
                        .fixedSize(horizontal: false, vertical: true)
                }
                .frame(width: typeSize.isAccessibilitySize ? 150 : 104, alignment: .leading)
                .contentShape(Rectangle())
            } else {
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
        }
        .buttonStyle(MobileJacketButtonStyle())
        .accessibilityLabel(name)
        .accessibilityHint(hint)
    }
}

import SwiftUI

/// A sound on a phone's shelf: its sleeve, name, recordings and models, and where it is. A sound only in iCloud
/// offers its download in place.
struct MobileSoundRow: View {
    let shelf: MobileSoundShelf
    let sound: SoundProject
    let open: () -> Void
    @ScaledMetric(relativeTo: .title3) private var sleeveHeight: CGFloat = 50
    @Environment(\.dynamicTypeSize) private var typeSize

    var body: some View {
        let place = shelf.place(of: sound)
        let summary = MobileSoundShelf.summary(of: sound, place: place, note: shelf.note(of: sound.id))
        HStack(spacing: 6) {
            Button(action: open) {
                // At accessibility sizes the name takes the row's width under its sleeve.
                let layout = typeSize.isAccessibilitySize
                    ? AnyLayout(VStackLayout(alignment: .leading, spacing: 8)) : AnyLayout(HStackLayout(spacing: 12))
                layout {
                    MobileSoundSleeve(name: sound.name, out: 0.5)
                        .frame(height: typeSize.isAccessibilitySize ? 56 : sleeveHeight)
                    VStack(alignment: .leading, spacing: 3) {
                        Text(sound.name)
                            .font(.system(.title3, design: .serif).italic())
                            .lineLimit(typeSize.isAccessibilitySize ? nil : 2)
                            .fixedSize(horizontal: false, vertical: true)
                        Text(summary)
                            .font(.footnote)
                            .foregroundStyle(.secondary)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                    Spacer(minLength: 0)
                }
                .padding(.vertical, typeSize.isAccessibilitySize ? 10 : 0)
                .frame(maxWidth: .infinity, minHeight: 84, alignment: .leading)
                .contentShape(Rectangle())
            }
            .buttonStyle(MobileJacketButtonStyle())
            .accessibilityElement(children: .ignore)
            .accessibilityLabel("\(sound.name), \(summary)")
            .accessibilityValue(MobileSoundPlaceMark.label(place))
            .accessibilityHint("Opens the sound.")
            .accessibilityIdentifier("sound-row-\(sound.name)")
            MobileSoundPlaceControl(shelf: shelf, sound: sound, place: place)
        }
        .padding(.vertical, 4)
        .overlay(alignment: .top) { Rectangle().fill(StudioPalette.rule).frame(height: 0.5) }
    }
}

/// The mark beside a sound. Only in iCloud, it is the download button.
struct MobileSoundPlaceControl: View {
    let shelf: MobileSoundShelf
    let sound: SoundProject
    let place: MobileSoundPlace
    @State private var failure: String?

    var body: some View {
        if case .inCloud(let bytes) = place {
            Button {
                Task { failure = await shelf.downloadKept(sound) }
            } label: {
                MobileSoundPlaceMark(place, size: 22)
                    .frame(width: 44, height: 44)
                    .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .hoverEffect(.highlight)
            .accessibilityLabel(bytes.map { "Download \(sound.name), \(StorageMeter.format($0))" } ?? "Download \(sound.name)")
            .accessibilityIdentifier("sound-download-\(sound.name)")
            .soundFailureAlert($failure)
        } else {
            MobileSoundPlaceMark(place, size: 20)
                .frame(width: 22, height: 44)
                .accessibilityHidden(true)
        }
    }
}

extension MobileSoundPlaceMark {
    static func label(_ place: MobileSoundPlace) -> String {
        switch place {
        case .here: "On this \(MobileSoundShelf.deviceName)"
        case .getting: "Downloading"
        case .inCloud: "In iCloud"
        case .away: "In iCloud. Turn on iCloud to get it"
        case .sending: "Sending to iCloud"
        case .failed(let reason): reason
        }
    }
}

/// The shelf as a row of sleeves on a wide iPad window. The chosen sound's record slides further out, and its page
/// opens beneath the shelf.
struct MobileSoundGrid: View {
    let shelf: MobileSoundShelf
    let selected: UUID?
    let select: (UUID) -> Void
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        LazyVGrid(columns: [GridItem(.adaptive(minimum: 128, maximum: 190), spacing: 20, alignment: .topLeading)],
                  alignment: .leading, spacing: 22) {
            ForEach(shelf.sounds) { sound in
                cell(sound)
            }
        }
        .animation(reduceMotion ? MobileStudioMotion.fade : MobileStudioMotion.panel, value: selected)
    }

    private func cell(_ sound: SoundProject) -> some View {
        let place = shelf.place(of: sound)
        let chosen = sound.id == selected
        return Button { select(sound.id) } label: {
            VStack(alignment: .leading, spacing: 6) {
                MobileSoundSleeve(name: sound.name, out: chosen ? 0.5 : 0.3, turning: chosen)
                    .overlay(alignment: .topTrailing) {
                        MobileSoundPlaceMark(place, size: 20)
                            .padding(5)
                            .background(StudioPalette.backdrop.opacity(0.7), in: Circle())
                    }
                    .padding(.bottom, 4)
                Text(sound.name)
                    .font(.system(.title3, design: .serif).italic())
                    .lineLimit(2)
                Text(Self.caption(sound, place: place, note: shelf.note(of: sound.id)))
                    .font(.footnote)
                    .foregroundStyle(.secondary)
                    .contentTransition(.numericText())
                Capsule()
                    .fill(chosen ? StudioPalette.ink : .clear)
                    .frame(width: 28, height: 3)
                    .padding(.top, 2)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .contentShape(Rectangle())
        }
        .buttonStyle(MobileJacketButtonStyle())
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("\(sound.name), \(Self.caption(sound, place: place, note: shelf.note(of: sound.id))), \(MobileSoundPlaceMark.label(place))")
        .accessibilityAddTraits(chosen ? .isSelected : [])
        .accessibilityIdentifier("sound-row-\(sound.name)")
    }

    /// "6 recordings", or how far its download has got, or what it would take from iCloud.
    static func caption(_ sound: SoundProject, place: MobileSoundPlace, note: MobileSoundNote? = nil) -> String {
        if let note { return note.shortLine.prefix(1).uppercased() + note.shortLine.dropFirst() }
        switch place {
        case let .getting(_, received, total) where total > 0:
            return "\(StorageMeter.format(received)) of \(StorageMeter.format(total))"
        case .inCloud(let bytes?), .away(let bytes?):
            return "\(StorageMeter.format(bytes)) in iCloud"
        default:
            return sound.clips.count == 1 ? "1 recording" : "\(sound.clips.count) recordings"
        }
    }
}

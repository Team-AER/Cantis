import SwiftData
import SwiftUI

/// The Record room: record an idea, trim it, and hear it reimagined as a finished take, all on one page. The
/// recording and the earlier recordings sit on the left; the brief and the take on the desk at the right. In a narrow
/// window the desk follows beneath.
struct RecordRoomView: View {
    let room: RecordRoomViewModel
    let showSetup: () -> Void
    let addToMix: (GeneratedTrack) -> Void
    let showInLibrary: (UUID) -> Void

    @Environment(RecordingLibraryViewModel.self) private var recordings
    @Environment(\.modelContext) private var modelContext
    @Environment(\.appearsActive) private var appearsActive
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var visible = false
    @State private var width: CGFloat = 1100

    /// Below this width the desk moves beneath the recording.
    private static let twoColumns: CGFloat = 940

    var body: some View {
        Group {
            if width >= Self.twoColumns {
                HStack(spacing: 0) {
                    ScrollView { recordingSide.padding(.vertical, 20) }
                        .frame(width: min(620, width * 0.56))
                    Rectangle().fill(StudioPalette.rule).frame(width: 1).accessibilityHidden(true)
                    ScrollView { desk.padding(.vertical, 20) }
                        .frame(maxWidth: .infinity)
                        .background(StudioPalette.panel)
                }
            } else {
                ScrollViewReader { scroller in
                    ScrollView {
                        VStack(alignment: .leading, spacing: 0) {
                            recordingSide.padding(.vertical, 20)
                            Rectangle().fill(StudioPalette.rule).frame(height: 1).accessibilityHidden(true)
                            desk.padding(.vertical, 20)
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .background(StudioPalette.panel)
                        }
                    }
                    // The desk is below the fold here: a render starting or a take arriving brings its card into view.
                    .onChange(of: room.isRendering) { _, rendering in
                        if rendering { reveal(scroller) }
                    }
                    .onChange(of: room.take?.id) { _, id in
                        if id != nil { reveal(scroller) }
                    }
                }
            }
        }
        .background(StudioPalette.backdrop)
        .environment(room.draft)
        .onGeometryChange(for: CGFloat.self) { $0.size.width } action: { width = $0 }
        .onAppear {
            visible = true
            room.context = modelContext
            room.libraryChanged()
        }
        .onDisappear {
            visible = false
            room.recorder.stopMonitoring()
            // Nothing on another page shows this recording or its playback, so they stop here; a recording is kept.
            if room.isRecording { room.stopRecording() }
            room.stopListening()
        }
        .task { if !recordings.loaded { await recordings.reload() } }
        // The input opens only while the page is on screen in the active window.
        .task(id: visible && appearsActive) {
            guard room.monitors else { return }
            if visible && appearsActive { await room.recorder.startMonitoring() } else { room.recorder.stopMonitoring() }
        }
        .onChange(of: recordings.recordings) { _, _ in room.libraryChanged() }
    }

    private var recordingSide: some View {
        VStack(alignment: .leading, spacing: 16) {
            StudioMasthead(lead: "Record", accent: "room.") {
                Text("Hum, sing or play an idea, then hear it as a finished track.")
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            } artwork: {
                RecordRoomDisc(room: room)
            }
            .frame(minHeight: 0)
            RecordingCard(room: room, showInLibrary: showInLibrary)
            RecordControl(room: room)
            EarlierRecordings(room: room)
        }
        .padding(.horizontal, 28)
    }

    private var desk: some View {
        ReimagineDesk(room: room, showSetup: showSetup, addToMix: addToMix)
            .padding(.horizontal, 28)
    }

    private func reveal(_ scroller: ScrollViewProxy) {
        withAnimation(reduceMotion ? StudioMotion.reduced : StudioMotion.travel) {
            scroller.scrollTo(TakeCard.anchor, anchor: .bottom)
        }
    }
}

/// The masthead's disc: blank until an idea is cut, turning with its cutter down while recording, its label turning
/// on its own while a take renders.
private struct RecordRoomDisc: View {
    let room: RecordRoomViewModel

    private var progress: Double {
        let limit = room.recorder.limit
        guard limit > 0 else { return 0 }
        if room.isRecording { return room.recorder.elapsed / limit }
        return (room.recording?.duration ?? 0) / limit
    }

    private var turning: Bool { room.isRecording || room.isRendering }

    var body: some View {
        TimelineView(.animation(minimumInterval: 1.0 / 60, paused: !turning)) { context in
            // The clock wraps every three seconds (a whole turn of the label), so the angle stays precise.
            RecordDisc(progress: progress, isCutting: room.isRecording,
                       seconds: context.date.timeIntervalSinceReferenceDate.truncatingRemainder(dividingBy: 3))
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .trailing)
    }
}

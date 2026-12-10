import SwiftUI

/// The Record room: record an idea, review and trim it, write what it should become, and hear the take beside it.
///
/// A phone shows one stage at a time: ready or recording under the masthead, then the recording with its brief and
/// Reimagine along the foot, then the take. A wide iPad window keeps the recording on the left and the brief and
/// the take on the right, with the gutter on the hinge of a half-open iPhone Duo, as Compose does.
struct MobileRecordView: View {
    @Bindable var room: MobileRecordRoom
    let openModels: () -> Void
    let showRecordings: () -> Void
    let addToMix: (URL) -> Void

    @Environment(\.horizontalSizeClass) private var width
    @Environment(\.dynamicTypeSize) private var typeSize
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.scenePhase) private var scenePhase
    @Environment(\.mobileFoldLine) private var foldLine
    @FocusState private var editing: MobileComposeField?
    @State private var visible = false
    /// This window, for the room that every window shares.
    @State private var scene = UUID()
    @State private var mastheadHeight: CGFloat = 100

    private var compact: Bool { width != .regular }
    private var recording: Bool { room.recorder.isRecording }
    private static let columnGap: CGFloat = 30

    private func usesColumns(_ size: CGSize) -> Bool {
        !compact && size.width >= 686 && !typeSize.isAccessibilitySize
    }

    var body: some View {
        GeometryReader { geometry in
            let columns = usesColumns(geometry.size)
            ScrollView {
                VStack(alignment: .leading, spacing: compact ? 18 : 24) {
                    if columns {
                        masthead
                        rule
                        twoColumns(in: geometry)
                    } else {
                        phone(in: geometry)
                    }
                }
                .padding(.top, compact ? 6 : 10)
                .padding(.bottom, 32)
                .padding(.horizontal, compact ? 20 : 28)
                .frame(maxWidth: 1080)
                .frame(maxWidth: .infinity, alignment: .top)
                .animation(reduceMotion ? MobileStudioMotion.fade : StudioMotion.layout, value: room.stage)
            }
            .scrollDismissesKeyboard(.interactively)
            .scrollDisabled(recording && !columns)
            .studioScrollEdge("Record", revealAfter: mastheadHeight * 0.8)
            .safeAreaBar(edge: .bottom, spacing: 0) {
                // At accessibility sizes the bar would take most of the screen, so it closes the page instead.
                if !columns && room.stage == .review && !typeSize.isAccessibilitySize {
                    MobileRecordReimagineBar(room: room, openModels: openModels)
                        // The page's own margins and width, so the bar lines up with the cards above it.
                        .padding(.horizontal, compact ? 20 : 28)
                        .frame(maxWidth: 1080)
                        .frame(maxWidth: .infinity)
                        .padding(.top, 10)
                        .padding(.bottom, 6)
                        .background(alignment: .top) {
                            // The page passes under the bar softly and never shows through its words.
                            VStack(spacing: 0) {
                                LinearGradient(colors: [StudioPalette.backdrop.opacity(0), StudioPalette.backdrop],
                                               startPoint: .top, endPoint: .bottom)
                                    .frame(height: 18)
                                StudioPalette.backdrop
                            }
                            .padding(.top, -18)
                            .allowsHitTesting(false)
                        }
                        .transition(MobileStatusPillMotion.transition(reduceMotion: reduceMotion))
                }
            }
            .scrollEdgeEffectStyle(.soft, for: .bottom)
        }
        .background(StudioPalette.backdrop)
        .navigationTitle("Record")
        .navigationBarTitleDisplayMode(.inline)
        .toolbar(.hidden, for: .navigationBar)
        .safeAreaInset(edge: .bottom, alignment: .trailing, spacing: 0) {
            if editing != nil {
                Button("Done") { editing = nil }
                    .buttonStyle(MobileStudioButtonStyle(.secondary))
                    .padding(.horizontal, compact ? 20 : 28)
                    .padding(.vertical, 6)
            }
        }
        .onAppear { visible = true }
        .onDisappear {
            // At once, not from a task: a view that has gone has its tasks cancelled.
            visible = false
            editing = nil
            room.leave(scene)
        }
        .onChange(of: scenePhase) { _, phase in
            switch phase {
            case .background: room.leave(scene)
            case .inactive: room.deactivate(scene)
            default: break
            }
        }
        .task(id: Presence(visible: visible, active: scenePhase == .active, stage: room.stage,
                           rendering: room.studio.active != nil, audible: room.isAudible())) {
            guard visible, scenePhase != .background else { return }
            await room.arrive(scene, active: scenePhase == .active)
            if !room.isRendering { room.acknowledgeTake() }
        }
        .task(id: room.studio.recordingsRevision) { await room.refresh() }
        .onChange(of: room.take?.status) { _, _ in
            room.takeChanged()
            if visible { room.acknowledgeTake() }
        }
        .onChange(of: room.player.currentTime) { room.previewTick() }
        .sensoryFeedback(.start, trigger: recording) { _, now in now }
        .sensoryFeedback(.stop, trigger: recording) { was, now in was && !now }
        .sensoryFeedback(.error, trigger: failure) { _, now in now != nil }
        .sensoryFeedback(.success, trigger: room.recording?.id) { was, now in was == nil && now != nil && room.keeping }
        .onChange(of: failure) { _, words in
            if let words { AccessibilityNotification.Announcement(words).post() }
        }
    }

    /// The recorder's own failure, said once.
    private var failure: String? {
        if case .failed(let words) = room.recorder.phase { return words }
        return nil
    }

    // MARK: Phone

    @ViewBuilder private func phone(in geometry: GeometryProxy) -> some View {
        switch room.stage {
        case .capture:
            VStack(alignment: .leading, spacing: compact ? 18 : 24) {
                masthead
                rule
                MobileRecordCapture(room: room, discWidth: discWidth(in: geometry))
                if !recording, let sound = room.sound {
                    MobileSoundTakeLine(sound: sound, issue: room.soundIssue, profile: room.studio.profile) { room.sound = nil }
                        .transition(.opacity)
                }
                if !recording {
                    MobileRecordEarlier(room: room, shown: geometry.size.height > 760 ? 3 : 2, showAll: showRecordings)
                        .disabled(room.keeping || room.studio.active != nil)
                        .transition(.opacity)
                }
            }
            .transition(stageTransition)
        case .review:
            if let recording = room.recording {
                VStack(alignment: .leading, spacing: 16) {
                    backLink("Record again", systemImage: nil) { room.recordAgain() }
                    MobileRecordRecordingPanel(room: room, recording: recording, focus: $editing)
                    MobileRecordBriefPanel(room: room, focus: $editing, openModels: openModels)
                    if typeSize.isAccessibilitySize {
                        MobileRecordReimagineBar(room: room, openModels: openModels)
                            .padding(.top, 8)
                    }
                }
                .transition(stageTransition)
            }
        case .take:
            if let take = room.take {
                VStack(alignment: .leading, spacing: 12) {
                    HStack {
                        backLink(room.recording?.title ?? "Recording", systemImage: "chevron.left") { room.backToBrief() }
                            .disabled(room.isRendering)
                        Spacer(minLength: 8)
                        MobileRecordShare(take: take)
                    }
                    MobileRecordTake(room: room, take: take, heroHeight: heroHeight(in: geometry), inColumn: false,
                                     openModels: openModels, addToMix: addToMix)
                }
                .transition(stageTransition)
            }
        }
    }

    private var stageTransition: AnyTransition {
        reduceMotion ? .opacity : .asymmetric(insertion: .opacity.combined(with: .offset(x: 18)), removal: .opacity)
    }

    /// The disc takes what the page leaves it: about a quarter of the height, never wider than the column allows.
    private func discWidth(in geometry: GeometryProxy) -> CGFloat {
        let column = geometry.size.width - (compact ? 40 : 56)
        let height = geometry.size.height
        let byHeight = (height - (typeSize.isAccessibilitySize ? 560 : 500)) * 240 / 222
        return min(max(byHeight, 150), column * 0.62, compact ? 220 : 280)
    }

    private func heroHeight(in geometry: GeometryProxy) -> CGFloat {
        min(max(geometry.size.height * 0.26, 150), compact ? 220 : 300)
    }

    // MARK: Two columns

    private func twoColumns(in geometry: GeometryProxy) -> some View {
        HStack(alignment: .top, spacing: Self.columnGap) {
            VStack(alignment: .leading, spacing: 24) {
                if let recording = room.recording, !self.recording {
                    VStack(alignment: .leading, spacing: 12) {
                        MobileRecordRecordingPanel(room: room, recording: recording, focus: $editing)
                        newIdea
                    }
                    .transition(stageTransition)
                } else {
                    MobileRecordCapture(room: room, discWidth: min(260, max(170, geometry.size.height * 0.28)))
                        .transition(stageTransition)
                }
                if !recording {
                    MobileRecordEarlier(room: room, shown: 4, showAll: showRecordings)
                        .disabled(room.keeping || room.studio.active != nil)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            VStack(alignment: .leading, spacing: 20) {
                MobileRecordBriefPanel(room: room, focus: $editing, openModels: openModels)
                MobileRecordReimagineBar(room: room, openModels: openModels)
                if let take = room.take {
                    MobileRecordTake(room: room, take: take, heroHeight: min(220, max(150, geometry.size.height * 0.22)),
                                     inColumn: true, openModels: openModels, addToMix: addToMix)
                        .id(take.id)
                        .transition(stageTransition)
                }
            }
            .disabled(recording)
            .opacity(recording ? 0.45 : 1)
            .frame(width: sideColumnWidth(in: geometry.frame(in: .global)))
        }
    }

    /// The brief's column: under half the row, or the trailing half of a half-open hinge.
    private func sideColumnWidth(in frame: CGRect) -> CGFloat {
        let row = min(frame.width, 1080) - 56
        let standard = ((row - Self.columnGap) * 0.48).rounded()
        let rowMinX = frame.minX + (frame.width - min(frame.width, 1080)) / 2 + 28
        guard let leading = MobileFold.leadingWidth(foldLine: foldLine, rowMinX: rowMinX, rowWidth: row,
                                                    gutter: Self.columnGap, minimumLeading: 300,
                                                    minimumTrailing: 300) else { return standard }
        return row - Self.columnGap - leading
    }

    /// Beside a recording under review, a smaller way to record another.
    private var newIdea: some View {
        HStack(spacing: 14) {
            MobileRecordButton(recording: false) {
                room.recordAgain()
                Task { await room.startRecording() }
            }
            .scaleEffect(0.72)
            .frame(width: 58, height: 58)
            .disabled(!room.canRecord)
            VStack(alignment: .leading, spacing: 2) {
                Text("Record a new idea").font(.headline)
                Text("Up to \(Int(room.recorder.limit)) seconds. This one stays in Library.")
                    .font(.footnote)
                    .foregroundStyle(.secondary)
            }
        }
        .padding(.top, 4)
    }

    // MARK: Shared

    private var masthead: some View {
        MobileStudioHeader(lead: "Record", accent: "room.") {
            EmptyView()
        } artwork: {
            StudioPressing(mode: .cover, tags: room.brief.tags)
                .opacity(recording ? 0 : 1)
                .animation(reduceMotion ? MobileStudioMotion.fade : StudioMotion.layout, value: recording)
        }
        .dynamicTypeSize(...DynamicTypeSize.accessibility1)
        .onGeometryChange(for: CGFloat.self) { $0.size.height } action: { mastheadHeight = $0 }
    }

    private func backLink(_ title: String, systemImage: String?, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            HStack(spacing: 6) {
                if let systemImage { Image(systemName: systemImage).font(.body.weight(.semibold)) }
                Text(title).lineLimit(1)
            }
            .font(.body)
            .foregroundStyle(StudioPalette.ink)
            .frame(minHeight: 44)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .hoverEffect(.highlight)
        .accessibilityIdentifier("record-back")
    }

    private var rule: some View {
        Rectangle().fill(StudioPalette.rule)
            .frame(height: 1 / 2)
            .accessibilityHidden(true)
    }

    private struct Presence: Equatable {
        let visible: Bool
        let active: Bool
        let stage: MobileRecordRoom.Stage
        let rendering: Bool
        let audible: Bool
    }
}

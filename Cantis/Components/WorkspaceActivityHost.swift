import AppKit
import SwiftData
import SwiftUI

struct WorkspaceActivityHost<Content: View>: View {
    let openModelSetup: () -> Void
    @ViewBuilder let content: Content
    @Environment(NativeInferenceEngine.self) private var engine
    @State private var windowWidth: CGFloat = 1280
    @Environment(SidebarViewModel.self) private var sidebar
    @Environment(HistoryViewModel.self) private var history
    @Environment(PlayerViewModel.self) private var player
    @Environment(MusicEditorViewModel.self) private var editor
    @Environment(GenerationViewModel.self) private var draft
    @Environment(RecordRoomViewModel.self) private var recordRoom
    @Environment(SoundTrainingService.self) private var training
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    private var editorVisible: Bool { sidebar.selectedSection == .musicEditor }
    private var playerVisible: Bool {
        sidebar.showPlayer && (sidebar.selectedSection?.offersPlayer ?? true) && history.selectedTrack != nil
    }

    var body: some View {
        let playback = compactPlayback
        let tasks = backgroundTasks
        content
            .onGeometryChange(for: CGFloat.self) { $0.size.width } action: { windowWidth = $0 }
            .toolbar { WorkspaceToolbar(tasks: tasks, playback: playback, windowWidth: windowWidth) }
            .animation(reduceMotion ? nil : StudioMotion.quick, value: playback?.source)
            .onChange(of: recordRoom.draft.state) { _, state in
                switch state {
                case .completed: AccessibilityNotification.Announcement("Take saved to the track library.").post()
                case .failed(let message): AccessibilityNotification.Announcement("The take didn’t finish. \(message)").post()
                default: break
                }
            }
            .onChange(of: draft.state) { _, state in
                switch state {
                case .completed: AccessibilityNotification.Announcement("Track saved to the track library.").post()
                case .failed(let message): AccessibilityNotification.Announcement("Generation failed. \(message)").post()
                default: break
                }
            }
    }

    private var compactPlayback: WorkspacePlaybackActivity? {
        if !editorVisible, editor.hasPlaybackSession {
            return WorkspacePlaybackActivity(
                source: .mix, title: editor.session.title, isPlaying: editor.isPlaybackRequested,
                elapsed: editor.playback.position, duration: editor.session.duration,
                returnLabel: "Return to Mix", toggle: editor.togglePlayback, seek: editor.seek,
                open: { sidebar.selectedSection = .musicEditor }
            )
        }
        if !playerVisible, player.hasActivePlayback, let track = player.loadedTrack, !track.isDeleted, track.modelContext != nil {
            return WorkspacePlaybackActivity(
                source: .library, title: track.title, isPlaying: player.isPlaying,
                elapsed: player.currentTime, duration: player.duration,
                returnLabel: "Open player", toggle: player.playPause, seek: { seconds in
                    guard player.duration > 0 else { return }
                    player.seek(to: seconds / player.duration)
                }, open: { openPlayer(for: track) }
            )
        }
        // A recording has no take panel. Its row shows progress while its list is on screen.
        let recordingsVisible = sidebar.selectedSection == .history && history.collection == .recordings
        if !recordingsVisible, player.hasActivePlayback, player.loadedTrack == nil, let path = player.loadedPath {
            return WorkspacePlaybackActivity(
                source: .library, title: URL(fileURLWithPath: path).deletingPathExtension().lastPathComponent,
                isPlaying: player.isPlaying, elapsed: player.currentTime, duration: player.duration,
                returnLabel: "Open recordings", toggle: player.playPause, seek: { seconds in
                    guard player.duration > 0 else { return }
                    player.seek(to: seconds / player.duration)
                }, open: {
                    history.collection = .recordings
                    sidebar.selectedSection = .history
                }
            )
        }
        return nil
    }

    private var backgroundTasks: [WorkspaceTaskActivity] {
        var tasks: [WorkspaceTaskActivity] = []
        if draft.state.isBusy {
            // No fraction while the model loads, so the pill sweeps rather than holding at 0 %.
            tasks.append(.init(id: "generation", title: draft.progressMessage,
                               progress: draft.progressIsIndeterminate ? nil : draft.progress,
                               returnLabel: "Return to Compose", open: {
                sidebar.selectedSection = draft.mode.requiresSourceAudio || draft.mode.requiresReferAudio ? .audioToAudio : .generate
            }, cancel: draft.cancel))
        }
        // Record shows its own render on its page; elsewhere the pill follows it and returns there.
        if recordRoom.draft.state.isBusy, sidebar.selectedSection != .record {
            let take = recordRoom.draft
            tasks.append(.init(id: "record", title: take.progressMessage,
                               progress: take.progressIsIndeterminate ? nil : take.progress,
                               returnLabel: "Return to Record", open: { sidebar.selectedSection = .record },
                               cancel: take.cancel))
        }
        if let operation = editor.operation {
            tasks.append(.init(id: "mix", title: operation, progress: editor.progress,
                               returnLabel: "Return to Mix", open: { sidebar.selectedSection = .musicEditor },
                               cancel: editor.cancel))
        }
        if let export = player.exportingTrack {
            let playing = player.hasActivePlayback ? player.loadedTrack : nil
            let track = playing ?? export.availableTrack
            tasks.append(.init(id: "export", title: "Exporting " + export.title, progress: player.exportProgress,
                               returnLabel: track == nil ? "Open export folder" : "Open export in player", open: {
                if let track, track.modelContext != nil, !track.isDeleted {
                    openPlayer(for: track)
                } else {
                    NSWorkspace.shared.open(export.destination.deletingLastPathComponent())
                }
            }))
        }
        if engine.activeDownloadID != nil, !engine.isOnboarding {
            tasks.append(.init(id: "model", title: "Downloading music model", progress: engine.downloadProgress,
                               returnLabel: "Open model download", open: openModelSetup))
        }
        if training.isBusy {
            tasks.append(.init(id: "training", title: training.message, progress: training.fraction,
                               returnLabel: "Return to Sounds", open: { sidebar.selectedSection = .soundLibrary },
                               cancelTitle: "Pause", cancel: training.pause))
        }
        return tasks
    }

    private func openPlayer(for track: GeneratedTrack?) {
        guard let track, !track.isDeleted, track.modelContext != nil else { return }
        if sidebar.selectedSection?.offersPlayer == false { sidebar.selectedSection = .history }
        // The player shows a take, so Library shows takes beside it.
        history.collection = .takes
        history.selectedTrack = track
        sidebar.showPlayer = true
    }
}

import AppKit
import SwiftUI

/// The record button with what it does, the microphone to record from and its level.
struct RecordControl: View {
    let room: RecordRoomViewModel

    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    private var recorder: ClipRecorder { room.recorder }
    private var limit: String { minutes(recorder.limit) }

    private var enabled: Bool {
        switch room.stage {
        case .denied, .keeping, .keepFailed: false
        case .empty, .recording, .review: !room.isRendering || room.isRecording
        }
    }

    var body: some View {
        HStack(alignment: .center, spacing: 16) {
            RecordButton(recording: room.isRecording, action: toggle)
            .disabled(!enabled)
            // Space, unless the musician is typing: see `RecordSpaceKey`.
            .background(RecordSpaceKey(enabled: enabled, action: toggle))
            .help(room.isRecording ? "Stop recording (Space)" : "Record a new idea (Space)")

            VStack(alignment: .leading, spacing: 6) {
                caption
                    .font(.system(size: 14))
                    .lineLimit(1)
                    .contentTransition(.opacity)
                if let issue = room.recordingIssue, !room.isRecording, !room.holdsUnkeptRecording {
                    HStack(spacing: 8) {
                        Text(issue).foregroundStyle(StudioPalette.pink).lineLimit(2)
                        Button("Dismiss", action: room.dismissIssue)
                            .buttonStyle(.plain)
                            .foregroundStyle(StudioPalette.ink)
                    }
                    .font(.caption)
                    .transition(.opacity)
                } else {
                    HStack(spacing: 12) {
                        inputMenu
                        InputLevel(level: recorder.level, live: recorder.isMonitoring || room.isRecording)
                    }
                    .transition(.opacity)
                }
            }
            Spacer(minLength: 0)
        }
        .animation(reduceMotion ? StudioMotion.reduced : StudioMotion.quick, value: room.isRecording)
        .animation(reduceMotion ? StudioMotion.reduced : StudioMotion.quick, value: room.recordingIssue)
    }

    @ViewBuilder private var caption: some View {
        if room.isRecording {
            Text("\(Text("Stop recording").fontWeight(.semibold))\(Text(" · Space stops · stops by itself at \(RecordRoomViewModel.clock(recorder.limit))").foregroundStyle(.secondary))")
        } else {
            Text("\(Text(room.recording == nil ? "Record an idea" : "Record a new idea").fontWeight(.semibold))\(Text(" · Space starts and stops · up to \(limit)").foregroundStyle(.secondary))")
        }
    }

    private var inputMenu: some View {
        Menu {
            Button {
                room.select(nil)
            } label: {
                if recorder.selectedInput == nil { Label("System input", systemImage: "checkmark") } else { Text("System input") }
            }
            if !recorder.inputs.isEmpty { Divider() }
            ForEach(recorder.inputs) { input in
                Button {
                    room.select(input)
                } label: {
                    if recorder.selectedInput == input { Label(input.name, systemImage: "checkmark") } else { Text(input.name) }
                }
            }
        } label: {
            HStack(spacing: 6) {
                Text(recorder.currentInputName ?? "No microphone").lineLimit(1)
                Image(systemName: "chevron.up.chevron.down").font(.system(size: 9, weight: .semibold))
            }
        }
        .menuStyle(.button)
        .menuIndicator(.hidden)
        .buttonStyle(.studioSecondary)
        .fixedSize()
        .disabled(room.isRecording || room.holdsUnkeptRecording)
        .onAppear { recorder.refreshInputs() }
        .help(room.isRecording || room.holdsUnkeptRecording
              ? "The microphone can be changed once this recording is kept" : "Choose the microphone to record from")
        .accessibilityLabel("Microphone")
        .accessibilityValue(recorder.currentInputName ?? "None")
    }

    private func toggle() {
        if room.isRecording { room.stopRecording() } else { Task { await room.record() } }
    }

    private func minutes(_ seconds: TimeInterval) -> String {
        let whole = Int(seconds)
        if whole % 60 == 0 { return whole == 60 ? "1 minute" : "\(whole / 60) minutes" }
        return RecordRoomViewModel.clock(seconds)
    }
}

/// A white ring holding a pink dot that becomes a rounded square while recording.
private struct RecordButton: View {
    let recording: Bool
    let action: () -> Void

    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.isEnabled) private var isEnabled
    @State private var hovered = false

    var body: some View {
        Button(action: action) {
            ZStack {
                Circle().strokeBorder(.white.opacity(hovered && isEnabled ? 1 : 0.85), lineWidth: 2.5)
                RoundedRectangle(cornerRadius: recording ? 6 : 21, style: .continuous)
                    .fill(StudioPalette.pink)
                    .frame(width: recording ? 24 : 42, height: recording ? 24 : 42)
            }
            .frame(width: 56, height: 56)
            .contentShape(Circle())
        }
        .buttonStyle(RecordButtonStyle())
        .opacity(isEnabled ? 1 : 0.4)
        .onHover { hovered = $0 }
        .animation(reduceMotion ? StudioMotion.reduced : StudioMotion.select, value: recording)
        .animation(reduceMotion ? nil : StudioMotion.hover, value: hovered)
        .accessibilityLabel(recording ? "Stop recording" : "Record")
    }
}

private struct RecordButtonStyle: ButtonStyle {
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .scaleEffect(configuration.isPressed && !reduceMotion ? 0.94 : 1)
            .animation(reduceMotion ? nil : StudioMotion.tapBounce, value: configuration.isPressed)
    }
}

/// Eighteen bars that light in ink as the input gets louder, the last ones pink near full scale.
private struct InputLevel: View {
    let level: Float
    let live: Bool

    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    private static let count = 18

    var body: some View {
        let lit = live ? Int((Double(level) * Double(Self.count)).rounded()) : 0
        HStack(alignment: .center, spacing: 3) {
            ForEach(0..<Self.count, id: \.self) { index in
                Capsule()
                    .fill(index < lit ? (index >= Self.count - 3 ? StudioPalette.pink : StudioPalette.ink) : .white.opacity(0.25))
                    .frame(width: 3, height: 4 + CGFloat(index) * 0.75 + (index < lit ? 4 : 0))
            }
        }
        .frame(height: 20)
        .animation(reduceMotion ? nil : StudioMotion.progress, value: lit)
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("Input level")
        .accessibilityValue(live ? "\(Int(level * 100)) percent" : "Off")
    }
}

/// Space starts and stops recording while the Record page is on screen, but only when no text is being edited: a
/// space typed in the brief, the lyric sheet or any other field goes to the field. A plain `keyboardShortcut(.space)`
/// can't promise that, so the key is looked at before the window delivers it, and taken only when the key window's
/// first responder is not text (an `NSText` field editor or text view, or anything else that accepts typing).
private struct RecordSpaceKey: View {
    let enabled: Bool
    let action: () -> Void

    @State private var monitor: Any?

    var body: some View {
        Color.clear
            .frame(width: 0, height: 0)
            .accessibilityHidden(true)
            .onAppear(perform: install)
            .onDisappear(perform: remove)
            .onChange(of: enabled) { _, _ in
                remove()
                install()
            }
    }

    private func install() {
        guard monitor == nil, enabled else { return }
        let action = action
        monitor = NSEvent.addLocalMonitorForEvents(matching: .keyDown) { event in
            MainActor.assumeIsolated { Self.takes(event) } ? { action(); return nil }() : event
        }
    }

    private func remove() {
        if let monitor { NSEvent.removeMonitor(monitor) }
        monitor = nil
    }

    /// A bare Space in the studio window while nothing that types has the keyboard.
    @MainActor private static func takes(_ event: NSEvent) -> Bool {
        guard event.keyCode == 49, !event.isARepeat,
              event.modifierFlags.intersection([.command, .control, .option, .shift, .function]).isEmpty,
              let window = event.window, window.isKeyWindow, window.attachedSheet == nil, !(window is NSPanel)
        else { return false }
        let responder = window.firstResponder
        if responder is NSText || responder is NSTextInputClient { return false }
        return true
    }
}

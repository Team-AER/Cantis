import SwiftUI

struct WorkspaceTaskActivity: Identifiable {
    let id: String
    let title: String
    let progress: Double?
    let returnLabel: String
    let open: () -> Void
    var cancelTitle = "Cancel"
    var cancel: (() -> Void)? = nil

    var fraction: Double? {
        progress.flatMap { $0.isFinite ? min(1, max(0, $0)) : nil }
    }

    var stage: String {
        title.components(separatedBy: " · ").first ?? title
    }
}

/// An anchored overview that is available from every workspace.
struct WorkspaceProgressMenu: View {
    let tasks: [WorkspaceTaskActivity]
    let width: CGFloat
    @State private var isPresented = false
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    private var activeTask: WorkspaceTaskActivity? { tasks.first }

    private var status: String {
        if let activeTask {
            let percentage = activeTask.fraction.map { $0.formatted(.percent.precision(.fractionLength(0))) }
            let count = tasks.count > 1 ? "\(tasks.count.formatted()) active" : nil
            return [activeTask.title, percentage, count].compactMap { $0 }.joined(separator: ", ")
        }
        return tasks.isEmpty ? "No active tasks" : "\(tasks.count.formatted()) active"
    }

    var body: some View {
        // Host the custom label as a view, like playback, so the native toolbar
        // doesn't reposition its two lines as a standard single-line item.
        HStack(spacing: 0) {
            Button {
                isPresented.toggle()
            } label: {
                if let task = activeTask {
                    activeLabel(task)
                } else {
                    Image(systemName: "list.bullet.circle")
                        .font(.system(size: 15, weight: .medium))
                        .frame(width: 36, height: 32)
                        // The whole 36 × 32 target takes the click, as the other toolbar icons do, not only the glyph.
                        .contentShape(.rect)
                }
            }
            .buttonStyle(.plain)
            .animation(reduceMotion ? nil : StudioMotion.quick, value: tasks.isEmpty)
            .help(activeTask?.title ?? "Show activity and progress")
            .accessibilityLabel("Activity")
            .accessibilityValue(status)
            .accessibilityIdentifier("workspace-progress")
            .studioDemoCell("toolbar", name: "activity")
            .popover(isPresented: $isPresented, arrowEdge: .bottom) {
                VStack(alignment: .leading, spacing: 12) {
                    Text("Activity").font(.headline).accessibilityAddTraits(.isHeader)
                    if tasks.isEmpty {
                        Text("No active tasks.").font(.callout).foregroundStyle(.secondary)
                    } else {
                        ScrollView {
                            VStack(alignment: .leading, spacing: 12) {
                                ForEach(tasks) { task in
                                    if task.id != tasks.first?.id { Divider() }
                                    taskRow(task)
                                }
                            }
                        }
                        .scrollBounceBehavior(.basedOnSize)
                        .frame(maxHeight: 280)
                        .fixedSize(horizontal: false, vertical: true)
                    }
                }
                .padding(16)
                .frame(width: 308, alignment: .leading)
                .accessibilityIdentifier("workspace-progress-popover")
            }
        }
        .fixedSize()
    }

    private func activeLabel(_ task: WorkspaceTaskActivity) -> some View {
        WorkspaceProgressPill(fraction: task.fraction) {
            HStack(spacing: 6) {
                Image(systemName: task.id == "generation" ? "waveform" : "list.bullet")
                    .font(.system(size: 12, weight: .medium))
                    .foregroundStyle(StudioPalette.ink)
                    .accessibilityHidden(true)
                Text(task.stage).lineLimit(1)
                Spacer(minLength: 0)
                if let fraction = task.fraction {
                    Text(fraction, format: .percent.precision(.fractionLength(0)))
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(.secondary)
                        .accessibilityHidden(true)
                }
            }
            .font(.callout.weight(.medium))
            .frame(width: width - 18)
        }
    }

    private func taskRow(_ task: WorkspaceTaskActivity) -> some View {
        WorkspaceProgressPill(fraction: task.fraction) {
            HStack(spacing: 8) {
                Button {
                    isPresented = false
                    task.open()
                } label: {
                    HStack(alignment: .firstTextBaseline, spacing: 5) {
                        Text(task.title).font(.callout.weight(.medium)).lineLimit(2)
                        Image(systemName: "arrow.up.right").font(.caption2).foregroundStyle(.secondary)
                    }
                    .contentShape(.rect)
                }
                .buttonStyle(.plain)
                .help(task.returnLabel)
                .accessibilityLabel(task.returnLabel + ", " + task.title)
                .accessibilityIdentifier("activity-task-" + task.id + "-open")
                Spacer(minLength: 4)
                if let fraction = task.fraction {
                    Text(fraction, format: .percent.precision(.fractionLength(0)))
                        .font(.caption.monospacedDigit()).foregroundStyle(.secondary)
                        .contentTransition(reduceMotion ? .identity : .numericText())
                        .animation(reduceMotion ? nil : StudioMotion.progress, value: fraction)
                }
                if let cancel = task.cancel {
                    Button(task.cancelTitle, action: cancel)
                        .controlSize(.small)
                        .accessibilityLabel(task.cancelTitle + " " + task.title)
                        .accessibilityIdentifier("activity-task-" + task.id + "-cancel")
                }
            }
        }
        .accessibilityElement(children: .contain)
    }
}

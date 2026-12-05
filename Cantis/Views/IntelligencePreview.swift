#if DEBUG
import SwiftUI

/// A temporary Debug-only window for looking at the Apple Intelligence pieces before they have a home in the studio's
/// pages: lyric ink in a `StudioWritingField`, the candidate crate and a take's jacket receiving its cover.
///
/// Launch with `--ui-layout-audit --ui-intelligence-preview` to try the real Foundation Models and Image Playground
/// path, and add `--ui-demo-intelligence` for the stand-ins. `--ui-intelligence-autorun` writes lyrics for a minute-long
/// brief, then makes covers, picks the second and puts it on the jacket, printing `INTELLIGENCE CHECK` lines to
/// standard output as it goes. Chosen covers are written to a temporary folder, never to the library.
struct IntelligencePreview: View {
    static let windowID = "intelligence-preview"

    static var isEnabled: Bool {
        CantisApp.isLayoutAudit && ProcessInfo.processInfo.arguments.contains("--ui-intelligence-preview")
    }

    private static var autoruns: Bool { ProcessInfo.processInfo.arguments.contains("--ui-intelligence-autorun") }

    @State private var writer = LyricWriter()
    @State private var artist = CoverArtist()
    @State private var brief = "A late-night drive through a rainy city, neon on wet streets, missing someone"
    @State private var tags = ["electronic", "synth", "driving"]
    @State private var seconds = 60.0
    @State private var lyrics = ""
    @State private var inkPhase: LyricInk.Phase?
    @State private var selection: CoverArtist.Candidate.ID?
    @State private var cover: URL?
    @State private var refining = false
    @State private var playgroundSource: CGImage?
    @State private var lyricAvailability = IntelligenceAvailability.available
    private let folder = FileManager.default.temporaryDirectory.appending(path: "Cantis-Audit-Intelligence-\(UUID())",
                                                                          directoryHint: .isDirectory)

    private var lyricBrief: LyricBrief {
        LyricBrief(description: brief, tags: tags, seconds: seconds, language: "en", existingLyrics: lyrics)
    }

    private var coverBrief: CoverBrief {
        CoverBrief(description: brief, tags: tags, lyrics: lyrics.isEmpty ? writer.rendered : lyrics, title: "Neon on wet streets")
    }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 22) {
                StudioTitle(lead: "Apple Intelligence", accent: "preview.", size: 34)
                status
                HStack(alignment: .top, spacing: 28) {
                    lyricColumn.frame(maxWidth: .infinity)
                    coverColumn.frame(width: 430)
                }
            }
            .padding(28)
        }
        .background(StudioPalette.backdrop)
        .preferredColorScheme(.dark)
        .task {
            lyricAvailability = writer.availability
            await artist.prepare()
            report("lyrics availability", describe(lyricAvailability))
            report("covers capability", describe(artist.capability) + " styles=\(artist.styles.map(\.id))")
            if Self.autoruns { await autorun() }
        }
        .onChange(of: writer.state) { _, state in
            switch state {
            case .writing: inkPhase = .writing
            case .finished:
                inkPhase = .finished
                report("lyrics finished", "sections=\(writer.sheet.sections.map(\.kind.rawValue)) lines=\(writer.sheet.lineCount) first=\"\(writer.sheet.sections.first?.lines.first ?? "")\"")
            case .failed(let issue):
                inkPhase = nil
                report("lyrics failed", "\(issue.kind.rawValue): \(issue.title). \(issue.message)")
            case .cancelled, .idle:
                inkPhase = nil
            }
        }
        .onChange(of: artist.state) { _, state in
            switch state {
            case .finished: report("covers finished", "candidates=\(artist.candidates.count) concept=\"\(artist.concept?.summary ?? "")\"")
            case .failed(let issue): report("covers failed", "\(issue.kind.rawValue): \(issue.title). \(issue.message) concept=\"\(artist.concept?.summary ?? "")\"")
            default: break
            }
        }
        .coverPlaygroundSheet(isPresented: $refining, artist: artist, source: playgroundSource) { url in
            if let candidate = try? artist.adoptPlaygroundImage(at: url) { selection = candidate.id }
        }
    }

    // MARK: Status

    private var status: some View {
        HStack(spacing: 10) {
            chip("Lyrics", detail: describe(lyricAvailability), good: lyricAvailability.isAvailable)
            chip("Covers", detail: describe(artist.capability), good: artist.capability == .automatic)
            if IntelligenceDemo.isEnabled { chip("Stand-ins", detail: "--ui-demo-intelligence", good: true) }
        }
    }

    private func chip(_ title: String, detail: String, good: Bool) -> some View {
        HStack(spacing: 6) {
            Circle().fill(good ? StudioPalette.cobalt : StudioPalette.pink).frame(width: 7, height: 7)
            Text(title).font(.system(size: 12, weight: .semibold))
            Text(detail).font(.system(size: 12)).foregroundStyle(.secondary)
        }
        .padding(.horizontal, 11).padding(.vertical, 6)
        .background(Capsule().fill(.white.opacity(0.06)))
        .overlay { Capsule().strokeBorder(StudioPalette.rule, lineWidth: 0.7) }
    }

    // MARK: Lyrics

    private var lyricColumn: some View {
        VStack(alignment: .leading, spacing: 12) {
            StudioSectionLabel("Lyrics")
            TextField("Brief", text: $brief, axis: .vertical)
                .textFieldStyle(.plain)
                .font(.system(size: 14))
                .padding(10)
                .background(RoundedRectangle(cornerRadius: 9).fill(StudioPalette.panel))
                .overlay { RoundedRectangle(cornerRadius: 9).strokeBorder(StudioPalette.rule) }
            HStack(spacing: 6) {
                ForEach([15.0, 30, 60, 120], id: \.self) { length in
                    Button(length < 60 ? "\(Int(length))s" : "\(Int(length / 60))m") { seconds = length }
                        .buttonStyle(MacStudioButtonStyle(seconds == length ? .primary : .secondary))
                }
                Spacer()
                if writer.isWriting {
                    Button("Stop", systemImage: "stop.fill") { writer.cancel() }.buttonStyle(.studioSecondary)
                } else {
                    Menu {
                        ForEach(LyricRefinement.allCases) { refinement in
                            Button(refinement.title, systemImage: refinement.systemImage) { writer.refine(lyricBrief, refinement) }
                        }
                    } label: {
                        Label("Refine", systemImage: "wand.and.sparkles")
                    }
                    .menuStyle(.borderlessButton)
                    .fixedSize()
                    .disabled(lyrics.isEmpty)
                    Button("Write lyrics", systemImage: "pencil.and.scribble") { writer.write(lyricBrief) }
                        .buttonStyle(.studioPrimary)
                }
            }
            StudioWritingField(label: "Lyrics", placeholder: "[Verse]\nWrite your lyrics here…", text: $lyrics, height: 360)
                .lyricInk(writer.sheet, phase: inkPhase) {
                    lyrics = writer.rendered
                    inkPhase = nil
                }
            if let issue = writer.issue { issueView(issue) }
        }
    }

    // MARK: Cover

    private var coverColumn: some View {
        VStack(alignment: .leading, spacing: 14) {
            StudioSectionLabel("Cover")
            HStack {
                Spacer()
                RecordSleeve(name: "Neon on wet streets", tags: tags, lifted: true, cover: cover)
                    .frame(width: 230, height: 230)
                    .sleeveShadow()
                Spacer()
            }
            HStack {
                Button("Make covers", systemImage: "photo.artframe") { artist.make(coverBrief) }
                    .buttonStyle(.studioPrimary)
                    .disabled(artist.isWorking)
                if artist.isWorking {
                    Button("Stop", systemImage: "stop.fill") { artist.cancel() }.buttonStyle(.studioSecondary)
                }
                if cover != nil {
                    Button("Print", systemImage: "arrow.uturn.backward") { cover = nil }.buttonStyle(.studioSecondary)
                }
                Spacer()
                if CoverArtist.supportsPlaygroundSheet {
                    Button("Image Playground", systemImage: "wand.and.sparkles") {
                        playgroundSource = nil
                        refining = true
                    }
                    .buttonStyle(.studioSecondary)
                }
            }
            if artist.state != .idle || !artist.candidates.isEmpty {
                CoverCandidatePicker(artist: artist, selection: $selection, onUse: use, onRefine: { candidate in
                    playgroundSource = candidate.image
                    refining = true
                }, onOpenPlayground: {
                    playgroundSource = nil
                    refining = true
                })
                .frame(height: 300)
            }
        }
    }

    private func use(_ candidate: CoverArtist.Candidate) {
        do {
            cover = try TakeCoverFile.write(candidate.image, in: folder, besideAudioNamed: "preview.wav", replacing: cover)
            report("cover chosen", cover?.lastPathComponent ?? "")
        } catch {
            report("cover chosen", "FAILED \(error.localizedDescription)")
        }
    }

    private func issueView(_ issue: IntelligenceIssue) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(issue.title).font(.system(size: 13, weight: .semibold))
            Text([issue.message, issue.recovery].compactMap(\.self).joined(separator: " "))
                .font(.system(size: 13)).foregroundStyle(.secondary)
        }
    }

    // MARK: Autorun

    private func autorun() async {
        try? await Task.sleep(for: .seconds(1.2))
        writer.write(lyricBrief)
        while writer.isWriting { try? await Task.sleep(for: .milliseconds(100)) }
        // Let the ink hand back to the field.
        try? await Task.sleep(for: .seconds(2.6))
        artist.make(coverBrief)
        while artist.isWorking { try? await Task.sleep(for: .milliseconds(100)) }
        if case .playgroundOnly = artist.capability, ProcessInfo.processInfo.arguments.contains("--ui-intelligence-open-playground") {
            // Shows that Apple's sheet opens from the concept where automatic covers are not supported.
            try? await Task.sleep(for: .seconds(1.5))
            refining = true
            report("image playground sheet", "presented=\(refining) concepts=\(artist.concept?.phrases.count ?? 0)")
            return
        }
        guard artist.candidates.count > 1 else { return }
        try? await Task.sleep(for: .seconds(1.4))
        selection = artist.candidates[1].id
        try? await Task.sleep(for: .seconds(1.2))
        use(artist.candidates[1])
    }

    private func report(_ name: String, _ detail: String) {
        FileHandle.standardOutput.write(Data("INTELLIGENCE CHECK \(name): \(detail)\n".utf8))
    }

    private func describe(_ availability: IntelligenceAvailability) -> String {
        switch availability {
        case .available: "available"
        case .unavailable(let issue): "unavailable (\(issue.kind.rawValue))"
        }
    }

    private func describe(_ capability: CoverArtist.Capability) -> String {
        switch capability {
        case .unknown: "checking…"
        case .automatic: "automatic"
        case .playgroundOnly(let issue): "Image Playground sheet only (\(issue.kind.rawValue))"
        case .unavailable(let issue): "unavailable (\(issue.kind.rawValue))"
        }
    }
}

private struct StudioSectionLabel: View {
    let title: String
    init(_ title: String) { self.title = title }

    var body: some View {
        Text(title)
            .font(.system(size: 13, weight: .semibold))
            .foregroundStyle(.secondary)
            .textCase(.uppercase)
            .tracking(0.6)
    }
}
#endif

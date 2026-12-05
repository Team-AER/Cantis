import CoreGraphics
import Foundation
import ImageIO
import Observation
import SwiftUI
#if canImport(FoundationModels)
import FoundationModels
#endif
#if canImport(ImagePlayground)
import ImagePlayground
#endif

/// Makes album covers for a take with Apple Intelligence, in two steps, on the Mac and on iPhone and iPad.
///
/// 1. Foundation Models turns the brief, tags and lyrics into a `CoverConcept`: a few concrete visual phrases with no
///    lettering and no people.
/// 2. Image Playground's `ImageCreator` draws `candidateLimit` candidates from it in the chosen `style`
///    (illustration by default; `styles` lists what this device offers). `candidates` fills as each arrives.
///
/// Call `prepare()` once (it finds out what this device can do and fills `capability` and `styles`), then
/// `make(_:)`. `tryAgain()` draws a fresh set from the same idea, `change(style:)` redraws in another style and
/// `cancel()` stops. Failures arrive as `.failed(IntelligenceIssue)`.
///
/// Where `ImageCreator` is not supported but Apple's interactive sheet is (`capability == .playgroundOnly`), offer
/// `coverPlaygroundSheet(isPresented:artist:source:onImage:)`, which opens Image Playground with the concept and,
/// optionally, a candidate or the current cover as its starting image. The same sheet refines any candidate by
/// hand. `concept` is still made in that case so the sheet starts from the song.
///
/// Under the Debug launch argument `--ui-demo-intelligence` covers are drawn procedurally by `IntelligenceDemo`
/// after a realistic delay.
@MainActor @Observable
final class CoverArtist {
    struct Style: Hashable, Identifiable, Sendable {
        let id: String
        let title: String
        let systemImage: String

        static let illustration = Style(id: "illustration", title: "Illustration", systemImage: "paintbrush.pointed")
        static let animation = Style(id: "animation", title: "Animation", systemImage: "cube.transparent")
        static let sketch = Style(id: "sketch", title: "Sketch", systemImage: "pencil.and.scribble")
        static let all: [Style] = [.illustration, .animation, .sketch]
    }

    struct Candidate: Identifiable, Equatable, @unchecked Sendable {
        let id = UUID()
        let image: CGImage
        let style: Style

        static func == (lhs: Candidate, rhs: Candidate) -> Bool { lhs.id == rhs.id }
    }

    enum State: Equatable {
        case idle
        /// Step 1: the language model is imagining the concept.
        case imagining
        /// Step 2: Image Playground is drawing; `candidates` fills as each arrives.
        case drawing
        case finished
        case cancelled
        case failed(IntelligenceIssue)
    }

    enum Capability: Equatable, Sendable {
        /// Not checked yet; call `prepare()`.
        case unknown
        /// Covers can be made automatically.
        case automatic
        /// Only Apple's interactive Image Playground sheet works here. The issue says why automatic covers don't.
        case playgroundOnly(IntelligenceIssue)
        case unavailable(IntelligenceIssue)
    }

    /// How many candidates one request draws.
    static let candidateLimit = 4

    private(set) var state = State.idle
    private(set) var capability = Capability.unknown
    private(set) var concept: CoverConcept?
    private(set) var candidates: [Candidate] = []
    /// The styles this device offers, in Cantis's order.
    private(set) var styles: [Style] = Style.all
    private(set) var style = Style.illustration
    private(set) var brief: CoverBrief?

    @ObservationIgnored private let engine: CoverEngine
    @ObservationIgnored private var task: Task<Void, Never>?
    @ObservationIgnored private var generation = 0

    init(engine: CoverEngine = .automatic) {
        self.engine = engine
    }

    isolated deinit { task?.cancel() }

    var isWorking: Bool { state == .imagining || state == .drawing }
    var issue: IntelligenceIssue? {
        if case .failed(let issue) = state { issue } else { nil }
    }

    /// Finds out what this device can do. Safe to call more than once.
    func prepare() async {
        let (capability, styles) = await engine.prepare()
        self.capability = capability
        let offered = Style.all.filter { styles.contains($0) }
        self.styles = offered.isEmpty ? Style.all : offered
        if !self.styles.contains(style) { style = self.styles[0] }
    }

    /// Imagines a concept for the brief and draws candidates from it.
    func make(_ brief: CoverBrief, style: Style? = nil) {
        if let style { self.style = style }
        self.brief = brief
        run(brief: brief, reuseConcept: false)
    }

    /// A fresh set of candidates from the same idea.
    func tryAgain() {
        guard let brief else { return }
        run(brief: brief, reuseConcept: concept != nil)
    }

    /// Redraws the current idea in another style.
    func change(style: Style) {
        guard style != self.style || candidates.isEmpty else { return }
        self.style = style
        guard let brief else { return }
        run(brief: brief, reuseConcept: concept != nil)
    }

    func cancel() {
        guard isWorking else { return }
        generation &+= 1
        task?.cancel()
        task = nil
        state = .cancelled
    }

    func reset() {
        generation &+= 1
        task?.cancel()
        task = nil
        candidates = []
        concept = nil
        brief = nil
        state = .idle
    }

    /// Adds the image Image Playground's sheet saved at `url` as a candidate and returns it.
    @discardableResult
    func adoptPlaygroundImage(at url: URL) throws -> Candidate {
        guard let image = TakeCoverFile.load(url, maxPixelSize: 2048) else {
            throw IntelligenceIssue(.failed, message: "Cantis couldn’t read the image from Image Playground.")
        }
        let candidate = Candidate(image: image, style: style)
        candidates.append(candidate)
        if !isWorking { state = .finished }
        return candidate
    }

    private func run(brief: CoverBrief, reuseConcept: Bool) {
        generation &+= 1
        let run = generation
        task?.cancel()
        candidates = []
        let style = style
        let known = reuseConcept ? concept : nil
        state = known == nil ? .imagining : .drawing
        let limit = Self.candidateLimit
        task = Task { [weak self, engine] in
            do {
                if self?.capability == .unknown { await self?.prepare() }
                guard let capability = self?.capability else { return }
                if case .unavailable(let issue) = capability { throw issue }
                var concept = known
                if concept == nil {
                    let made = try await engine.concept(brief)
                    try Task.checkCancellation()
                    guard let artist = self, artist.generation == run else { return }
                    artist.concept = made
                    concept = made
                }
                // Apple's sheet can still draw from the concept; the UI offers it for this issue.
                if case .playgroundOnly(let issue) = capability { throw issue }
                guard let concept, self?.generation == run else { return }
                self?.state = .drawing
                for try await image in engine.images(concept, brief, style, limit) {
                    try Task.checkCancellation()
                    guard let artist = self, artist.generation == run else { return }
                    artist.candidates.append(Candidate(image: image.image, style: style))
                }
                guard let artist = self, artist.generation == run else { return }
                artist.state = artist.candidates.isEmpty
                    ? .failed(IntelligenceIssue(.failed, message: "Image Playground returned no images."))
                    : .finished
            } catch {
                guard let self, self.generation == run else { return }
                if let issue = Self.issue(for: error) {
                    self.state = .failed(issue)
                    if issue.kind == .imagesNotSupported, Self.supportsPlaygroundSheet {
                        self.capability = .playgroundOnly(issue)
                    }
                } else {
                    self.state = .cancelled
                }
            }
        }
    }

    nonisolated static func issue(for error: any Error) -> IntelligenceIssue? {
        if error is CancellationError { return nil }
        if let issue = error as? IntelligenceIssue { return issue }
        if let issue = CoverImages.issue(for: error) { return issue }
        #if canImport(FoundationModels)
        if #available(macOS 26.0, iOS 26.0, *) { return IntelligenceIssue.from(languageModelError: error) }
        #endif
        return IntelligenceIssue(.failed, message: error.localizedDescription)
    }

    // MARK: Image Playground sheet

    /// Whether Apple's interactive Image Playground sheet can open on this device.
    nonisolated static var supportsPlaygroundSheet: Bool {
        #if DEBUG
        if IntelligenceDemo.isEnabled { return false }
        #endif
        #if canImport(ImagePlayground)
        return ImagePlaygroundViewController.isAvailable
        #else
        return false
        #endif
    }
}

/// Where `CoverArtist` gets its concepts and images: Apple Intelligence, the Debug stand-in, or a test double.
struct CoverEngine: Sendable {
    /// A drawn image, boxed so it can cross from Image Playground's sequence to the main actor.
    struct Image: @unchecked Sendable {
        let image: CGImage
    }

    var prepare: @Sendable () async -> (CoverArtist.Capability, [CoverArtist.Style])
    var concept: @Sendable (CoverBrief) async throws -> CoverConcept
    var images: @Sendable (CoverConcept, CoverBrief, CoverArtist.Style, Int) -> AsyncThrowingStream<Image, Error>

    /// Apple Intelligence, or the stand-in under `--ui-demo-intelligence` in Debug builds.
    static var automatic: CoverEngine {
        #if DEBUG
        if IntelligenceDemo.isEnabled { return IntelligenceDemo.coverEngine }
        #endif
        return appleIntelligence
    }

    static var appleIntelligence: CoverEngine {
        CoverEngine(prepare: { await CoverImages.prepare() },
                    concept: { brief in try await CoverConcepts.make(brief) },
                    images: { concept, _, style, limit in CoverImages.stream(concept, style: style, limit: limit) })
    }
}

/// Step 1 with Foundation Models.
enum CoverConcepts {
    static func make(_ brief: CoverBrief) async throws -> CoverConcept {
        #if canImport(FoundationModels)
        if #available(macOS 26.0, iOS 26.0, *) {
            if case .unavailable(let issue) = IntelligenceAvailability.languageModel() { throw issue }
            let session = LanguageModelSession(instructions: CoverConceptPrompt.instructions)
            let response = try await session.respond(to: CoverConceptPrompt.make(brief), generating: GeneratedCoverConcept.self,
                                                     options: GenerationOptions(temperature: 0.9))
            return CoverConcept(sanitizing: response.content.phrases, brief: brief)
        }
        #endif
        return CoverConcept.fallback(for: brief)
    }
}

#if canImport(FoundationModels)
@available(macOS 26.0, iOS 26.0, *)
@Generable(description: "The visual idea for an album cover painting")
struct GeneratedCoverConcept {
    @Guide(description: "Short visual phrases of 2 to 7 words: subject, setting, light, colours. No people, no text.", .count(3...4))
    var phrases: [String]
}
#endif

/// Step 2 with Image Playground's `ImageCreator`.
enum CoverImages {
    static func prepare() async -> (CoverArtist.Capability, [CoverArtist.Style]) {
        #if canImport(FoundationModels)
        if #available(macOS 26.0, iOS 26.0, *), case .unavailable(let issue) = IntelligenceAvailability.languageModel(),
           issue.kind != .modelNotReady {
            return (.unavailable(issue), CoverArtist.Style.all)
        }
        #endif
        #if canImport(ImagePlayground)
        do {
            let creator = try await ImageCreator()
            let styles = CoverArtist.Style.all.filter { style in creator.availableStyles.contains { $0.id == style.id } }
            return (.automatic, styles)
        } catch {
            let issue = issue(for: error) ?? IntelligenceIssue(.imagesUnavailable)
            if CoverArtist.supportsPlaygroundSheet { return (.playgroundOnly(issue), CoverArtist.Style.all) }
            return (.unavailable(issue), CoverArtist.Style.all)
        }
        #else
        return (.unavailable(IntelligenceIssue(.imagesUnavailable)), CoverArtist.Style.all)
        #endif
    }

    static func stream(_ concept: CoverConcept, style: CoverArtist.Style, limit: Int) -> AsyncThrowingStream<CoverEngine.Image, Error> {
        let (stream, continuation) = AsyncThrowingStream<CoverEngine.Image, Error>.makeStream()
        #if canImport(ImagePlayground)
        let task = Task {
            do {
                let creator = try await ImageCreator()
                let chosen = creator.availableStyles.first { $0.id == style.id } ?? .illustration
                let concepts = concept.phrases.map { ImagePlaygroundConcept.text($0) }
                if #available(macOS 26.4, iOS 26.4, *) {
                    var options = ImagePlaygroundOptions()
                    options.creationVariety = .high
                    options.personalization = .disabled
                    if #available(macOS 27.0, iOS 27.0, *) {
                        options.creationStrategy = .generateNew
                        options.sizeSpecification = .closest(to: CGSize(width: 1024, height: 1024))
                    }
                    for try await created in creator.images(for: concepts, style: chosen, options: options, limit: limit) {
                        continuation.yield(CoverEngine.Image(image: created.cgImage))
                    }
                } else {
                    for try await created in creator.images(for: concepts, style: chosen, limit: limit) {
                        continuation.yield(CoverEngine.Image(image: created.cgImage))
                    }
                }
                continuation.finish()
            } catch {
                continuation.finish(throwing: error)
            }
        }
        continuation.onTermination = { _ in task.cancel() }
        #else
        continuation.finish(throwing: IntelligenceIssue(.imagesUnavailable))
        #endif
        return stream
    }

    /// The musician-facing issue for an Image Playground error, nil for cancellation or an unrelated error.
    static func issue(for error: any Error) -> IntelligenceIssue? {
        #if canImport(ImagePlayground)
        guard let error = error as? ImageCreator.Error else { return nil }
        switch error {
        case .notSupported: return IntelligenceIssue(.imagesNotSupported)
        case .unavailable: return IntelligenceIssue(.imagesUnavailable)
        case .creationCancelled: return nil
        case .faceInImageTooSmall, .conceptsRequirePersonIdentity: return IntelligenceIssue(.imagesNeedPerson)
        case .unsupportedLanguage: return IntelligenceIssue(.unsupportedLanguage, message: "Image Playground can’t read this brief’s language.")
        case .unsupportedInputImage: return IntelligenceIssue(.failed, message: "Image Playground couldn’t use the starting image.")
        case .backgroundCreationForbidden:
            return IntelligenceIssue(.failed, title: "Keep Cantis open", message: "Covers can only be made while Cantis is in front.",
                                     recovery: "Come back to Cantis and try again.")
        case .creationFailed: return IntelligenceIssue(.failed, message: "Image Playground couldn’t make this cover.")
        @unknown default: return IntelligenceIssue(.failed, message: error.localizedDescription)
        }
        #else
        return nil
        #endif
    }
}

#if canImport(ImagePlayground)
extension View {
    /// Opens Apple's Image Playground sheet seeded with the artist's concept (or the brief) and, when given, a
    /// starting image such as a candidate or the take's current cover. The chosen image is handed back as a file URL
    /// in a temporary location; pass it to `CoverArtist.adoptPlaygroundImage(at:)` or straight to the take's cover.
    func coverPlaygroundSheet(isPresented: Binding<Bool>, artist: CoverArtist, source: CGImage? = nil,
                              onImage: @escaping (URL) -> Void) -> some View {
        modifier(CoverPlaygroundSheet(isPresented: isPresented, artist: artist, source: source, onImage: onImage))
    }
}

private struct CoverPlaygroundSheet: ViewModifier {
    @Binding var isPresented: Bool
    let artist: CoverArtist
    let source: CGImage?
    let onImage: (URL) -> Void

    func body(content: Content) -> some View {
        let concepts: [ImagePlaygroundConcept] = {
            if let concept = artist.concept { return concept.phrases.map { .text($0) } }
            guard let brief = artist.brief else { return [] }
            let text = [brief.description, CoverConceptPrompt.lyricExcerpt(brief.lyrics)].filter { !$0.isEmpty }.joined(separator: "\n")
            return text.isEmpty ? [] : [.extracted(from: text, title: brief.title.isEmpty ? nil : brief.title)]
        }()
        let allowed = artist.styles.compactMap(Self.playgroundStyle)
        let selected = Self.playgroundStyle(artist.style) ?? .illustration
        let sheet = content
            .imagePlaygroundSheet(isPresented: $isPresented, concepts: concepts,
                                  sourceImage: source.map { Image(decorative: $0, scale: 1) },
                                  onCompletion: onImage)
            .imagePlaygroundGenerationStyle(selected, in: allowed.isEmpty ? [.illustration, .animation, .sketch] : allowed)
        if #available(macOS 26.4, iOS 26.4, *) {
            var options = ImagePlaygroundOptions()
            options.personalization = .disabled
            return AnyView(sheet.imagePlaygroundOptions(options))
        }
        return AnyView(sheet)
    }

    static func playgroundStyle(_ style: CoverArtist.Style) -> ImagePlaygroundStyle? {
        switch style.id {
        case CoverArtist.Style.illustration.id: .illustration
        case CoverArtist.Style.animation.id: .animation
        case CoverArtist.Style.sketch.id: .sketch
        default: nil
        }
    }
}
#endif

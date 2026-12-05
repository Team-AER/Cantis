import CoreGraphics
import Foundation
import Observation
#if canImport(FoundationModels)
import FoundationModels
#endif
#if canImport(ImagePlayground)
import ImagePlayground
#endif

/// Makes album covers for a take, inside Cantis and in its own visual language, steered by the musician. Shared by the
/// Mac and iPhone/iPad apps.
///
/// 1. **Art direction.** Foundation Models reads the brief, tags, lyrics and the musician's guidance and returns a
///    `CoverSpec`: a motif, composition, palette of studio inks, print texture, mood and a caption.
/// 2. **Pressed covers.** Cantis's press (`CoverPress`) renders the spec into `candidateCount` sleeves that differ by
///    seed and composition variant. This works wherever Foundation Models works.
/// 3. **Painted covers.** Only where Image Playground's `ImageCreator` really works on the device
///    (`capability == .pressedAndPainted`) and the guidance asks for them, it paints from the spec too, and each
///    painting gets the press's treatment so it still looks like a Cantis pressing.
///
/// Call `prepare()` once, then `make(_:guidance:)`. `steer(_:)` applies the musician's chips at once and presses the
/// set again (a new "more like…" nudge asks Apple Intelligence to direct again first); `tryAgain()` presses fresh seeds;
/// `remix(candidate:)` keeps a candidate's composition and varies its details; `cancel()` stops. `present(chosen:)`
/// offers an image of the musician's own, plain and treated in a few palettes. Failures arrive as
/// `.failed(IntelligenceIssue)`.
///
/// Under the Debug launch argument `--ui-demo-intelligence` the art direction comes from canned specs
/// (`CoverSpec.fallback(for:)`); the press is always real.
@MainActor @Observable
final class CoverArtist {
    struct Candidate: Identifiable, Equatable, @unchecked Sendable {
        enum Source: Equatable, Sendable {
            /// Rendered by Cantis's press.
            case pressed
            /// Painted by Image Playground, then treated by the press.
            case painted
            /// An image the musician chose, plain or treated.
            case chosen
        }

        let id = UUID()
        let image: CGImage
        let source: Source
        let seed: UInt64
        let variant: Int
        let spec: CoverSpec

        static func == (lhs: Candidate, rhs: Candidate) -> Bool { lhs.id == rhs.id }
    }

    enum State: Equatable {
        case idle
        /// Apple Intelligence is art-directing the sleeve.
        case directing
        /// The press is rendering candidates; `candidates` fills as each is pressed.
        case pressing
        /// Image Playground is painting.
        case painting
        case finished
        case cancelled
        case failed(IntelligenceIssue)
    }

    enum Capability: Equatable, Sendable {
        /// Not checked yet; call `prepare()`.
        case unknown
        /// Covers are art-directed by Apple Intelligence and pressed by Cantis.
        case pressed
        /// Painted covers are available too.
        case pressedAndPainted
        case unavailable(IntelligenceIssue)

        /// Covers can be made.
        var canMake: Bool { self == .pressed || self == .pressedAndPainted }
    }

    /// How many candidates one pressing makes.
    static let candidateCount = 4
    /// How many painted candidates join them where Image Playground can paint.
    static let paintedCount = 2

    private(set) var state = State.idle
    private(set) var capability = Capability.unknown
    /// Apple Intelligence's direction with the musician's guidance applied: what the candidates are pressed from.
    private(set) var spec: CoverSpec?
    /// The musician's steering.
    private(set) var guidance = CoverGuidance.none
    private(set) var candidates: [Candidate] = []
    private(set) var brief: CoverBrief?

    @ObservationIgnored private let engine: CoverEngine
    @ObservationIgnored private var task: Task<Void, Never>?
    @ObservationIgnored private var generation = 0
    /// Apple Intelligence's own direction, before guidance.
    @ObservationIgnored private var directed: CoverSpec?
    @ObservationIgnored private var directedNudge = ""
    /// Advances with each Try again, so seeds are fresh but reproducible.
    @ObservationIgnored private var round: UInt64 = 0

    init(engine: CoverEngine = .automatic) {
        self.engine = engine
    }

    isolated deinit { task?.cancel() }

    var isWorking: Bool { [.directing, .pressing, .painting].contains(state) }
    var issue: IntelligenceIssue? {
        if case .failed(let issue) = state { issue } else { nil }
    }

    /// Finds out what this device can do. Safe to call more than once.
    func prepare() async {
        capability = await engine.prepare()
    }

    /// Art-directs a sleeve for the brief and presses candidates from it.
    func make(_ brief: CoverBrief, guidance: CoverGuidance = .none) {
        self.brief = brief
        self.guidance = guidance
        round = 0
        directed = nil
        direct()
    }

    /// Applies the musician's guidance. Chips re-press at once; a new "more like…" nudge directs again first.
    func steer(_ guidance: CoverGuidance) {
        let renudged = guidance.trimmedNudge != directedNudge
        self.guidance = guidance
        guard brief != nil else { return }
        if renudged || directed == nil {
            direct()
        } else if let directed {
            press(directed.applying(guidance))
        }
    }

    /// A fresh set from the same direction.
    func tryAgain() {
        guard let spec else { return }
        round &+= 1
        press(spec)
    }

    /// Keeps a candidate's composition and varies its details: the candidate first, then new pressings beside it.
    func remix(candidate: Candidate) {
        guard candidate.source == .pressed else { return }
        let run = begin(.pressing)
        candidates = [candidate]
        spec = candidate.spec
        task = Task { [weak self] in
            let seeds = (1..<Self.candidateCount).map { candidate.seed &+ UInt64($0) &* 0x2545_F491_4F6C_DD1D }
            for seed in seeds {
                let image = await Self.pressed(candidate.spec, seed: seed, variant: candidate.variant)
                guard let self, self.generation == run, !Task.isCancelled else { return }
                if let image {
                    self.candidates.append(Candidate(image: image, source: .pressed, seed: seed, variant: candidate.variant,
                                                     spec: candidate.spec))
                }
            }
            guard let self, self.generation == run else { return }
            self.state = .finished
        }
    }

    /// Offers an image the musician chose: as it is, then treated in the press's inks.
    func present(chosen image: CGImage) {
        let run = begin(.pressing)
        let base = spec ?? CoverSpec.fallback(for: brief ?? CoverBrief(description: ""))
        candidates = [Candidate(image: image, source: .chosen, seed: 0, variant: 0, spec: base)]
        let palettes = [base.palette] + [CoverPalette.cobaltNight, .neonDusk, .paperInk].filter { $0 != base.palette }
        task = Task { [weak self] in
            for (index, palette) in palettes.prefix(Self.candidateCount - 1).enumerated() {
                var spec = base
                spec.palette = palette
                if index > 0 { spec.texture = index == 1 ? .halftone : .riso }
                let treated = await Self.treated(image, spec: spec, seed: UInt64(index + 1))
                guard let self, self.generation == run, !Task.isCancelled else { return }
                if let treated {
                    self.candidates.append(Candidate(image: treated, source: .chosen, seed: UInt64(index + 1), variant: 0, spec: spec))
                }
            }
            guard let self, self.generation == run else { return }
            self.state = .finished
        }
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
        spec = nil
        directed = nil
        directedNudge = ""
        guidance = .none
        brief = nil
        round = 0
        state = .idle
    }

    // MARK: Running

    private func begin(_ state: State) -> Int {
        generation &+= 1
        task?.cancel()
        self.state = state
        return generation
    }

    private func direct() {
        guard let brief else { return }
        let guidance = guidance
        let run = begin(.directing)
        task = Task { [weak self, engine] in
            do {
                if self?.capability == .unknown { await self?.prepare() }
                guard let capability = self?.capability else { return }
                if case .unavailable(let issue) = capability { throw issue }
                let directed = try await engine.direct(brief, guidance)
                try Task.checkCancellation()
                guard let self, self.generation == run else { return }
                self.directed = directed
                self.directedNudge = guidance.trimmedNudge
                self.press(directed.applying(self.guidance), continuing: run)
            } catch {
                guard let self, self.generation == run else { return }
                self.state = Self.issue(for: error).map(State.failed) ?? .cancelled
            }
        }
    }

    /// Presses the candidates for `spec`, then paints where it can and the guidance asks.
    private func press(_ spec: CoverSpec, continuing _: Int? = nil) {
        let run = begin(.pressing)
        self.spec = spec
        candidates = []
        let base = Self.seed(for: brief, round: round)
        let paints = capability == .pressedAndPainted && guidance.includesPainted
        task = Task { [weak self, engine] in
            // All candidates press at once; they join the crate in order, a beat apart, so the crate fills like hands
            // pulling sleeves.
            let pressings = (0..<Self.candidateCount).map { index in
                let seed = base &+ UInt64(index) &* 0x9E37_79B9_7F4A_7C15
                let variant = index % CoverPress.variants
                return (seed, variant, Task.detached(priority: .userInitiated) { CoverPress.render(spec, seed: seed, variant: variant).map(Box.init) })
            }
            for (seed, variant, pressing) in pressings {
                let image = await pressing.value?.image
                guard let self, self.generation == run, !Task.isCancelled else { return pressings.forEach { $0.2.cancel() } }
                if let image {
                    self.candidates.append(Candidate(image: image, source: .pressed, seed: seed, variant: variant, spec: spec))
                }
                try? await Task.sleep(for: .milliseconds(140))
            }
            guard let self, self.generation == run else { return }
            guard paints else {
                self.state = self.candidates.isEmpty ? .failed(IntelligenceIssue(.failed, message: "The press couldn’t print this cover.")) : .finished
                return
            }
            self.state = .painting
            do {
                for try await painting in engine.paint(spec, Self.paintedCount) {
                    let treated = await Self.treated(painting.image, spec: spec, seed: base)
                    guard self.generation == run, !Task.isCancelled else { return }
                    if let treated {
                        self.candidates.append(Candidate(image: treated, source: .painted, seed: base, variant: 0, spec: spec))
                    }
                }
                guard self.generation == run else { return }
                self.state = .finished
            } catch {
                guard self.generation == run else { return }
                // Pressed candidates are still there; a painting that fails says why without taking them away.
                self.state = Self.issue(for: error).map(State.failed) ?? .finished
            }
        }
    }

    private struct Box: @unchecked Sendable {
        let image: CGImage
    }

    private static func pressed(_ spec: CoverSpec, seed: UInt64, variant: Int) async -> CGImage? {
        await Task.detached(priority: .userInitiated) { CoverPress.render(spec, seed: seed, variant: variant).map(Box.init) }.value?.image
    }

    private static func treated(_ image: CGImage, spec: CoverSpec, seed: UInt64) async -> CGImage? {
        let source = Box(image: image)
        return await Task.detached(priority: .userInitiated) { CoverPress.treat(source.image, with: spec, seed: seed).map(Box.init) }.value?.image
    }

    /// Seeds follow the take, so its covers are reproducible, and move on with each Try again.
    nonisolated static func seed(for brief: CoverBrief?, round: UInt64) -> UInt64 {
        let text = (brief?.title ?? "") + "|" + (brief?.description ?? "")
        let hash = text.utf8.reduce(14_695_981_039_346_656_037 as UInt64) { ($0 ^ UInt64($1)) &* 1_099_511_628_211 }
        return hash &+ round &* 0xD1B5_4A32_D192_ED03
    }

    nonisolated static func issue(for error: any Error) -> IntelligenceIssue? {
        if error is CancellationError { return nil }
        if let issue = error as? IntelligenceIssue { return issue }
        if let issue = CoverPaintings.issue(for: error) { return issue }
        #if canImport(FoundationModels)
        if #available(macOS 26.0, iOS 26.0, *) { return IntelligenceIssue.from(languageModelError: error) }
        #endif
        return IntelligenceIssue(.failed, message: error.localizedDescription)
    }
}

/// Where `CoverArtist` gets its direction and paintings: Apple Intelligence, the Debug stand-in, or a test double. The
/// press is not part of it: it is always Cantis's own.
struct CoverEngine: Sendable {
    /// A painted image, boxed so it can cross from Image Playground's sequence to the main actor.
    struct Image: @unchecked Sendable {
        let image: CGImage
    }

    var prepare: @Sendable () async -> CoverArtist.Capability
    var direct: @Sendable (CoverBrief, CoverGuidance) async throws -> CoverSpec
    var paint: @Sendable (CoverSpec, Int) -> AsyncThrowingStream<Image, Error>

    /// Apple Intelligence, or the stand-in under `--ui-demo-intelligence` in Debug builds.
    static var automatic: CoverEngine {
        #if DEBUG
        if IntelligenceDemo.isEnabled { return IntelligenceDemo.coverEngine }
        #endif
        return appleIntelligence
    }

    static var appleIntelligence: CoverEngine {
        CoverEngine(prepare: { await CoverPaintings.prepare() },
                    direct: { brief, guidance in try await CoverDirection.make(brief, guidance: guidance) },
                    paint: { spec, limit in CoverPaintings.stream(spec, limit: limit) })
    }
}

/// Step 1 with Foundation Models.
enum CoverDirection {
    static func make(_ brief: CoverBrief, guidance: CoverGuidance) async throws -> CoverSpec {
        #if canImport(FoundationModels)
        if #available(macOS 26.0, iOS 26.0, *) {
            if case .unavailable(let issue) = IntelligenceAvailability.languageModel() { throw issue }
            let session = LanguageModelSession(instructions: CoverSpecPrompt.instructions)
            let response = try await session.respond(to: CoverSpecPrompt.make(brief, guidance: guidance),
                                                     generating: GeneratedCoverSpec.self,
                                                     options: GenerationOptions(temperature: 0.9))
            return CoverSpec(generated: response.content, brief: brief)
        }
        #endif
        return CoverSpec.fallback(for: brief)
    }
}

/// Painted covers with Image Playground's `ImageCreator`, where it works.
enum CoverPaintings {
    static func prepare() async -> CoverArtist.Capability {
        #if canImport(FoundationModels)
        if #available(macOS 26.0, iOS 26.0, *), case .unavailable(let issue) = IntelligenceAvailability.languageModel() {
            return .unavailable(issue)
        }
        #else
        return .unavailable(IntelligenceIssue(.deviceNotEligible))
        #endif
        #if canImport(ImagePlayground)
        // A creator that can't be made, or offers no style, means painting can't work here: offer pressing alone.
        if let creator = try? await ImageCreator(), !creator.availableStyles.isEmpty { return .pressedAndPainted }
        #endif
        return .pressed
    }

    static func stream(_ spec: CoverSpec, limit: Int) -> AsyncThrowingStream<CoverEngine.Image, Error> {
        let (stream, continuation) = AsyncThrowingStream<CoverEngine.Image, Error>.makeStream()
        #if canImport(ImagePlayground)
        let task = Task {
            do {
                let creator = try await ImageCreator()
                let style = [ImagePlaygroundStyle.illustration, .animation, .sketch].first { creator.availableStyles.contains($0) }
                    ?? creator.availableStyles.first ?? .illustration
                let phrases = ([spec.subject] + spec.phrases).filter { !$0.isEmpty }
                let concepts = phrases.map { ImagePlaygroundConcept.text($0) }
                for try await created in creator.images(for: concepts, style: style, limit: limit) {
                    continuation.yield(CoverEngine.Image(image: created.cgImage))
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
            return IntelligenceIssue(.failed, title: "Keep Cantis open", message: "Painted covers can only be made while Cantis is in front.",
                                     recovery: "Come back to Cantis and try again.")
        case .creationFailed: return IntelligenceIssue(.failed, message: "Image Playground couldn’t paint this cover.")
        @unknown default: return IntelligenceIssue(.failed, message: error.localizedDescription)
        }
        #else
        return nil
        #endif
    }
}

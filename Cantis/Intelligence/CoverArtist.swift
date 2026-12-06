import CoreGraphics
import Foundation
import Observation
#if canImport(FoundationModels)
import FoundationModels
#endif
#if canImport(ImagePlayground)
import ImagePlayground
#endif

/// Makes album covers for a take, inside Cantis's cover desk, guided by the take and steered by the musician. Shared
/// by the Mac and iPhone/iPad apps.
///
/// Apple Intelligence image generation is the default. What it looks like depends on the device (`Capability`):
///
/// - **Automatic** (`ImageCreator` works): Foundation Models art-directs the sleeve, `CoverGuidance` turns the take
///   and the direction into concepts, and Image Playground draws `candidateCount` covers into the crate, starting from
///   a Cantis pressed sleeve. Each develops onto its sleeve as it arrives.
/// - **Image Playground** (`ImageCreator` isn't supported, as on the 27 releases, but Image Playground's view
///   controller is): the same direction and concepts seed Image Playground's own view controller, embedded inline in
///   the desk where the crate stands (`ImagePlaygroundSurface`), with the pressed sleeve as its source image. The
///   musician watches it draw and chooses Done; that image develops onto the jacket.
/// - **Studio prints** (no Apple Intelligence image generation here): Cantis's press renders the direction into
///   sleeves in the studio's inks, and `note` says why, in one line.
///
/// Call `prepare()` once, then `make(_:steering:route:)`. `steer(_:)` applies the musician's chips (a new "more
/// like…" nudge asks Apple Intelligence to direct again first); `tryAgain()` draws a fresh round; `remix(candidate:)`
/// varies a pressed candidate; `cancel()` stops. `present(chosen:)` offers an image of the musician's own, plain and
/// treated in a few palettes. `adopt(playgroundImage:)` takes the image Image Playground returns. Failures arrive as
/// `.failed(IntelligenceIssue)`.
///
/// Under the Debug launch argument `--ui-demo-intelligence` the art direction comes from canned specs and the
/// automatic covers are stand-ins; `--ui-cover-capability` picks the capability (see `IntelligenceDemo`).
@MainActor @Observable
final class CoverArtist {
    struct Candidate: Identifiable, Equatable, @unchecked Sendable {
        enum Source: Equatable, Sendable {
            /// Rendered by Cantis's press.
            case pressed
            /// Drawn by Apple Intelligence's image generation, plain or with the studio print finish.
            case generated
            /// An image the musician chose, plain or treated.
            case chosen
        }

        let id = UUID()
        let image: CGImage
        let source: Source
        let seed: UInt64
        let variant: Int
        let spec: CoverSpec
        /// A generated image as drawn, before any studio print finish, so the finish can be turned off again.
        var original: CGImage?

        static func == (lhs: Candidate, rhs: Candidate) -> Bool { lhs.id == rhs.id }
    }

    enum State: Equatable {
        case idle
        /// Apple Intelligence is art-directing the sleeve.
        case directing
        /// The press is rendering candidates; `candidates` fills as each is pressed.
        case pressing
        /// Image Playground is drawing candidates into the crate.
        case generating
        /// Image Playground's view controller is seeded and in the desk, waiting for the musician.
        case inPlayground
        case finished
        case cancelled
        case failed(IntelligenceIssue)
    }

    /// What this device can do for covers.
    enum Capability: Equatable, Sendable {
        /// Not checked yet; call `prepare()`.
        case unknown
        /// Image Playground draws covers without the musician's hands: `ImageCreator` works.
        case automatic
        /// Image Playground's view controller works, embedded in the desk, but can't run unattended.
        case playground
        /// No Apple Intelligence image generation here: covers are art-directed and pressed by Cantis.
        case pressed
        case unavailable(IntelligenceIssue)

        /// Covers can be made.
        var canMake: Bool { route != nil }

        /// The route a cover session takes by default.
        var route: Route? {
            switch self {
            case .automatic: .generated
            case .playground: .playground
            case .pressed: .pressed
            case .unknown, .unavailable: nil
            }
        }

        /// Whether a new take can get an Apple Intelligence cover while it renders, with nobody at the controls.
        var drawsUnattended: Bool { self == .automatic }

        /// How a new take's cover is made with nobody at the controls: drawn where Image Playground can draw
        /// unattended, otherwise a studio print (Image Playground's view controller needs the musician).
        var unattendedRoute: Route { drawsUnattended ? .generated : .pressed }

        /// Picks the capability from what the device reports. Image generation wins wherever it works, even when the
        /// language model can't art-direct (the guidance then comes from the take alone); the press needs the
        /// language model, as before.
        static func route(languageModel: IntelligenceAvailability, creatorWorks: Bool, playgroundAvailable: Bool) -> Capability {
            if creatorWorks { return .automatic }
            if playgroundAvailable { return .playground }
            if case .unavailable(let issue) = languageModel { return .unavailable(issue) }
            return .pressed
        }
    }

    /// How one cover session makes its covers.
    enum Route: Equatable, Sendable {
        /// Pressed by Cantis.
        case pressed
        /// Drawn by Image Playground into the crate.
        case generated
        /// Drawn in Image Playground's view controller, embedded in the desk.
        case playground
        /// An image of the musician's own, plain and treated.
        case treating
    }

    /// How many candidates one round makes.
    static let candidateCount = 4

    private(set) var state = State.idle
    private(set) var capability = Capability.unknown
    /// The route this session takes.
    private(set) var route = Route.pressed
    /// Apple Intelligence's direction with the musician's steering applied.
    private(set) var spec: CoverSpec?
    /// What Image Playground is given: concepts, caption, style and source sleeve.
    private(set) var plan: CoverGuidance.Plan?
    /// The pressed sleeve Image Playground starts from.
    private(set) var source: CGImage?
    /// Advances whenever the embedded Image Playground needs new concepts or a new source. Image Playground reads its
    /// concepts once, when it appears, so the desk makes a fresh controller for each revision.
    private(set) var revision = 0
    /// The musician's steering.
    private(set) var steering = CoverSteering.none
    private(set) var candidates: [Candidate] = []
    private(set) var brief: CoverBrief?
    /// One quiet line when covers fell back to studio prints, saying why.
    private(set) var note: String?

    @ObservationIgnored private let engine: CoverEngine
    @ObservationIgnored private var task: Task<Void, Never>?
    @ObservationIgnored private var generation = 0
    /// Apple Intelligence's own direction, before steering.
    @ObservationIgnored private var directed: CoverSpec?
    @ObservationIgnored private var directedNudge = ""
    /// Advances with each Try again, so seeds are fresh but reproducible.
    @ObservationIgnored private var round: UInt64 = 0
    /// The route `make` asked for, if it overrode the device's default.
    @ObservationIgnored private var requestedRoute: Route?

    init(engine: CoverEngine = .automatic) {
        self.engine = engine
    }

    isolated deinit { task?.cancel() }

    var isWorking: Bool { [.directing, .pressing, .generating].contains(state) }
    var issue: IntelligenceIssue? {
        if case .failed(let issue) = state { issue } else { nil }
    }

    /// The controls the desk shows for this session.
    var controls: [CoverControl] { CoverControl.offered(for: route) }

    /// Finds out what this device can do. Safe to call more than once.
    func prepare() async {
        capability = await engine.prepare()
        if brief == nil { route = capability.route ?? .pressed }
    }

    /// Art-directs a sleeve for the brief and makes covers on `route`, or on the device's default route.
    func make(_ brief: CoverBrief, steering: CoverSteering = .none, route: Route? = nil) {
        self.brief = brief
        self.steering = steering
        requestedRoute = route
        self.route = route ?? capability.route ?? .pressed
        note = nil
        round = 0
        directed = nil
        direct()
    }

    /// Applies the musician's steering. Chips act at once; a new "more like…" nudge directs again first. The studio
    /// print finish alone re-finishes the covers already drawn rather than drawing new ones.
    func steer(_ steering: CoverSteering) {
        let old = self.steering
        let renudged = steering.trimmedNudge != directedNudge
        self.steering = steering
        guard brief != nil else { return }
        var unchanged = old
        unchanged.studioPrint = steering.studioPrint
        if unchanged == steering, !renudged, directed != nil {
            if route == .generated { refinish() }
            return
        }
        if renudged || directed == nil {
            direct()
        } else if let directed {
            realize(directed.applying(steering))
        }
    }

    /// A fresh round from the same direction.
    func tryAgain() {
        guard let spec else { return }
        round &+= 1
        realize(spec)
    }

    /// Keeps a pressed candidate's composition and varies its details: the candidate first, then new pressings.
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
        route = .treating
        note = nil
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

    /// Takes the image the musician chose in the embedded Image Playground: given the studio print finish when that
    /// is on (as drawn if the finish can't be applied), and added to the candidates. Returns the candidate to use, or
    /// nil when the session moved on while the finish was applied (a steering chip, Close, another take), so the
    /// drawing never lands on a run it wasn't made for.
    func adopt(playgroundImage image: CGImage) async -> Candidate? {
        guard route == .playground, let spec = spec ?? plan?.source.spec else { return nil }
        let seed = plan?.source.seed ?? 0
        let run = generation, drawnIn = revision
        let finished = await Self.finish(image, spec: spec, seed: seed, studioPrint: steering.studioPrint)
        guard generation == run, revision == drawnIn, route == .playground else { return nil }
        let candidate = Candidate(image: finished, source: .generated, seed: seed, variant: 0, spec: spec, original: image)
        candidates.append(candidate)
        state = .finished
        return candidate
    }

    func cancel() {
        guard isWorking || state == .inPlayground else { return }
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
        plan = nil
        source = nil
        note = nil
        directed = nil
        directedNudge = ""
        steering = .none
        brief = nil
        round = 0
        requestedRoute = nil
        route = capability.route ?? .pressed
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
        let steering = steering
        let run = begin(.directing)
        task = Task { [weak self, engine] in
            do {
                if self?.capability == .unknown {
                    await self?.prepare()
                    if let self, self.requestedRoute == nil { self.route = self.capability.route ?? .pressed }
                }
                guard let capability = self?.capability else { return }
                if case .unavailable(let issue) = capability { throw issue }
                let directed: CoverSpec
                do {
                    directed = try await engine.direct(brief, steering)
                } catch let error where !(error is CancellationError) && !Task.isCancelled
                    && (self?.route).map(Self.drawsWithoutDirection) == true {
                    // Image generation doesn't need the language model's direction: a refusal, an unsupported language
                    // or an overlong brief draws from the take alone rather than ending the session (Image
                    // Playground's route has no Try again).
                    directed = CoverSpec.fallback(for: brief)
                }
                try Task.checkCancellation()
                guard let self, self.generation == run else { return }
                self.directed = directed
                self.directedNudge = steering.trimmedNudge
                self.realize(directed.applying(self.steering))
            } catch {
                guard let self, self.generation == run else { return }
                self.state = Self.issue(for: error).map(State.failed) ?? .cancelled
            }
        }
    }

    /// Makes covers for `spec` on the session's route.
    private func realize(_ spec: CoverSpec) {
        self.spec = spec
        if let brief { plan = CoverGuidance.plan(brief: brief, spec: spec, steering: steering, round: round) }
        switch route {
        case .pressed, .treating: press(spec)
        case .generated: generate(spec)
        case .playground: seedPlayground()
        }
    }

    /// Presses the candidates for `spec`.
    private func press(_ spec: CoverSpec) {
        let run = begin(.pressing)
        self.spec = spec
        candidates = []
        if capability == .pressed, requestedRoute == nil, note == nil { note = Self.pressedNote }
        let base = Self.seed(for: brief, round: round)
        task = Task { [weak self] in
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
            self.state = self.candidates.isEmpty ? .failed(IntelligenceIssue(.failed, message: "The press couldn’t print this cover.")) : .finished
        }
    }

    /// Draws the candidates with Image Playground, from the plan and the pressed source sleeve. A failure that means
    /// image generation can't work here falls back to pressing, quietly, with a note.
    private func generate(_ spec: CoverSpec) {
        guard let plan else { return press(spec) }
        let run = begin(.generating)
        candidates = []
        let studioPrint = steering.studioPrint
        task = Task { [weak self, engine] in
            let source = await Self.pressed(plan.source.spec, seed: plan.source.seed, variant: plan.source.variant)
            guard let self, self.generation == run, !Task.isCancelled else { return }
            self.source = source
            do {
                for try await drawn in engine.generate(plan, source.map(CoverEngine.Image.init), Self.candidateCount) {
                    let finished = await Self.finish(drawn.image, spec: spec, seed: plan.source.seed, studioPrint: studioPrint)
                    guard self.generation == run, !Task.isCancelled else { return }
                    self.candidates.append(Candidate(image: finished, source: .generated, seed: plan.source.seed, variant: 0,
                                                     spec: spec, original: drawn.image))
                }
                guard self.generation == run else { return }
                self.state = self.candidates.isEmpty ? .failed(IntelligenceIssue(.failed, message: "Image Playground drew nothing for this cover.")) : .finished
            } catch {
                guard self.generation == run else { return }
                let issue = Self.issue(for: error)
                if self.candidates.isEmpty, let issue, Self.fallsBackToPress(issue) {
                    // Image generation can't work here after all: studio prints, with a line saying why.
                    self.route = .pressed
                    self.note = Self.fallbackNote
                    self.press(spec)
                } else {
                    self.state = issue.map(State.failed) ?? (self.candidates.isEmpty ? .cancelled : .finished)
                }
            }
        }
    }

    /// Re-finishes the generated candidates after the studio print finish was turned on or off.
    private func refinish() {
        guard let spec, !candidates.isEmpty, candidates.allSatisfy({ $0.original != nil }) else { return }
        let run = begin(.generating)
        let studioPrint = steering.studioPrint
        let originals = candidates
        task = Task { [weak self] in
            var refinished: [Candidate] = []
            for candidate in originals {
                guard let original = candidate.original else { continue }
                let image = await Self.finish(original, spec: spec, seed: candidate.seed, studioPrint: studioPrint)
                refinished.append(Candidate(image: image, source: .generated, seed: candidate.seed, variant: 0, spec: spec,
                                            original: original))
            }
            guard let self, self.generation == run, !Task.isCancelled else { return }
            self.candidates = refinished
            self.state = .finished
        }
    }

    /// Presses the source sleeve and hands Image Playground's embedded controller a new revision of the plan.
    private func seedPlayground() {
        guard let plan else { return }
        let run = begin(.directing)
        candidates = []
        task = Task { [weak self] in
            let source = await Self.pressed(plan.source.spec, seed: plan.source.seed, variant: plan.source.variant)
            guard let self, self.generation == run, !Task.isCancelled else { return }
            self.source = source
            self.revision &+= 1
            self.state = .inPlayground
        }
    }

    static let pressedNote = "Image Playground isn’t available here, so these are studio prints."
    static let fallbackNote = "Apple Intelligence couldn’t draw images here, so these are studio prints."

    /// Routes whose covers can be drawn from the take alone when Apple Intelligence's direction fails.
    static func drawsWithoutDirection(_ route: Route) -> Bool {
        route == .generated || route == .playground
    }

    /// Issues that mean image generation can't work on this device, as opposed to one that failed this time.
    static func fallsBackToPress(_ issue: IntelligenceIssue) -> Bool {
        [.imagesNotSupported, .imagesUnavailable, .appleIntelligenceOff, .deviceNotEligible, .modelNotReady].contains(issue.kind)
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

    /// A generated image as it goes on a sleeve: with the press's ink treatment when the studio print finish is on,
    /// otherwise as drawn. A drawing the press can't treat goes on as drawn rather than being lost.
    private static func finish(_ image: CGImage, spec: CoverSpec, seed: UInt64, studioPrint: Bool) async -> CGImage {
        guard studioPrint else { return image }
        return await treated(image, spec: spec, seed: seed) ?? image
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

/// Where `CoverArtist` gets its capability, direction and generated images: Apple Intelligence, the Debug stand-in, or
/// a test double. The press is not part of it: it is always Cantis's own.
struct CoverEngine: Sendable {
    /// An image, boxed so it can cross from Image Playground's sequence to the main actor.
    struct Image: @unchecked Sendable {
        let image: CGImage
    }

    var prepare: @Sendable () async -> CoverArtist.Capability
    var direct: @Sendable (CoverBrief, CoverSteering) async throws -> CoverSpec
    /// Draws up to the given number of covers from the plan, starting from the source sleeve.
    var generate: @Sendable (CoverGuidance.Plan, Image?, Int) -> AsyncThrowingStream<Image, Error>

    /// Apple Intelligence, or the stand-in under `--ui-demo-intelligence` in Debug builds. In Debug builds
    /// `--ui-cover-capability` overrides what the device reports.
    static var automatic: CoverEngine {
        #if DEBUG
        var engine = IntelligenceDemo.isEnabled ? IntelligenceDemo.coverEngine : appleIntelligence
        if let forced = IntelligenceDemo.forcedCoverCapability { engine.prepare = { forced } }
        return engine
        #else
        return appleIntelligence
        #endif
    }

    static var appleIntelligence: CoverEngine {
        CoverEngine(prepare: { await CoverPaintings.prepare() },
                    direct: { brief, steering in try await CoverDirection.make(brief, steering: steering) },
                    generate: { plan, source, limit in CoverPaintings.stream(plan, source: source, limit: limit) })
    }
}

/// Art direction with Foundation Models.
enum CoverDirection {
    /// Apple Intelligence's direction for the brief. Where the language model can't answer but image generation can
    /// still work, the direction comes from the brief alone (`CoverSpec.fallback(for:)`). Errors (a guardrail refusal,
    /// an unsupported language, an overlong brief) are thrown; `CoverArtist` falls back to the brief on the routes that
    /// draw (`drawsWithoutDirection(_:)`).
    static func make(_ brief: CoverBrief, steering: CoverSteering) async throws -> CoverSpec {
        #if canImport(FoundationModels)
        if #available(macOS 26.0, iOS 26.0, *) {
            guard IntelligenceAvailability.languageModel() == .available else { return CoverSpec.fallback(for: brief) }
            let session = LanguageModelSession(instructions: CoverSpecPrompt.instructions)
            let response = try await session.respond(to: CoverSpecPrompt.make(brief, steering: steering),
                                                     generating: GeneratedCoverSpec.self,
                                                     options: GenerationOptions(temperature: 0.9))
            return CoverSpec(generated: response.content, brief: brief)
        }
        #endif
        return CoverSpec.fallback(for: brief)
    }
}

/// Apple Intelligence image generation: what the device can do, and covers drawn with `ImageCreator` where it works.
enum CoverPaintings {
    static func prepare() async -> CoverArtist.Capability {
        var languageModel = IntelligenceAvailability.unavailable(IntelligenceIssue(.deviceNotEligible))
        #if canImport(FoundationModels)
        if #available(macOS 26.0, iOS 26.0, *) { languageModel = IntelligenceAvailability.languageModel() }
        #endif
        var creatorWorks = false
        var playgroundAvailable = false
        #if canImport(ImagePlayground)
        // A creator that can't be made (`notSupported` on the 27 releases), or offers no style, can't draw unattended.
        if let creator = try? await ImageCreator(), !creator.availableStyles.isEmpty { creatorWorks = true }
        playgroundAvailable = await MainActor.run { ImagePlaygroundViewController.isAvailable }
        #endif
        return .route(languageModel: languageModel, creatorWorks: creatorWorks, playgroundAvailable: playgroundAvailable)
    }

    static func stream(_ plan: CoverGuidance.Plan, source: CoverEngine.Image?, limit: Int) -> AsyncThrowingStream<CoverEngine.Image, Error> {
        let (stream, continuation) = AsyncThrowingStream<CoverEngine.Image, Error>.makeStream()
        #if canImport(ImagePlayground)
        let task = Task {
            do {
                let creator = try await ImageCreator()
                let wanted: ImagePlaygroundStyle = switch plan.style {
                case .illustration: .illustration
                case .animation: .animation
                case .sketch: .sketch
                }
                let style = creator.availableStyles.contains(wanted) ? wanted
                    : [ImagePlaygroundStyle.illustration, .animation, .sketch].first { creator.availableStyles.contains($0) }
                    ?? creator.availableStyles.first ?? .illustration
                var concepts = plan.concepts.map { ImagePlaygroundConcept.text($0) }
                if let source { concepts.append(.image(source.image)) }
                if #available(macOS 26.4, iOS 26.4, *) {
                    var options = ImagePlaygroundOptions()
                    options.personalization = .disabled
                    for try await created in creator.images(for: concepts, style: style, options: options, limit: limit) {
                        continuation.yield(CoverEngine.Image(image: created.cgImage))
                    }
                } else {
                    for try await created in creator.images(for: concepts, style: style, limit: limit) {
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
        case .unsupportedInputImage: return IntelligenceIssue(.failed, message: "Image Playground couldn’t use the starting sleeve.")
        case .backgroundCreationForbidden:
            return IntelligenceIssue(.failed, title: "Keep Cantis open", message: "Covers can only be drawn while Cantis is in front.",
                                     recovery: "Come back to Cantis and try again.")
        case .creationFailed: return IntelligenceIssue(.failed, message: "Image Playground couldn’t draw this cover.")
        @unknown default: return IntelligenceIssue(.failed, message: error.localizedDescription)
        }
        #else
        return nil
        #endif
    }
}

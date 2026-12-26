import Foundation
import Observation

@MainActor
@Observable
final class SettingsViewModel {
    enum QuantizationMode: String, CaseIterable, Identifiable {
        case fp16

        var id: String { rawValue }
    }

    var advancedStudio = false {
        didSet { save(key: Keys.advancedStudio, value: advancedStudio) }
    }

    var quantizationMode: QuantizationMode = .fp16 {
        didSet { save(key: Keys.quantizationMode, value: quantizationMode.rawValue) }
    }

    var restoreTreble = true {
        didSet { save(key: Keys.restoreTreble, value: restoreTreble) }
    }

    var lowMemoryMode = false {
        didSet { save(key: Keys.lowMemoryMode, value: lowMemoryMode) }
    }

    /// Make an album cover with Apple Intelligence alongside each render. Offered only where covers can be made
    /// automatically; off by default, because it draws on the same Mac while the take renders.
    var coverEachTake = false {
        didSet { save(key: Keys.coverEachTake, value: coverEachTake) }
    }



    // MARK: - Generation defaults
    //
    // These seed a fresh `GenerationParameters` when the user opens a new
    // request. They are *not* hard limits — the generation panel can override
    // them per-request.

    var ditVariant: DiTVariant {
        didSet {
            save(key: Keys.ditVariant, value: ditVariant.rawValue)
            guard ditVariant != oldValue else { return }
            defaultNumSteps = ditVariant.defaultNumSteps
            defaultCfgScale = ditVariant.defaultCfgScale
        }
    }

    /// When non-nil, the engine loads weights from a user-added custom model
    /// instead of the built-in `ditVariant` directory. The custom model still
    /// inherits `ditVariant`'s config/step/CFG defaults (its base variant).
    var activeCustomModelID: String? = nil {
        didSet {
            if let id = activeCustomModelID {
                save(key: Keys.activeCustomModelID, value: id)
            } else {
                defaults.removeObject(forKey: Keys.activeCustomModelID)
            }
        }
    }

    var defaultMode: GenerationMode = .text2music {
        didSet { save(key: Keys.defaultMode, value: defaultMode.rawValue) }
    }

    var defaultNumSteps: Int {
        didSet {
            let clamped = max(1, min(ditVariant.maxNumSteps, defaultNumSteps))
            if defaultNumSteps != clamped {
                defaultNumSteps = clamped
            }
            save(key: Keys.defaultNumSteps, value: clamped)
        }
    }

    /// Valid shifts are {1.0, 2.0, 3.0} per upstream `SHIFT_TIMESTEPS`.
    var defaultScheduleShift: Double = 1.0 {
        didSet { save(key: Keys.defaultScheduleShift, value: defaultScheduleShift) }
    }

    /// Default cfgScale; only respected on non-turbo variants. Turbo logs
    /// and ignores anything > 1.0 because CFG is distilled into the weights.
    var defaultCfgScale: Double {
        didSet { save(key: Keys.defaultCfgScale, value: defaultCfgScale) }
    }

    var defaultExportFormat: AudioExportFormat = .stored {
        didSet { save(key: Keys.defaultExportFormat, value: defaultExportFormat.rawValue) }
    }

    // A new checkpoint must show its terms again. Never infer agreement from installed files.
    private(set) var acceptedFlashRevision: String?
    var needsFlashAgreement: Bool { acceptedFlashRevision != FlashCheckpoint.pack.revision }

    func acceptFlashTerms() {
        acceptedFlashRevision = FlashCheckpoint.pack.revision
        save(key: Keys.flashTerms, value: FlashCheckpoint.pack.revision)
    }

    private let defaults: UserDefaults

    init(defaults: UserDefaults = .standard) {
        self.defaults = defaults
        acceptedFlashRevision = defaults.string(forKey: Keys.flashTerms)
        let saved = defaults.string(forKey: Keys.ditVariant).flatMap(DiTVariant.init(rawValue:)) ?? .defaultGenerationVariant
        // A Mac migration can restore an XL selection on a smaller machine.
        let variant: DiTVariant = saved.supportsMemory(AppConstants.physicalMemoryBytes) ? saved : .turbo
        ditVariant = variant
        let steps = defaults.object(forKey: Keys.defaultNumSteps) as? Int ?? variant.defaultNumSteps
        defaultNumSteps = min(variant.maxNumSteps, max(1, steps))
        defaultCfgScale = defaults.object(forKey: Keys.defaultCfgScale) as? Double ?? variant.defaultCfgScale
        loadAll()
    }

    @discardableResult
    func selectModel(_ variant: DiTVariant, customModelID: String? = nil, engine: NativeInferenceEngine) -> Bool {
        guard engine.canBeginModelOperation, variant.supportsMemory(AppConstants.physicalMemoryBytes) else { return false }
        guard ditVariant != variant || activeCustomModelID != customModelID else { return true }
        ditVariant = variant
        activeCustomModelID = customModelID
        engine.unloadModels()
        return true
    }

    func resetToDefaults() {
        advancedStudio = false
        quantizationMode = .fp16
        lowMemoryMode = AppConstants.isLowMemoryMachine
        restoreTreble = true
        coverEachTake = false
        defaultExportFormat = .stored
        ditVariant = .defaultGenerationVariant
        activeCustomModelID = nil
        defaultMode = .text2music
        defaultNumSteps = ditVariant.defaultNumSteps
        defaultScheduleShift = 1.0
        defaultCfgScale = ditVariant.defaultCfgScale
    }

    // MARK: - Persistence

    enum Keys {
        static let flashTerms = "settings.flashTerms"
        static let advancedStudio = "settings.advancedStudio"
        static let quantizationMode = "settings.quantizationMode"
        static let restoreTreble = "settings.restoreTreble"
        static let lowMemoryMode = "settings.lowMemoryMode"
        static let coverEachTake = "settings.coverEachTake"
        static let defaultExportFormat = "settings.defaultExportFormat"
        static let ditVariant = "settings.ditVariant"
        static let activeCustomModelID = "settings.activeCustomModelID"
        static let defaultMode = "settings.defaultMode"
        static let defaultNumSteps = "settings.defaultNumSteps"
        static let defaultScheduleShift = "settings.defaultScheduleShift"
        static let defaultCfgScale = "settings.defaultCfgScale"
    }

    private func loadAll() {
        advancedStudio = defaults.bool(forKey: Keys.advancedStudio)
        if let raw = defaults.string(forKey: Keys.quantizationMode),
           let mode = QuantizationMode(rawValue: raw) {
            quantizationMode = mode
        }
        if defaults.object(forKey: Keys.lowMemoryMode) != nil {
            lowMemoryMode = defaults.bool(forKey: Keys.lowMemoryMode)
        } else if AppConstants.isLowMemoryMachine {
            // First launch on a ≤ 16 GiB Mac — opt them in by default. Setting
            // the property triggers `didSet`, which persists the value, so
            // `CantisApp.init()` will read it on the next launch as well.
            lowMemoryMode = true
        }
        restoreTreble = defaults.object(forKey: Keys.restoreTreble) as? Bool ?? true
        coverEachTake = defaults.bool(forKey: Keys.coverEachTake)
        if let id = defaults.string(forKey: Keys.activeCustomModelID), !id.isEmpty {
            activeCustomModelID = id
        }
        if let raw = defaults.string(forKey: Keys.defaultMode),
           let mode = GenerationMode(rawValue: raw) {
            defaultMode = mode
        }
        if defaults.object(forKey: Keys.defaultScheduleShift) != nil {
            defaultScheduleShift = defaults.double(forKey: Keys.defaultScheduleShift)
        }
        if let raw = defaults.string(forKey: Keys.defaultExportFormat),
           let format = AudioExportFormat(rawValue: raw),
           format.isAvailable {
            defaultExportFormat = format
        }
    }

    private func save(key: String, value: Any) {
        defaults.set(value, forKey: key)
    }
}

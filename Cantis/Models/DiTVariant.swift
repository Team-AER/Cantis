import Foundation

/// Which music checkpoint the engine targets.
enum DiTVariant: String, Codable, CaseIterable, Identifiable, Sendable {
    case turbo
    case flash
    case sft
    case base
    case xlTurbo = "xl-turbo"
    case xlSft   = "xl-sft"
    case xlBase  = "xl-base"

    /// Flash starts new word-based compositions on supported devices.
    #if os(macOS)
    static let defaultGenerationVariant: Self = .flash
    #elseif os(iOS)
    static let defaultGenerationVariant: Self = MobileRenderProfile.supportsFlash ? .flash : .sft
    #else
    static let defaultGenerationVariant: Self = .sft
    #endif

    var id: String { rawValue }

    /// The name musicians see: what the model is good at, in a word. Pickers and lists show this.
    var plainName: String {
        switch self {
        case .flash: "Flash"
        case .sft: "Detailed"
        case .turbo: "Fast"
        case .base: "Exploratory"
        case .xlSft: "Detailed XL"
        case .xlTurbo: "Fast XL"
        case .xlBase: "Exploratory XL"
        }
    }

    /// The plain name as a noun, for titles and sentences: "Detailed model".
    var modelName: String { plainName + " model" }

    /// One plain line on what the model is for.
    var summary: String {
        switch self {
        case .flash: "Writes music from words and optional lyrics on this device."
        case .sft: "Best for finished tracks that follow your description closely."
        case .turbo: "Sketches ideas quickly."
        case .xlTurbo: "A larger version of Fast for Macs with 24 GB of memory or more."
        case .base, .xlBase: "Gives varied takes on a style from a loose description."
        case .xlSft: "A larger Detailed model for tracks that follow your description closely."
        }
    }

    /// The ACE-Step checkpoint's own name, for Model details and logs: "SFT", "XL Turbo".
    var technicalName: String {
        switch self {
        case .flash: plainName
        case .turbo: "Turbo"
        case .sft: "SFT"
        case .base: "Base"
        case .xlTurbo: "XL Turbo"
        case .xlSft: "XL SFT"
        case .xlBase: "XL Base"
        }
    }

    /// The checkpoint and its sampling, for Model details: "SFT · 60 steps".
    var technicalDescription: String {
        technicalName + " · \(defaultNumSteps) steps" + (usesCFGDistillation ? ", CFG-distilled" : "")
    }

    /// Local model directory name and HF repo suffix.
    var mlxDirectoryName: String {
        switch self {
        case .flash:   return "ace-music-v1-flash"
        case .turbo:   return "ace-step-v1.5-mlx"
        case .sft:     return "ace-step-v1.5-sft-mlx"
        case .base:    return "ace-step-v1.5-base-mlx"
        case .xlTurbo: return "ace-step-v1.5-xl-turbo-mlx"
        case .xlSft:   return "ace-step-v1.5-xl-sft-mlx"
        case .xlBase:  return "ace-step-v1.5-xl-base-mlx"
        }
    }

    /// Turbo variants bake CFG into the distillation and ignore `cfgScale > 1`.
    var usesCFGDistillation: Bool {
        switch self {
        case .turbo, .xlTurbo: return true
        default: return false
        }
    }

    /// Whether CFG scale is meaningful for this variant.
    var respectsCFG: Bool { self != .flash && !usesCFGDistillation }

    /// Hard upper bound enforced by the sampler for this variant.
    var maxNumSteps: Int {
        usesCFGDistillation ? 20 : 100
    }

    /// Upstream Gradio UI defaults: turbo=8, base/SFT=60.
    var defaultNumSteps: Int {
        self == .flash ? 15 : (usesCFGDistillation ? 8 : 60)
    }

    /// Upstream pipeline defaults: turbo is CFG-distilled (1.0), base/SFT use 15.0.
    var defaultCfgScale: Double {
        respectsCFG ? 15.0 : 1.0
    }

    /// Whether converted MLX weights exist on HF and the engine can load this variant.
    var isAvailable: Bool {
        switch self {
        case .turbo, .sft, .base: return true
        case .flash, .xlTurbo:
            #if os(macOS)
            return true
            #else
            return false
            #endif
        default: return false
        }
    }

    /// Whether the app can download this variant directly (vs. requiring the conversion script).
    var canDownloadInApp: Bool { isAvailable }

    #if os(macOS)
    /// Device eligibility is separate from catalog validation. Every Mac reads the same catalog.
    func supportsMemory(_ bytes: UInt64) -> Bool {
        self != .xlTurbo || bytes >= AppConstants.fastXLMinimumMemoryBytes
    }
    #endif

    /// Other ACE-Step variants symlink vae/ and text/ from the turbo directory.
    var requiresTurboBase: Bool { self != .turbo && self != .flash }
}

import Foundation

enum AppConstants {
    static let appName = "Cantis"
    static let minimumWindowWidth: Double = 720
    static let minimumWindowHeight: Double = 768

    /// Marketing version from Info.plist (`CFBundleShortVersionString`),
    /// falling back to "dev" for SPM builds where the plist is absent.
    static var appVersion: String {
        Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String ?? "dev"
    }

    // ACE-Step 1.5 model configuration
    static let ditModelName = "acestep-v15-turbo"
    static let aceStepRepoID = "ACE-Step/Ace-Step1.5"

    // Local storage
    static let modelDirectoryName = "Models"
    static let checkpointDirectoryName = "checkpoints"
    static let generatedDirectoryName = "Generated"
    static let diagnosticsDirectoryName = "Diagnostics"

    /// Compose's style chips. The first seven show at once: simple instrumental building blocks a starting piece
    /// is made of. Genres and the larger forms a piece grows into follow under More styles; vocal comes last.
    static let suggestedTags = [
        "piano", "guitar", "soft drums", "bells", "bass", "strings", "gentle",
        "calm", "warm", "instrumental", "acoustic", "synth", "music box", "ambient",
        "lofi", "jazz", "folk", "classical", "electronic", "cinematic", "orchestral",
        "uplifting", "melancholic", "driving", "intimate", "pop", "rock", "hip-hop", "r&b", "dance", "country",
        "reggae", "blues", "soul", "metal", "punk", "latin", "world", "experimental", "vocal"
    ]

    // MARK: - Machine memory tiers
    //
    // ACE-Step 1.5 needs roughly 8–10 GB resident at peak (weight load + DiT
    // activations + VAE decode). Macs at or below 16 GiB need low-memory mode
    // on by default, and machines strictly below 16 GiB get a launch warning
    // because they may swap or run out of memory entirely.

    /// 16 GiB in bytes (matches Apple's binary-GiB reporting).
    static let lowMemoryThresholdBytes: UInt64 = 17_179_869_184

    static let fastXLMinimumMemoryBytes: UInt64 = 24 * 1024 * 1024 * 1024

    /// Physical RAM in bytes for the current machine.
    static var physicalMemoryBytes: UInt64 { ProcessInfo.processInfo.physicalMemory }

    /// True when this Mac has ≤ 16 GiB RAM — low-memory mode should be on by default.
    static var isLowMemoryMachine: Bool { physicalMemoryBytes <= lowMemoryThresholdBytes }

    /// True when this Mac has < 16 GiB RAM — warn the user that the app may swap.
    static var isUnderspecMachine: Bool { physicalMemoryBytes < lowMemoryThresholdBytes }
}

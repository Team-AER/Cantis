import Foundation
@preconcurrency import MLX

enum MLXMemoryBudget {
    static func configure() {
        let lowMemory = UserDefaults.standard.object(forKey: "settings.lowMemoryMode") as? Bool ?? AppConstants.isLowMemoryMachine
        MLX.Memory.cacheLimit = (lowMemory ? 512 : 1024) * 1024 * 1024
    }
}

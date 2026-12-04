import Foundation

// MARK: - Turbo timestep schedule
//
// Mirrors `acestep/inference.py`:
//   raw = [1.0 - i / n for i in range(n)]
//   if shift != 1.0:
//       raw = [shift * t / (1.0 + (shift - 1.0) * t) for t in raw]
//
// Shift transforms:
//   * shift=1.0 → identity (production default per acestep/inference.py:136).
//   * shift=2.0/3.0 compress the late-denoising steps and shift mass toward
//     the start. Empirically shift=3.0 produces ~15-20 % quieter audio.
//
// Upstream caps `infer_steps` at 20.

enum FlowScheduleError: Error, CustomStringConvertible {
    case invalidNumSteps(Int, max: Int)
    case invalidShift(Double)

    var description: String {
        switch self {
        case .invalidNumSteps(let n, let max):
            return "numSteps must be in 1...\(max) (got \(n))"
        case .invalidShift(let s):
            return "scheduleShift must be one of {1.0, 2.0, 3.0} (got \(s))"
        }
    }
}

// Keep old error name as a typealias so any existing catch sites still compile.
typealias TurboScheduleError = FlowScheduleError

/// Build a flow-matching denoising schedule of length `numSteps`. Returns
/// timesteps in descending order, all in (0, 1]. Final step `0` is implicit.
func buildFlowSchedule(numSteps: Int, maxSteps: Int, shift: Double) throws -> [Float] {
    guard (1...maxSteps).contains(numSteps) else {
        throw FlowScheduleError.invalidNumSteps(numSteps, max: maxSteps)
    }
    let validShifts: Set<Double> = [1.0, 2.0, 3.0]
    guard validShifts.contains(shift) else {
        throw FlowScheduleError.invalidShift(shift)
    }
    let raw = (0..<numSteps).map { i in 1.0 - Double(i) / Double(numSteps) }
    if shift == 1.0 { return raw.map(Float.init) }
    return raw.map { t in Float(shift * t / (1.0 + (shift - 1.0) * t)) }
}

func buildTurboSchedule(numSteps: Int, shift: Double) throws -> [Float] {
    try buildFlowSchedule(numSteps: numSteps, maxSteps: 20, shift: shift)
}

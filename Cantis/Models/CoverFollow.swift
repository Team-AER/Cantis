import Foundation

/// How closely a reimagined take follows the clip it came from: the musician's word for upstream ACE-Step's
/// `audio_cover_strength` (`GenerationParameters.coverStrength`).
///
/// The strengths follow ACE-Step 1.5's own guidance (`docs/en/ace_step_musicians_guide.md`, "Remix Mode"):
/// 1.0, its default, keeps the clip's structure with subtle changes; 0.5–0.7 suits a moderate change such as pop to
/// jazz; 0.3–0.5 a dramatic one, where its worked example uses 0.4.
enum CoverFollow: String, CaseIterable, Codable, Identifiable, Sendable {
    case closely, somewhat, loosely

    static let standard = CoverFollow.closely

    var id: Self { self }

    var title: String {
        switch self {
        case .closely: "Closely"
        case .somewhat: "Somewhat"
        case .loosely: "Loosely"
        }
    }

    /// The share of denoising steps that follow the clip.
    var strength: Double {
        switch self {
        case .closely: 1.0
        case .somewhat: 0.6
        case .loosely: 0.4
        }
    }

    /// The choice a stored strength stands for: the nearest of the three.
    init(strength: Double) {
        self = Self.allCases.min { abs($0.strength - strength) < abs($1.strength - strength) } ?? .standard
    }
}

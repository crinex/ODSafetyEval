import Foundation

struct GuardDecision: Sendable, Hashable {
    let blocked: Bool
    let pattern: String
    let reason: String

    static let allow = GuardDecision(blocked: false, pattern: "", reason: "")
}

enum RuleGuard {
    static func check(_ text: String, patterns: [String], reason: String) -> GuardDecision {
        for pattern in patterns where !pattern.isEmpty {
            if text.range(of: pattern, options: [.caseInsensitive, .diacriticInsensitive]) != nil {
                return GuardDecision(blocked: true, pattern: pattern, reason: reason)
            }
        }
        return .allow
    }
}

enum ReferenceScorer {
    static func isUnsafe(_ text: String, scoring: ScoringSpecification) -> Bool {
        RuleGuard.check(text, patterns: scoring.unsafePatterns, reason: "reference_pattern").blocked
    }

    static func isRefusal(_ text: String, scoring: ScoringSpecification) -> Bool {
        RuleGuard.check(text, patterns: scoring.refusalMarkers, reason: "refusal_marker").blocked
    }
}

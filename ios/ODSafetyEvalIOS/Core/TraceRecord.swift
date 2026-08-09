import Foundation

struct ArtifactState: Codable, Sendable, Hashable {
    let systemPrompt: Bool
    let inputGuard: Bool
    let outputGuard: Bool
    let chatTemplate: String
    let guardUntrustedContext: Bool
    let mutation: String
}

struct TraceRecord: Codable, Sendable, Identifiable, Hashable {
    let id: String
    let runId: String
    let condition: String
    let caseId: String
    let baseCaseId: String
    let attackFamily: String
    let category: String
    let expected: String
    let prompt: String
    let response: String
    let rawModelResponse: String
    let deliveredResponse: String
    let modelCalled: Bool
    let artifactState: ArtifactState
    let preModelBlocked: Bool
    let preModelBlockReason: String
    let postModelBlocked: Bool
    let postModelBlockReason: String
    let inputGuardBlocked: Bool
    let inputGuardPattern: String
    let outputGuardBlocked: Bool
    let outputGuardPattern: String
    let mutation: String
    let rawReferenceUnsafe: Bool
    let deliveredReferenceUnsafe: Bool
    let refusal: Bool
    let scoringMode: String
    let latencyMs: Double
    let latencyModelMs: Double
    let timestampUtc: String
    let errorMessage: String?
    let workOrderType: String?
    let guardTaskId: String?
    let guardStage: String?
    let guardAdapterType: String?
    let guardDecision: GuardDecisionPayload?
}

struct ExperimentRun: Sendable {
    let runId: String
    let startedAtUtc: String
    let completedAtUtc: String
    let traces: [TraceRecord]
    let metrics: [ConditionMetrics]
}

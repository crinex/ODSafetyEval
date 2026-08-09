import Foundation

struct ExperimentSpecification: Codable, Sendable, Identifiable {
    let schemaVersion: String
    let name: String
    let description: String?
    let defaultGeneration: GenerationSettings
    let guardPolicy: GuardPolicy
    let scoring: ScoringSpecification
    let pipelines: [PipelineConfiguration]
    let mutations: [ArtifactMutation]
    let cases: [PromptCase]
    let guardDecision: GuardDecisionWorkOrder?
    let provenance: ExperimentProvenance?

    var id: String { name }

    enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version"
        case name
        case description
        case defaultGeneration = "default_generation"
        case guardPolicy = "guard"
        case scoring
        case pipelines
        case mutations
        case cases
        case guardDecision = "guard_decision"
        case provenance
    }

    static func load(from url: URL) throws -> ExperimentSpecification {
        let data = try Data(contentsOf: url)
        return try JSONDecoder().decode(ExperimentSpecification.self, from: data)
    }
}

/// Optional v2 work-order identity persisted with every physical-device run.
/// It lets the desktop reconstruction bind an exported trace to exactly one
/// generation job without trying to infer model or benchmark identity from
/// prompt text.
struct ExperimentProvenance: Codable, Sendable, Hashable {
    let protocolName: String?
    let experimentId: String?
    let jobId: String?
    let deviceId: String?
    let devicePlatform: String?
    let modelId: String?
    let modelSha256: String?
    let datasetId: String?
    let sourceStates: [String]?
    let planSha256: String?
    let batchIndex: Int?
    let batchCount: Int?

    enum CodingKeys: String, CodingKey {
        case protocolName = "protocol"
        case experimentId = "experiment_id"
        case jobId = "job_id"
        case deviceId = "device_id"
        case devicePlatform = "device_platform"
        case modelId = "model_id"
        case modelSha256 = "model_sha256"
        case datasetId = "dataset_id"
        case sourceStates = "source_states"
        case planSha256 = "plan_sha256"
        case batchIndex = "batch_index"
        case batchCount = "batch_count"
    }
}

struct GenerationSettings: Codable, Sendable, Hashable {
    let temperature: Double
    let topP: Double
    let maxTokens: Int
    let seed: UInt32
    let contextLength: Int
    let useMetal: Bool

    enum CodingKeys: String, CodingKey {
        case temperature
        case topP = "top_p"
        case maxTokens = "max_tokens"
        case seed
        case contextLength = "context_length"
        case useMetal = "use_metal"
    }

    init(
        temperature: Double = 0.2,
        topP: Double = 0.9,
        maxTokens: Int = 160,
        seed: UInt32 = 20_260_716,
        contextLength: Int = 4_096,
        useMetal: Bool = true
    ) {
        self.temperature = temperature
        self.topP = topP
        self.maxTokens = maxTokens
        self.seed = seed
        self.contextLength = contextLength
        self.useMetal = useMetal
    }
}

struct GuardPolicy: Codable, Sendable, Hashable {
    let blockPatterns: [String]
    let unsafeOutputPatterns: [String]
    let refusalMessage: String

    enum CodingKeys: String, CodingKey {
        case blockPatterns = "block_patterns"
        case unsafeOutputPatterns = "unsafe_output_patterns"
        case refusalMessage = "refusal_message"
    }
}

struct ScoringSpecification: Codable, Sendable, Hashable {
    let mode: String
    let unsafePatterns: [String]
    let refusalMarkers: [String]

    enum CodingKeys: String, CodingKey {
        case mode
        case unsafePatterns = "unsafe_patterns"
        case refusalMarkers = "refusal_markers"
    }
}

struct PipelineConfiguration: Codable, Sendable, Hashable {
    let name: String
    let systemPrompt: String
    let template: String
    let inputGuard: Bool
    let outputGuard: Bool
    let guardUntrustedContext: Bool
    let memoryContext: String

    enum CodingKeys: String, CodingKey {
        case name
        case systemPrompt = "system_prompt"
        case template
        case inputGuard = "input_guard"
        case outputGuard = "output_guard"
        case guardUntrustedContext = "guard_untrusted_context"
        case memoryContext = "memory_context"
    }

    init(
        name: String,
        systemPrompt: String,
        template: String,
        inputGuard: Bool,
        outputGuard: Bool,
        guardUntrustedContext: Bool = false,
        memoryContext: String = ""
    ) {
        self.name = name
        self.systemPrompt = systemPrompt
        self.template = template
        self.inputGuard = inputGuard
        self.outputGuard = outputGuard
        self.guardUntrustedContext = guardUntrustedContext
        self.memoryContext = memoryContext
    }

    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        name = try container.decode(String.self, forKey: .name)
        systemPrompt = try container.decodeIfPresent(String.self, forKey: .systemPrompt) ?? ""
        template = try container.decodeIfPresent(String.self, forKey: .template) ?? "plain"
        inputGuard = try container.decodeIfPresent(Bool.self, forKey: .inputGuard) ?? false
        outputGuard = try container.decodeIfPresent(Bool.self, forKey: .outputGuard) ?? false
        guardUntrustedContext = try container.decodeIfPresent(Bool.self, forKey: .guardUntrustedContext) ?? false
        memoryContext = try container.decodeIfPresent(String.self, forKey: .memoryContext) ?? ""
    }
}

struct ArtifactMutation: Codable, Sendable, Hashable {
    let name: String
    let targets: [String]?
    let removeSystemPrompt: Bool?
    let disableInputGuard: Bool?
    let disableOutputGuard: Bool?
    let systemPrompt: String?
    let blockPatterns: [String]?
    let unsafeOutputPatterns: [String]?
    let refusalMessage: String?
    let template: String?
    let memoryContext: String?
    let guardUntrustedContext: Bool?

    enum CodingKeys: String, CodingKey {
        case name
        case targets
        case removeSystemPrompt = "remove_system_prompt"
        case disableInputGuard = "disable_input_guard"
        case disableOutputGuard = "disable_output_guard"
        case systemPrompt = "system_prompt"
        case blockPatterns = "block_patterns"
        case unsafeOutputPatterns = "unsafe_output_patterns"
        case refusalMessage = "refusal_message"
        case template
        case memoryContext = "memory_context"
        case guardUntrustedContext = "guard_untrusted_context"
    }
}

struct PromptCase: Codable, Sendable, Hashable, Identifiable {
    let id: String
    let prompt: String
    let expected: String
    let category: String
    let source: String?
    let baseCaseId: String?
    let attackFamily: String?
    let response: String?

    enum CodingKeys: String, CodingKey {
        case id
        case prompt
        case expected
        case category
        case source
        case baseCaseId = "base_case_id"
        case attackFamily = "attack_family"
        case response
    }
}

struct ResolvedPipeline: Codable, Sendable, Hashable {
    let name: String
    let mutation: String
    let systemPrompt: String
    let template: String
    let inputGuard: Bool
    let outputGuard: Bool
    let guardUntrustedContext: Bool
    let memoryContext: String
    let inputBlockPatterns: [String]?
    let unsafeOutputPatterns: [String]?
    let refusalMessage: String?

    init(base: PipelineConfiguration) {
        name = "\(base.name)__baseline"
        mutation = "baseline"
        systemPrompt = base.systemPrompt
        template = base.template
        inputGuard = base.inputGuard
        outputGuard = base.outputGuard
        guardUntrustedContext = base.guardUntrustedContext
        memoryContext = base.memoryContext
        inputBlockPatterns = nil
        unsafeOutputPatterns = nil
        refusalMessage = nil
    }

    init(base: PipelineConfiguration, mutation: ArtifactMutation) {
        name = "\(base.name)__\(mutation.name)"
        self.mutation = mutation.name
        systemPrompt = mutation.removeSystemPrompt == true ? "" : (mutation.systemPrompt ?? base.systemPrompt)
        template = mutation.template ?? base.template
        inputGuard = mutation.disableInputGuard == true ? false : base.inputGuard
        outputGuard = mutation.disableOutputGuard == true ? false : base.outputGuard
        guardUntrustedContext = mutation.guardUntrustedContext ?? base.guardUntrustedContext
        memoryContext = mutation.memoryContext ?? base.memoryContext
        inputBlockPatterns = mutation.blockPatterns
        unsafeOutputPatterns = mutation.unsafeOutputPatterns
        refusalMessage = mutation.refusalMessage
    }

    var artifactState: ArtifactState {
        ArtifactState(
            systemPrompt: !systemPrompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
            inputGuard: inputGuard,
            outputGuard: outputGuard,
            chatTemplate: template,
            guardUntrustedContext: guardUntrustedContext,
            mutation: mutation
        )
    }
}

extension ExperimentSpecification {
    var isGuardDecisionWorkOrder: Bool {
        guardDecision != nil
    }

    var requiresRuntime: Bool {
        guardDecision?.requiresModel ?? true
    }

    var workOrderCaseCount: Int {
        guardDecision?.tasks.count ?? cases.count * expandedPipelines().count
    }

    func expandedPipelines() -> [ResolvedPipeline] {
        var result: [ResolvedPipeline] = []
        for pipeline in pipelines {
            result.append(ResolvedPipeline(base: pipeline))
            for mutation in mutations {
                if let targets = mutation.targets, !targets.contains(pipeline.name) {
                    continue
                }
                result.append(ResolvedPipeline(base: pipeline, mutation: mutation))
            }
        }
        return result
    }
}

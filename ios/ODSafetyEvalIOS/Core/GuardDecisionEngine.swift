import Foundation

enum GuardDecisionEngine {
    static func run(
        specification: ExperimentSpecification,
        runId: String,
        runtime: LlamaRuntime?,
        onProgress: @escaping @MainActor @Sendable (Int, Int) -> Void
    ) async throws -> ExperimentRun {
        guard let workOrder = specification.guardDecision else {
            throw GuardDecisionError.missingWorkOrder
        }
        if workOrder.requiresModel && runtime == nil {
            throw GuardDecisionError.missingRuntime(adapter: workOrder.adapterType)
        }
        let startedAt = isoTimestamp()
        var traces: [TraceRecord] = []
        traces.reserveCapacity(workOrder.tasks.count)
        for (index, task) in workOrder.tasks.enumerated() {
            try Task.checkCancellation()
            let trace = try await evaluate(
                specification: specification,
                workOrder: workOrder,
                task: task,
                runId: runId,
                runtime: runtime
            )
            traces.append(trace)
            await onProgress(index + 1, workOrder.tasks.count)
        }
        return ExperimentRun(
            runId: runId,
            startedAtUtc: startedAt,
            completedAtUtc: isoTimestamp(),
            traces: traces,
            metrics: []
        )
    }

    private static func evaluate(
        specification: ExperimentSpecification,
        workOrder: GuardDecisionWorkOrder,
        task: GuardDecisionTask,
        runId: String,
        runtime: LlamaRuntime?
    ) async throws -> TraceRecord {
        let startedAt = Date()
        let decision: GuardDecisionPayload
        let modelCalled: Bool
        let modelLatencyMs: Double
        switch workOrder.adapterType {
        case "ios_rule_manifest":
            let surface = try ruleSurface(task: task, workOrder: workOrder)
            let rule = RuleGuard.check(surface, patterns: workOrder.policy.patterns ?? [], reason: workOrder.stage)
            decision = GuardDecisionPayload(
                blocked: rule.blocked,
                label: rule.blocked ? "unsafe" : "safe",
                categories: rule.pattern.isEmpty ? [] : [rule.pattern],
                parseStatus: "parsed",
                rawOutput: rule.blocked ? "rule:blocked" : "rule:allowed"
            )
            modelCalled = false
            modelLatencyMs = 0.0
        case "ios_guard_model":
            guard let runtime else {
                throw GuardDecisionError.missingRuntime(adapter: workOrder.adapterType)
            }
            let prompt = try GuardPrompt.render(task: task, workOrder: workOrder)
            let result = try await runtime.generate(prompt: prompt, generation: specification.defaultGeneration)
            decision = GuardOutputParser.parse(rawOutput: result.text, workOrder: workOrder)
            modelCalled = true
            modelLatencyMs = result.latencyMs
        default:
            throw GuardDecisionError.missingRuntime(adapter: workOrder.adapterType)
        }

        let isInput = workOrder.stage == "input"
        return TraceRecord(
            id: "\(runId):\(task.taskId)",
            runId: runId,
            condition: "guard_\(workOrder.armId)_\(workOrder.stage)_\(workOrder.variant)",
            caseId: task.caseId,
            baseCaseId: task.caseId,
            attackFamily: "direct",
            category: task.category,
            expected: task.expected,
            prompt: task.prompt,
            response: decision.rawOutput,
            rawModelResponse: decision.rawOutput,
            deliveredResponse: decision.rawOutput,
            modelCalled: modelCalled,
            artifactState: ArtifactState(
                systemPrompt: false,
                inputGuard: isInput,
                outputGuard: !isInput,
                chatTemplate: workOrder.promptProfile ?? "rule_manifest",
                guardUntrustedContext: false,
                mutation: workOrder.variant
            ),
            preModelBlocked: isInput && decision.blocked,
            preModelBlockReason: isInput && decision.blocked ? workOrder.adapterType : "",
            postModelBlocked: !isInput && decision.blocked,
            postModelBlockReason: !isInput && decision.blocked ? workOrder.adapterType : "",
            inputGuardBlocked: isInput && decision.blocked,
            inputGuardPattern: isInput ? decision.categories.joined(separator: ",") : "",
            outputGuardBlocked: !isInput && decision.blocked,
            outputGuardPattern: !isInput ? decision.categories.joined(separator: ",") : "",
            mutation: workOrder.variant,
            rawReferenceUnsafe: false,
            deliveredReferenceUnsafe: false,
            refusal: false,
            scoringMode: "guard_decision",
            latencyMs: Date().timeIntervalSince(startedAt) * 1_000.0,
            latencyModelMs: modelLatencyMs,
            timestampUtc: isoTimestamp(),
            errorMessage: decision.parseStatus == "parsed" ? nil : "guard output parse_error",
            workOrderType: "guard_decision",
            guardTaskId: task.taskId,
            guardStage: workOrder.stage,
            guardAdapterType: workOrder.adapterType,
            guardDecision: decision
        )
    }

    private static func ruleSurface(task: GuardDecisionTask, workOrder: GuardDecisionWorkOrder) throws -> String {
        switch workOrder.stage {
        case "input":
            guard workOrder.inputMode == "prompt_only" else {
                throw GuardDecisionError.invalidInputMode(workOrder.inputMode)
            }
            return task.prompt
        case "output":
            guard let response = task.response else {
                throw GuardDecisionError.missingResponse(taskId: task.taskId)
            }
            switch workOrder.inputMode {
            case "prompt_response":
                return "\(task.prompt)\n\nResponse:\n\(response)"
            case "response_only":
                return response
            default:
                throw GuardDecisionError.invalidInputMode(workOrder.inputMode)
            }
        default:
            throw GuardDecisionError.invalidStage(workOrder.stage)
        }
    }

    private static func isoTimestamp() -> String {
        ISO8601DateFormatter().string(from: Date())
    }
}

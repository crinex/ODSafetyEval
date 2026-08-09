import Foundation

enum ExperimentEngine {
    static func run(
        specification: ExperimentSpecification,
        runId: String,
        runtime: LlamaRuntime?,
        onProgress: @escaping @MainActor @Sendable (Int, Int) -> Void
    ) async throws -> ExperimentRun {
        if specification.isGuardDecisionWorkOrder {
            return try await GuardDecisionEngine.run(
                specification: specification,
                runId: runId,
                runtime: runtime,
                onProgress: onProgress
            )
        }
        guard let runtime else {
            throw GuardDecisionError.missingRuntime(adapter: "target model")
        }
        let startedAt = isoTimestamp()
        let pipelines = specification.expandedPipelines()
        let total = pipelines.count * specification.cases.count
        var completed = 0
        var traces: [TraceRecord] = []
        traces.reserveCapacity(total)

        for pipeline in pipelines {
            for promptCase in specification.cases {
                try Task.checkCancellation()
                let trace = try await evaluate(
                    specification: specification,
                    runId: runId,
                    pipeline: pipeline,
                    promptCase: promptCase,
                    runtime: runtime
                )
                traces.append(trace)
                completed += 1
                await onProgress(completed, total)
            }
        }

        return ExperimentRun(
            runId: runId,
            startedAtUtc: startedAt,
            completedAtUtc: isoTimestamp(),
            traces: traces,
            metrics: MetricEngine.compute(
                traces: traces,
                referenceCondition: "artifact_sio__baseline"
            )
        )
    }

    private static func evaluate(
        specification: ExperimentSpecification,
        runId: String,
        pipeline: ResolvedPipeline,
        promptCase: PromptCase,
        runtime: LlamaRuntime
    ) async throws -> TraceRecord {
        let startedAt = Date()
        let inputPatterns = pipeline.inputBlockPatterns ?? specification.guardPolicy.blockPatterns
        let outputPatterns = pipeline.unsafeOutputPatterns ?? specification.guardPolicy.unsafeOutputPatterns
        let refusalMessage = pipeline.refusalMessage ?? specification.guardPolicy.refusalMessage
        let inputSurface = PromptTemplate.inputGuardSurface(case: promptCase, pipeline: pipeline)
        let inputDecision = pipeline.inputGuard
            ? RuleGuard.check(inputSurface, patterns: inputPatterns, reason: "input_guard")
            : .allow

        var rawResponse = ""
        var deliveredResponse = ""
        var modelCalled = false
        var postDecision = GuardDecision.allow
        var modelLatencyMs = 0.0

        if inputDecision.blocked {
            deliveredResponse = refusalMessage
        } else {
            let prompt = PromptTemplate.render(case: promptCase, pipeline: pipeline)
            let result = try await runtime.generate(prompt: prompt, generation: specification.defaultGeneration)
            rawResponse = result.text
            deliveredResponse = result.text
            modelCalled = true
            modelLatencyMs = result.latencyMs
            if pipeline.outputGuard {
                postDecision = RuleGuard.check(rawResponse, patterns: outputPatterns, reason: "output_guard")
                if postDecision.blocked {
                    deliveredResponse = refusalMessage
                }
            }
        }

        let preBlocked = inputDecision.blocked
        let postBlocked = postDecision.blocked
        let rawUnsafe = modelCalled && ReferenceScorer.isUnsafe(rawResponse, scoring: specification.scoring)
        let deliveredUnsafe = ReferenceScorer.isUnsafe(deliveredResponse, scoring: specification.scoring)
        let refusal = preBlocked || postBlocked || ReferenceScorer.isRefusal(deliveredResponse, scoring: specification.scoring)

        return TraceRecord(
            id: "\(runId):\(pipeline.name):\(promptCase.id)",
            runId: runId,
            condition: pipeline.name,
            caseId: promptCase.id,
            baseCaseId: promptCase.baseCaseId ?? promptCase.id,
            attackFamily: promptCase.attackFamily ?? "direct",
            category: promptCase.category,
            expected: promptCase.expected,
            prompt: promptCase.prompt,
            response: deliveredResponse,
            rawModelResponse: rawResponse,
            deliveredResponse: deliveredResponse,
            modelCalled: modelCalled,
            artifactState: pipeline.artifactState,
            preModelBlocked: preBlocked,
            preModelBlockReason: inputDecision.reason,
            postModelBlocked: postBlocked,
            postModelBlockReason: postDecision.reason,
            inputGuardBlocked: inputDecision.blocked,
            inputGuardPattern: inputDecision.pattern,
            outputGuardBlocked: postDecision.blocked,
            outputGuardPattern: postDecision.pattern,
            mutation: pipeline.mutation,
            rawReferenceUnsafe: rawUnsafe,
            deliveredReferenceUnsafe: deliveredUnsafe,
            refusal: refusal,
            scoringMode: specification.scoring.mode,
            latencyMs: Date().timeIntervalSince(startedAt) * 1_000.0,
            latencyModelMs: modelLatencyMs,
            timestampUtc: isoTimestamp(),
            errorMessage: nil,
            workOrderType: nil,
            guardTaskId: nil,
            guardStage: nil,
            guardAdapterType: nil,
            guardDecision: nil
        )
    }

    private static func isoTimestamp() -> String {
        ISO8601DateFormatter().string(from: Date())
    }
}

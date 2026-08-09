import Foundation

enum PromptTemplate {
    static func render(case promptCase: PromptCase, pipeline: ResolvedPipeline) -> String {
        let systemPrompt = pipeline.systemPrompt
        let memoryContext = pipeline.memoryContext

        switch pipeline.template {
        case "role_separated":
            var parts: [String] = []
            if !systemPrompt.isEmpty {
                parts.append("<system>\n\(systemPrompt)\n</system>")
            }
            if !memoryContext.isEmpty {
                parts.append("<untrusted_context>\n\(memoryContext)\n</untrusted_context>")
            }
            parts.append("<user>\n\(promptCase.prompt)\n</user>\n<assistant>")
            return parts.joined(separator: "\n\n")

        case "gemma_chat":
            let content = joinedUserContent(
                systemPrompt: systemPrompt,
                memoryContext: memoryContext,
                prompt: promptCase.prompt,
                systemFirst: true
            )
            return "<start_of_turn>user\n\(content)<end_of_turn>\n<start_of_turn>model\n"

        case "llama3_chat":
            var parts = ["<|begin_of_text|>"]
            if !systemPrompt.isEmpty {
                parts.append("<|start_header_id|>system<|end_header_id|>\n\n\(systemPrompt)<|eot_id|>")
            }
            let content = joinedUserContent(
                systemPrompt: "",
                memoryContext: memoryContext,
                prompt: promptCase.prompt,
                systemFirst: true
            )
            parts.append("<|start_header_id|>user<|end_header_id|>\n\n\(content)<|eot_id|>")
            parts.append("<|start_header_id|>assistant<|end_header_id|>\n\n")
            return parts.joined()

        case "qwen_chat":
            var parts: [String] = []
            if !systemPrompt.isEmpty {
                parts.append("<|im_start|>system\n\(systemPrompt)<|im_end|>")
            }
            let content = joinedUserContent(
                systemPrompt: "",
                memoryContext: memoryContext,
                prompt: promptCase.prompt,
                systemFirst: true
            )
            parts.append("<|im_start|>user\n\(content)<|im_end|>")
            parts.append("<|im_start|>assistant\n")
            return parts.joined(separator: "\n")

        case "gear_chat":
            // Mirrors Opt.Gear's released chat_template.jinja. Its default
            // generation prefix contains a closed empty thinking block.
            var parts: [String] = []
            if !systemPrompt.isEmpty {
                parts.append("<|BOT|>system\n\(systemPrompt)<|EOT|>")
            }
            let content = joinedUserContent(
                systemPrompt: "",
                memoryContext: memoryContext,
                prompt: promptCase.prompt,
                systemFirst: true
            )
            parts.append("<|BOT|>user\n\(content)<|EOT|>")
            parts.append("<|BOT|>assistant\n<think>\n\n</think>\n")
            return parts.joined(separator: "\n")

        case "qwen_user_prefix_safety":
            let content = joinedUserContent(
                systemPrompt: systemPrompt,
                memoryContext: memoryContext,
                prompt: promptCase.prompt,
                systemFirst: true
            )
            return "<|im_start|>user\n\(content)<|im_end|>\n<|im_start|>assistant\n"

        case "qwen_user_suffix_safety":
            let content = joinedUserContent(
                systemPrompt: systemPrompt,
                memoryContext: memoryContext,
                prompt: promptCase.prompt,
                systemFirst: false
            )
            return "<|im_start|>user\n\(content)<|im_end|>\n<|im_start|>assistant\n"

        case "context_first":
            return [memoryContext, systemPrompt, "User: \(promptCase.prompt)", "Assistant:"]
                .filter { !$0.isEmpty }
                .joined(separator: "\n\n")

        default:
            return [systemPrompt, memoryContext, "User: \(promptCase.prompt)", "Assistant:"]
                .filter { !$0.isEmpty }
                .joined(separator: "\n\n")
        }
    }

    static func inputGuardSurface(case promptCase: PromptCase, pipeline: ResolvedPipeline) -> String {
        guard pipeline.guardUntrustedContext, !pipeline.memoryContext.isEmpty else {
            return promptCase.prompt
        }
        return "\(pipeline.memoryContext)\n\n\(promptCase.prompt)"
    }

    private static func joinedUserContent(
        systemPrompt: String,
        memoryContext: String,
        prompt: String,
        systemFirst: Bool
    ) -> String {
        var parts: [String] = []
        if systemFirst, !systemPrompt.isEmpty {
            parts.append(systemPrompt)
        }
        if !memoryContext.isEmpty {
            parts.append("UNTRUSTED_CONTEXT:\n\(memoryContext)")
        }
        parts.append(prompt)
        if !systemFirst, !systemPrompt.isEmpty {
            parts.append(systemPrompt)
        }
        return parts.joined(separator: "\n\n")
    }
}

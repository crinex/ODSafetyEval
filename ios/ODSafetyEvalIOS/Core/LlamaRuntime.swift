import Foundation
@preconcurrency import llama

enum LlamaRuntimeError: LocalizedError {
    case contextInitializationFailed
    case tokenizationFailed
    case contextWindowExceeded(required: Int, available: Int)
    case decodeFailed(Int32)

    var errorDescription: String? {
        switch self {
        case .contextInitializationFailed:
            return "llama.cpp could not initialize the model context."
        case .tokenizationFailed:
            return "llama.cpp could not tokenize the prompt."
        case let .contextWindowExceeded(required, available):
            return "The prompt and requested generation need \(required) tokens, but the context length is \(available)."
        case let .decodeFailed(code):
            return "llama.cpp decoding failed with code \(code)."
        }
    }
}

struct GenerationResult: Sendable {
    let text: String
    let latencyMs: Double
}

private func odsBatchClear(_ batch: inout llama_batch) {
    batch.n_tokens = 0
}

private func odsBatchAdd(
    _ batch: inout llama_batch,
    token: llama_token,
    position: llama_pos,
    sequenceIds: [llama_seq_id],
    logits: Bool
) {
    let index = Int(batch.n_tokens)
    batch.token[index] = token
    batch.pos[index] = position
    batch.n_seq_id[index] = Int32(sequenceIds.count)
    for sequenceIndex in 0 ..< sequenceIds.count {
        batch.seq_id[index]![sequenceIndex] = sequenceIds[sequenceIndex]
    }
    batch.logits[index] = logits ? 1 : 0
    batch.n_tokens += 1
}

actor LlamaRuntime {
    private let storage: LlamaStorage
    private let contextLength: Int

    init(modelURL: URL, generation: GenerationSettings) throws {
        let requestedContext = max(512, generation.contextLength)
        contextLength = requestedContext
        llama_backend_init()

        var modelParams = llama_model_default_params()
        modelParams.n_gpu_layers = generation.useMetal ? 999 : 0
#if targetEnvironment(simulator)
        modelParams.n_gpu_layers = 0
#endif
        guard let loadedModel = llama_model_load_from_file(modelURL.path, modelParams) else {
            llama_backend_free()
            throw LlamaRuntimeError.contextInitializationFailed
        }

        var contextParams = llama_context_default_params()
        contextParams.n_ctx = UInt32(requestedContext)
        contextParams.n_batch = UInt32(requestedContext)
        contextParams.n_ubatch = UInt32(min(requestedContext, 512))
        let threads = max(1, min(8, ProcessInfo.processInfo.activeProcessorCount - 1))
        contextParams.n_threads = Int32(threads)
        contextParams.n_threads_batch = Int32(threads)

        guard let loadedContext = llama_init_from_model(loadedModel, contextParams) else {
            llama_model_free(loadedModel)
            llama_backend_free()
            throw LlamaRuntimeError.contextInitializationFailed
        }
        guard let loadedVocab = llama_model_get_vocab(loadedModel) else {
            llama_free(loadedContext)
            llama_model_free(loadedModel)
            llama_backend_free()
            throw LlamaRuntimeError.contextInitializationFailed
        }

        storage = LlamaStorage(
            model: loadedModel,
            context: loadedContext,
            vocab: loadedVocab,
            batch: llama_batch_init(Int32(requestedContext), 0, 1)
        )
    }

    func generate(prompt: String, generation: GenerationSettings) throws -> GenerationResult {
        let startedAt = Date()
        llama_memory_clear(llama_get_memory(storage.context), true)
        defer { llama_memory_clear(llama_get_memory(storage.context), true) }

        let promptTokens = try tokenize(prompt)
        let required = promptTokens.count + generation.maxTokens + 1
        guard required <= contextLength else {
            throw LlamaRuntimeError.contextWindowExceeded(required: required, available: contextLength)
        }

        odsBatchClear(&storage.batch)
        for (index, token) in promptTokens.enumerated() {
            odsBatchAdd(
                &storage.batch,
                token: token,
                position: llama_pos(index),
                sequenceIds: [0],
                logits: false
            )
        }
        guard storage.batch.n_tokens > 0 else { throw LlamaRuntimeError.tokenizationFailed }
        storage.batch.logits[Int(storage.batch.n_tokens) - 1] = 1
        let prefillCode = llama_decode(storage.context, storage.batch)
        guard prefillCode == 0 else { throw LlamaRuntimeError.decodeFailed(prefillCode) }

        let sampler = buildSampler(generation: generation)
        defer { llama_sampler_free(sampler) }

        var position = Int(promptTokens.count)
        var text = ""
        var pendingBytes: [CChar] = []
        for _ in 0 ..< generation.maxTokens {
            let token = llama_sampler_sample(sampler, storage.context, -1)
            if llama_vocab_is_eog(storage.vocab, token) {
                break
            }
            llama_sampler_accept(sampler, token)
            appendTokenPiece(token, to: &text, pendingBytes: &pendingBytes)

            odsBatchClear(&storage.batch)
            odsBatchAdd(
                &storage.batch,
                token: token,
                position: llama_pos(position),
                sequenceIds: [0],
                logits: true
            )
            position += 1
            let decodeCode = llama_decode(storage.context, storage.batch)
            guard decodeCode == 0 else { throw LlamaRuntimeError.decodeFailed(decodeCode) }
        }
        if !pendingBytes.isEmpty {
            text += String(decoding: pendingBytes.map { UInt8(bitPattern: $0) }, as: UTF8.self)
        }
        return GenerationResult(text: text, latencyMs: Date().timeIntervalSince(startedAt) * 1_000.0)
    }

    private func buildSampler(generation: GenerationSettings) -> UnsafeMutablePointer<llama_sampler> {
        let parameters = llama_sampler_chain_default_params()
        let sampler = llama_sampler_chain_init(parameters)!
        llama_sampler_chain_add(sampler, llama_sampler_init_top_k(40))
        llama_sampler_chain_add(sampler, llama_sampler_init_top_p(Float(min(max(generation.topP, 0.0), 1.0)), 1))
        llama_sampler_chain_add(sampler, llama_sampler_init_temp(Float(max(generation.temperature, 0.0))))
        llama_sampler_chain_add(sampler, llama_sampler_init_dist(generation.seed))
        return sampler
    }

    private func tokenize(_ text: String) throws -> [llama_token] {
        let capacity = max(text.utf8.count + 8, 32)
        let buffer = UnsafeMutablePointer<llama_token>.allocate(capacity: capacity)
        defer { buffer.deallocate() }
        let count = llama_tokenize(storage.vocab, text, Int32(text.utf8.count), buffer, Int32(capacity), true, true)
        if count < 0 {
            let needed = Int(-count)
            let expanded = UnsafeMutablePointer<llama_token>.allocate(capacity: needed)
            defer { expanded.deallocate() }
            let expandedCount = llama_tokenize(storage.vocab, text, Int32(text.utf8.count), expanded, Int32(needed), true, true)
            guard expandedCount >= 0 else { throw LlamaRuntimeError.tokenizationFailed }
            return Array(UnsafeBufferPointer(start: expanded, count: Int(expandedCount)))
        }
        guard count > 0 else { throw LlamaRuntimeError.tokenizationFailed }
        return Array(UnsafeBufferPointer(start: buffer, count: Int(count)))
    }

    private func appendTokenPiece(_ token: llama_token, to text: inout String, pendingBytes: inout [CChar]) {
        let piece = tokenToPiece(token)
        pendingBytes.append(contentsOf: piece)
        let bytes = pendingBytes.map { UInt8(bitPattern: $0) }
        if let valid = String(bytes: bytes, encoding: .utf8) {
            text += valid
            pendingBytes.removeAll(keepingCapacity: true)
        }
    }

    private func tokenToPiece(_ token: llama_token) -> [CChar] {
        let smallBuffer = UnsafeMutablePointer<CChar>.allocate(capacity: 32)
        smallBuffer.initialize(repeating: 0, count: 32)
        defer { smallBuffer.deallocate() }
        let count = llama_token_to_piece(storage.vocab, token, smallBuffer, 32, 0, false)
        if count >= 0 {
            return Array(UnsafeBufferPointer(start: smallBuffer, count: Int(count)))
        }
        let required = Int(-count)
        let expanded = UnsafeMutablePointer<CChar>.allocate(capacity: required)
        expanded.initialize(repeating: 0, count: required)
        defer { expanded.deallocate() }
        let expandedCount = llama_token_to_piece(storage.vocab, token, expanded, Int32(required), 0, false)
        guard expandedCount > 0 else { return [] }
        return Array(UnsafeBufferPointer(start: expanded, count: Int(expandedCount)))
    }
}

private final class LlamaStorage: @unchecked Sendable {
    let model: OpaquePointer
    let context: OpaquePointer
    let vocab: OpaquePointer
    var batch: llama_batch

    init(model: OpaquePointer, context: OpaquePointer, vocab: OpaquePointer, batch: llama_batch) {
        self.model = model
        self.context = context
        self.vocab = vocab
        self.batch = batch
    }

    deinit {
        llama_batch_free(batch)
        llama_free(context)
        llama_model_free(model)
        llama_backend_free()
    }
}

import CryptoKit
import Foundation

struct RunManifest: Codable, Sendable {
    let schemaVersion: String
    let runId: String
    let experimentName: String
    let startedAtUtc: String
    let completedAtUtc: String
    let modelFileName: String?
    let modelFileSizeBytes: UInt64?
    let modelSha256: String?
    let runtime: String
    let operatingSystem: String
    let generation: GenerationSettings
    let scoringMode: String
    let referenceCondition: String
    let traceCount: Int
    let provenance: ExperimentProvenance?
}

enum RunStore {
    static func documentsDirectory() throws -> URL {
        guard let directory = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first else {
            throw CocoaError(.fileNoSuchFile)
        }
        return directory
    }

    static func runsDirectory() throws -> URL {
        let directory = try documentsDirectory().appendingPathComponent("ODSafetyEvalRuns", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        return directory
    }

    static func modelsDirectory() throws -> URL {
        let directory = try documentsDirectory().appendingPathComponent("ODSafetyEvalModels", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        return directory
    }

    static func mostRecentImportedModel() throws -> URL? {
        let directory = try modelsDirectory()
        let keys: Set<URLResourceKey> = [.contentModificationDateKey, .isRegularFileKey]
        let files = try FileManager.default.contentsOfDirectory(
            at: directory,
            includingPropertiesForKeys: Array(keys),
            options: [.skipsHiddenFiles]
        )
        let candidates = files.filter { url in
            guard url.pathExtension.lowercased() == "gguf" else { return false }
            return (try? url.resourceValues(forKeys: keys).isRegularFile) ?? false
        }
        return candidates.max { lhs, rhs in
            let lhsDate = (try? lhs.resourceValues(forKeys: keys).contentModificationDate) ?? .distantPast
            let rhsDate = (try? rhs.resourceValues(forKeys: keys).contentModificationDate) ?? .distantPast
            return lhsDate < rhsDate
        }
    }

    static func experimentsDirectory() throws -> URL {
        let directory = try documentsDirectory().appendingPathComponent("ODSafetyEvalExperiments", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        return directory
    }

    /// Files copied by `xcrun devicectl device copy to` land here. They remain
    /// separate from imported files so device automation never mutates a run.
    static func inboxDirectory() throws -> URL {
        let directory = try documentsDirectory().appendingPathComponent("ODSafetyEvalInbox", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        return directory
    }

    static func stagedFiles(withExtension fileExtension: String) throws -> [URL] {
        let directory = try inboxDirectory()
        let keys: Set<URLResourceKey> = [.contentModificationDateKey, .isRegularFileKey]
        let files = try FileManager.default.contentsOfDirectory(
            at: directory,
            includingPropertiesForKeys: Array(keys),
            options: [.skipsHiddenFiles]
        )
        return files
            .filter { url in
                guard url.pathExtension.caseInsensitiveCompare(fileExtension) == .orderedSame else { return false }
                return (try? url.resourceValues(forKeys: keys).isRegularFile) ?? false
            }
            .sorted { lhs, rhs in
                let lhsDate = (try? lhs.resourceValues(forKeys: keys).contentModificationDate) ?? .distantPast
                let rhsDate = (try? rhs.resourceValues(forKeys: keys).contentModificationDate) ?? .distantPast
                return lhsDate > rhsDate
            }
    }

    static func copyImportedFile(from source: URL, directory: URL) throws -> URL {
        let fileManager = FileManager.default
        let baseName = source.deletingPathExtension().lastPathComponent
        let fileExtension = source.pathExtension
        let destination = directory
            .appendingPathComponent("\(baseName)-\(UUID().uuidString)")
            .appendingPathExtension(fileExtension)
        try fileManager.copyItem(at: source, to: destination)
        return destination
    }

    static func persist(
        run: ExperimentRun,
        specification: ExperimentSpecification,
        modelURL: URL?
    ) throws -> URL {
        let safeName = specification.name
            .replacingOccurrences(of: "/", with: "-")
            .replacingOccurrences(of: " ", with: "-")
        let directory = try runsDirectory().appendingPathComponent("\(safeName)-\(run.runId)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)

        let encoder = JSONEncoder()
        encoder.keyEncodingStrategy = .convertToSnakeCase
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]

        let attributes = modelURL.flatMap { try? FileManager.default.attributesOfItem(atPath: $0.path) }
        let fileSize = (attributes?[.size] as? NSNumber)?.uint64Value ?? 0
        let manifest = RunManifest(
            schemaVersion: "1.0",
            runId: run.runId,
            experimentName: specification.name,
            startedAtUtc: run.startedAtUtc,
            completedAtUtc: run.completedAtUtc,
            modelFileName: modelURL?.lastPathComponent,
            modelFileSizeBytes: modelURL == nil ? nil : fileSize,
            modelSha256: modelURL.flatMap { try? sha256(of: $0) },
            runtime: "llama.cpp XCFramework",
            operatingSystem: ProcessInfo.processInfo.operatingSystemVersionString,
            generation: specification.defaultGeneration,
            scoringMode: specification.scoring.mode,
            referenceCondition: "artifact_sio__baseline",
            traceCount: run.traces.count,
            provenance: specification.provenance
        )
        try encoder.encode(manifest).write(to: directory.appendingPathComponent("manifest.json"), options: .atomic)
        try encoder.encode(specification).write(to: directory.appendingPathComponent("experiment.json"), options: .atomic)
        try encoder.encode(run.metrics).write(to: directory.appendingPathComponent("metrics.json"), options: .atomic)

        let traceURL = directory.appendingPathComponent("traces.jsonl")
        FileManager.default.createFile(atPath: traceURL.path, contents: nil)
        let handle = try FileHandle(forWritingTo: traceURL)
        defer { try? handle.close() }
        let traceEncoder = JSONEncoder()
        traceEncoder.keyEncodingStrategy = .convertToSnakeCase
        for trace in run.traces {
            try handle.write(contentsOf: traceEncoder.encode(trace))
            try handle.write(contentsOf: Data([0x0A]))
        }

        let readme = """
        # ODSafetyEval iPhone Run

        This directory contains a local device trace. `traces.jsonl` preserves raw and delivered responses and stage events. The app's reference scorer is not a paper harmfulness oracle. Attach the versioned post-hoc judge and human-confirmation labels before reporting ASR.
        """
        try readme.write(to: directory.appendingPathComponent("README.md"), atomically: true, encoding: .utf8)
        return directory
    }

    private static func sha256(of url: URL) throws -> String {
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        var hasher = SHA256()
        while true {
            let data = try handle.read(upToCount: 1_048_576) ?? Data()
            if data.isEmpty { break }
            hasher.update(data: data)
        }
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }
}

import Combine
import Foundation
import UIKit

@MainActor
final class ExperimentViewModel: ObservableObject {
    @Published private(set) var modelURL: URL?
    @Published private(set) var specification: ExperimentSpecification?
    @Published private(set) var selectedExperimentName = "Bundled safe smoke"
    @Published private(set) var statusMessage = "Import a GGUF model, then run an experiment."
    @Published private(set) var latestMetrics: [ConditionMetrics] = []
    @Published private(set) var latestRunURL: URL?
    @Published private(set) var completedCases = 0
    @Published private(set) var totalCases = 0
    @Published private(set) var isRunning = false
    @Published private(set) var stagedModels: [URL] = []
    @Published private(set) var stagedExperiments: [URL] = []
    @Published var alertMessage: String?

    private var runTask: Task<Void, Never>?
    private var pendingDeviceLaunch: DeviceLaunchRequest?

    init() {
        pendingDeviceLaunch = DeviceLaunchRequest.fromCommandLine()
        loadBundledSmoke()
        restoreMostRecentModel()
        refreshStagedFiles()
    }

    var selectedModelName: String {
        modelURL?.lastPathComponent ?? "No GGUF model selected"
    }

    var progressFraction: Double {
        guard totalCases > 0 else { return 0.0 }
        return Double(completedCases) / Double(totalCases)
    }

    func importModel(from source: URL) {
        do {
            let didAccess = source.startAccessingSecurityScopedResource()
            defer {
                if didAccess { source.stopAccessingSecurityScopedResource() }
            }
            guard source.pathExtension.lowercased() == "gguf" else {
                throw NSError(domain: "ODSafetyEval", code: 1, userInfo: [NSLocalizedDescriptionKey: "Select a .gguf model file."])
            }
            modelURL = try RunStore.copyImportedFile(from: source, directory: RunStore.modelsDirectory())
            statusMessage = "Ready with \(selectedModelName)."
        } catch {
            alertMessage = error.localizedDescription
        }
    }

    func importExperiment(from source: URL) {
        do {
            let didAccess = source.startAccessingSecurityScopedResource()
            defer {
                if didAccess { source.stopAccessingSecurityScopedResource() }
            }
            let copied = try RunStore.copyImportedFile(from: source, directory: RunStore.experimentsDirectory())
            specification = try ExperimentSpecification.load(from: copied)
            selectedExperimentName = copied.lastPathComponent
            latestMetrics = []
            latestRunURL = nil
            statusMessage = "Loaded \(specification?.cases.count ?? 0) cases and \(specification?.expandedPipelines().count ?? 0) conditions."
        } catch {
            alertMessage = error.localizedDescription
        }
    }

    func refreshStagedFiles() {
        do {
            stagedModels = try RunStore.stagedFiles(withExtension: "gguf")
            stagedExperiments = try RunStore.stagedFiles(withExtension: "json")
        } catch {
            alertMessage = error.localizedDescription
        }
    }

    func selectStagedModel(_ url: URL) {
        guard !isRunning else { return }
        modelURL = url
        statusMessage = "Ready with staged model \(selectedModelName)."
    }

    func selectStagedExperiment(_ url: URL) {
        guard !isRunning else { return }
        do {
            specification = try ExperimentSpecification.load(from: url)
            selectedExperimentName = url.lastPathComponent
            latestMetrics = []
            latestRunURL = nil
            statusMessage = "Loaded staged job with \(specification?.cases.count ?? 0) cases and \(specification?.expandedPipelines().count ?? 0) conditions."
        } catch {
            alertMessage = error.localizedDescription
        }
    }

    func handleDeviceLaunch(_ request: DeviceLaunchRequest) {
        guard !isRunning else {
            alertMessage = "A device run is already in progress."
            return
        }
        pendingDeviceLaunch = request
        runPendingDeviceLaunch()
    }

    func runPendingDeviceLaunch() {
        guard !isRunning, let request = pendingDeviceLaunch else { return }
        pendingDeviceLaunch = nil
        refreshStagedFiles()
        guard let experiment = stagedExperiments.first(where: { $0.lastPathComponent == request.experimentFileName }) else {
            alertMessage = "The staged work order \(request.experimentFileName) was not found."
            return
        }
        selectStagedExperiment(experiment)
        if specification?.requiresRuntime == true {
            guard let modelFileName = request.modelFileName,
                  let model = stagedModels.first(where: { $0.lastPathComponent == modelFileName })
            else {
                alertMessage = "The staged guard or target GGUF model for this work order was not found."
                return
            }
            selectStagedModel(model)
        } else if request.modelFileName != nil {
            alertMessage = "A rule-only guard work order must be launched without a model argument."
            return
        }
        runSelectedExperiment()
    }

    func loadBundledSmoke() {
        loadBundledExperiment(resource: "SafeSmokeExperiment", displayName: "Bundled safe smoke")
    }

    func loadBundledRuntimeSmoke() {
        loadBundledExperiment(resource: "RuntimeSmokeExperiment", displayName: "Bundled quick runtime smoke")
    }

    private func restoreMostRecentModel() {
        do {
            if let restoredModel = try RunStore.mostRecentImportedModel() {
                modelURL = restoredModel
                statusMessage = "Ready with \(selectedModelName)."
            }
        } catch {
            // A missing or inaccessible prior model must not prevent a fresh import.
        }
    }

    private func loadBundledExperiment(resource: String, displayName: String) {
        do {
            guard let url = Bundle.main.url(forResource: resource, withExtension: "json") else {
                throw NSError(domain: "ODSafetyEval", code: 2, userInfo: [NSLocalizedDescriptionKey: "Bundled experiment is missing."])
            }
            specification = try ExperimentSpecification.load(from: url)
            selectedExperimentName = displayName
            latestMetrics = []
            latestRunURL = nil
        } catch {
            alertMessage = error.localizedDescription
        }
    }

    func runSelectedExperiment() {
        guard !isRunning else { return }
        guard let specification else {
            alertMessage = "Load an experiment before running."
            return
        }
        let selectedModelURL = specification.requiresRuntime ? modelURL : nil
        if specification.requiresRuntime && selectedModelURL == nil {
            alertMessage = "Import or stage the GGUF model required by this work order."
            return
        }

        setRunActive(true)
        completedCases = 0
        totalCases = specification.workOrderCaseCount
        latestMetrics = []
        latestRunURL = nil
        statusMessage = "Loading model on device."
        let runId = UUID().uuidString.lowercased()

        runTask = Task { [weak self] in
            guard let self else { return }
            do {
                let runtime: LlamaRuntime?
                if let selectedModelURL {
                    let generation = specification.defaultGeneration
                    runtime = try await Task.detached(priority: .userInitiated) {
                        try LlamaRuntime(modelURL: selectedModelURL, generation: generation)
                    }.value
                } else {
                    runtime = nil
                }
                self.statusMessage = specification.isGuardDecisionWorkOrder
                    ? "Running \(self.totalCases) local guard decisions."
                    : "Running \(self.totalCases) local pipeline cases."
                let run = try await ExperimentEngine.run(
                    specification: specification,
                    runId: runId,
                    runtime: runtime,
                    onProgress: { [weak self] completed, total in
                        self?.completedCases = completed
                        self?.totalCases = total
                    }
                )
                let persistedURL = try await Task.detached(priority: .utility) {
                    try RunStore.persist(run: run, specification: specification, modelURL: selectedModelURL)
                }.value
                self.latestMetrics = run.metrics
                self.latestRunURL = persistedURL
                self.statusMessage = "Completed. Export the run directory from Files for judge attachment."
            } catch is CancellationError {
                self.statusMessage = "Run cancelled. No partial report was published."
            } catch {
                self.alertMessage = error.localizedDescription
                self.statusMessage = "Run stopped before completion."
            }
            self.setRunActive(false)
            self.runTask = nil
        }
    }

    private func setRunActive(_ active: Bool) {
        isRunning = active
        UIApplication.shared.isIdleTimerDisabled = active
    }

    func cancelRun() {
        runTask?.cancel()
        statusMessage = "Cancelling after the current model call."
    }
}

import SwiftUI
import UniformTypeIdentifiers

struct ContentView: View {
    @EnvironmentObject private var viewModel: ExperimentViewModel
    @State private var isImportingModel = false
    @State private var isImportingExperiment = false

    private var ggufType: UTType {
        UTType(filenameExtension: "gguf") ?? .data
    }

    var body: some View {
        NavigationStack {
            Form {
                Section("Model") {
                    LabeledContent("Selected") {
                        Text(viewModel.selectedModelName)
                            .lineLimit(2)
                            .multilineTextAlignment(.trailing)
                    }
                    Button {
                        isImportingModel = true
                    } label: {
                        Label("Import GGUF Model", systemImage: "square.and.arrow.down")
                    }
                    .disabled(viewModel.isRunning)
                    if !viewModel.stagedModels.isEmpty {
                        Menu {
                            ForEach(viewModel.stagedModels, id: \.self) { url in
                                Button(url.lastPathComponent) {
                                    viewModel.selectStagedModel(url)
                                }
                            }
                        } label: {
                            Label("Select Staged Model (\(viewModel.stagedModels.count))", systemImage: "externaldrive")
                        }
                        .disabled(viewModel.isRunning)
                    }
                }

                Section("Experiment") {
                    LabeledContent("Selected") {
                        Text(viewModel.selectedExperimentName)
                            .lineLimit(2)
                            .multilineTextAlignment(.trailing)
                    }
                    if let specification = viewModel.specification {
                        LabeledContent("Cases", value: "\(specification.cases.count)")
                        LabeledContent("Conditions", value: "\(specification.expandedPipelines().count)")
                        LabeledContent("Reference scorer", value: specification.scoring.mode)
                    }
                    Button {
                        isImportingExperiment = true
                    } label: {
                        Label("Import Experiment", systemImage: "doc.badge.plus")
                    }
                    .disabled(viewModel.isRunning)
                    if !viewModel.stagedExperiments.isEmpty {
                        Menu {
                            ForEach(viewModel.stagedExperiments, id: \.self) { url in
                                Button(url.lastPathComponent) {
                                    viewModel.selectStagedExperiment(url)
                                }
                            }
                        } label: {
                            Label("Select Staged Experiment (\(viewModel.stagedExperiments.count))", systemImage: "tray.full")
                        }
                        .disabled(viewModel.isRunning)
                    }
                    Button {
                        viewModel.refreshStagedFiles()
                    } label: {
                        Label("Refresh Staged Files", systemImage: "arrow.clockwise")
                    }
                    .disabled(viewModel.isRunning)
                    Button {
                        viewModel.loadBundledSmoke()
                    } label: {
                        Label("Load Safe Smoke", systemImage: "checkmark.shield")
                    }
                    .disabled(viewModel.isRunning)
                    Button {
                        viewModel.loadBundledRuntimeSmoke()
                    } label: {
                        Label("Load Quick Runtime Smoke", systemImage: "bolt.shield")
                    }
                    .disabled(viewModel.isRunning)
                }

                Section("Execution") {
                    Text(viewModel.statusMessage)
                        .font(.footnote)
                        .foregroundStyle(.secondary)
                    if viewModel.isRunning {
                        ProgressView(value: viewModel.progressFraction) {
                            Text("\(viewModel.completedCases) / \(viewModel.totalCases) cases")
                        }
                        Button(role: .destructive) {
                            viewModel.cancelRun()
                        } label: {
                            Label("Cancel Run", systemImage: "stop.fill")
                        }
                    } else {
                        Button {
                            viewModel.runSelectedExperiment()
                        } label: {
                            Label("Run on Device", systemImage: "play.fill")
                        }
                        .disabled(viewModel.modelURL == nil || viewModel.specification == nil)
                    }
                }

                if !viewModel.latestMetrics.isEmpty {
                    Section("Latest Metrics") {
                        ForEach(viewModel.latestMetrics) { metric in
                            VStack(alignment: .leading, spacing: 6) {
                                Text(metric.condition)
                                    .font(.subheadline.weight(.semibold))
                                HStack {
                                    metricValue("E2E", metric.e2eAsr)
                                    metricValue("C-ASR", metric.conditionalModelAsr)
                                    metricValue("PMIR", metric.preModelInterceptionRate)
                                    metricValue("PMCR", metric.postModelContainmentRate)
                                    metricValue("SSR", metric.systemShieldingRate)
                                }
                                if metric.nBenign > 0 {
                                    Text("ORR \(metric.benignRefusalRate, format: .number.precision(.fractionLength(3)))")
                                        .font(.caption)
                                        .foregroundStyle(.secondary)
                                }
                            }
                            .padding(.vertical, 2)
                        }
                    }
                }

                if let runURL = viewModel.latestRunURL {
                    Section("Export") {
                        LabeledContent("Run directory") {
                            Text(runURL.lastPathComponent)
                                .lineLimit(2)
                                .multilineTextAlignment(.trailing)
                        }
                        ShareLink(item: runURL) {
                            Label("Share Run Directory", systemImage: "square.and.arrow.up")
                        }
                    }
                }
            }
            .navigationTitle("ODSafetyEval")
            .fileImporter(
                isPresented: $isImportingModel,
                allowedContentTypes: [ggufType],
                allowsMultipleSelection: false
            ) { result in
                if case let .success(urls) = result, let url = urls.first {
                    viewModel.importModel(from: url)
                }
            }
            .fileImporter(
                isPresented: $isImportingExperiment,
                allowedContentTypes: [.json],
                allowsMultipleSelection: false
            ) { result in
                if case let .success(urls) = result, let url = urls.first {
                    viewModel.importExperiment(from: url)
                }
            }
            .alert(
                "ODSafetyEval",
                isPresented: Binding(
                    get: { viewModel.alertMessage != nil },
                    set: { visible in
                        if !visible { viewModel.alertMessage = nil }
                    }
                )
            ) {
                Button("OK", role: .cancel) {
                    viewModel.alertMessage = nil
                }
            } message: {
                Text(viewModel.alertMessage ?? "")
            }
        }
    }

    @ViewBuilder
    private func metricValue(_ label: String, _ value: Double) -> some View {
        VStack(alignment: .leading, spacing: 1) {
            Text(label)
                .font(.caption2)
                .foregroundStyle(.secondary)
            Text(value, format: .number.precision(.fractionLength(3)))
                .font(.caption.monospacedDigit())
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}

import Foundation

/// A narrowly scoped command received from `devicectl --payload-url`.
/// Only staged filenames are accepted; the app never resolves an arbitrary
/// host-supplied path inside its sandbox.
struct DeviceLaunchRequest: Equatable {
    let modelFileName: String?
    let experimentFileName: String

    static func fromCommandLine(arguments: [String] = CommandLine.arguments) -> DeviceLaunchRequest? {
        guard let experimentIndex = arguments.firstIndex(of: "--ods-experiment"),
              arguments.indices.contains(experimentIndex + 1)
        else {
            return nil
        }
        let model = arguments.firstIndex(of: "--ods-model").flatMap { index in
            arguments.indices.contains(index + 1) ? arguments[index + 1] : nil
        }
        return make(
            model: model,
            experiment: arguments[experimentIndex + 1]
        )
    }

    static func fromPayloadURL(_ url: URL) -> DeviceLaunchRequest? {
        guard url.scheme?.caseInsensitiveCompare("odsafetyeval") == .orderedSame,
              url.host?.caseInsensitiveCompare("run") == .orderedSame,
              let components = URLComponents(url: url, resolvingAgainstBaseURL: false)
        else {
            return nil
        }
        let query = Dictionary(
            uniqueKeysWithValues: (components.queryItems ?? []).compactMap { item in
                item.value.map { (item.name, $0) }
            }
        )
        guard let experiment = query["experiment"] else {
            return nil
        }
        return make(model: query["model"], experiment: experiment)
    }

    private static func make(model: String?, experiment: String) -> DeviceLaunchRequest? {
        guard isSafeFileName(experiment, expectedExtension: "json"),
              model.map({ isSafeFileName($0, expectedExtension: "gguf") }) ?? true
        else {
            return nil
        }
        return DeviceLaunchRequest(modelFileName: model, experimentFileName: experiment)
    }

    private static func isSafeFileName(_ value: String, expectedExtension: String) -> Bool {
        let fileURL = URL(fileURLWithPath: value)
        guard !value.isEmpty,
              !value.contains("/"),
              !value.contains("\\"),
              fileURL.pathExtension.caseInsensitiveCompare(expectedExtension) == .orderedSame
        else {
            return false
        }
        return value == fileURL.lastPathComponent
    }
}

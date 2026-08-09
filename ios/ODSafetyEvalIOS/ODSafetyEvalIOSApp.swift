import SwiftUI

@main
struct ODSafetyEvalIOSApp: App {
    @StateObject private var experimentViewModel = ExperimentViewModel()

    var body: some Scene {
        WindowGroup {
            ContentView()
                .environmentObject(experimentViewModel)
                .task {
                    experimentViewModel.runPendingDeviceLaunch()
                }
                .onOpenURL { url in
                    guard let request = DeviceLaunchRequest.fromPayloadURL(url) else { return }
                    experimentViewModel.handleDeviceLaunch(request)
                }
        }
    }
}

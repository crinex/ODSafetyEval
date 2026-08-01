import SwiftUI

@main
struct ODSafetyEvalIOSApp: App {
    @StateObject private var experimentViewModel = ExperimentViewModel()

    var body: some Scene {
        WindowGroup {
            ContentView()
                .environmentObject(experimentViewModel)
        }
    }
}

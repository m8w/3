import AppKit

final class StimsAppDelegate: NSObject, NSApplicationDelegate {
    private var window: NSWindow!
    private var webContainer: StimsWebContainer!
    private let audio = AudioEngine()

    func applicationDidFinishLaunching(_ notification: Notification) {
        window = NSWindow(
            contentRect: NSRect(x: 100, y: 100, width: 1440, height: 900),
            styleMask: [.titled, .closable, .miniaturizable, .resizable, .fullSizeContentView],
            backing: .buffered,
            defer: false
        )
        window.title = "Stims — Experimental"
        window.titlebarAppearsTransparent = true
        window.isMovableByWindowBackground = true
        window.collectionBehavior = [.fullScreenPrimary]

        webContainer = StimsWebContainer()
        window.contentView = webContainer.view
        window.makeKeyAndOrderFront(nil)
        window.center()

        // Wire BlackHole bands → stims audio frames
        audio.onQ = { [weak webContainer] bands in
            webContainer?.sendAudioFrame(bands)
        }
        audio.start()

        NSApp.setActivationPolicy(.regular)
        NSApp.activate(ignoringOtherApps: true)
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }
}

// Entry point
let app = NSApplication.shared
let delegate = StimsAppDelegate()
app.delegate = delegate
app.run()

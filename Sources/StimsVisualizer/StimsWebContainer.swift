import WebKit

// Loads toil.fyi (the stims renderer) in a WKWebView and bridges BlackHole
// audio into it via the stims postMessage protocol:
//   window.postMessage({ type: 'toil:audio_frame', bands: [0..1 × 32] }, '*')
//
// stims' agent-bridge.ts accepts self-postMessages with full authority and
// pipes our bands through resampleHostBands() → synthetic oscillators →
// AudioContext analyser → preset reactivity.
//
// First launch: stims shows its own UI. Click "Demo" to start audio, then
// BlackHole audio takes over automatically once frames arrive.

final class StimsWebContainer: NSObject, WKNavigationDelegate {

    let view: WKWebView
    private var audioEnabled = false

    private static let stimsURL = URL(string: "https://toil.fyi/?audio=demo")!

    override init() {
        let config = WKWebViewConfiguration()
        // Allow audio/video without requiring a user gesture tap.
        config.mediaTypesRequiringUserActionForPlayback = []

        view = WKWebView(frame: .zero, configuration: config)
        super.init()

        view.navigationDelegate = self
        view.load(URLRequest(url: Self.stimsURL))
    }

    // MARK: - Audio bridge

    /// Push 32 normalised [0,1] bands from BlackHole into stims each frame.
    func sendAudioFrame(_ bands: [Float]) {
        let bandsStr = bands.map { String(format: "%.4f", min(1.0, max(0.0, $0))) }
                            .joined(separator: ",")
        view.evaluateJavaScript(
            "window.postMessage({type:'toil:audio_frame',bands:[\(bandsStr)]},'*');",
            completionHandler: nil
        )
    }

    // MARK: - WKNavigationDelegate

    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
        webView.window?.makeFirstResponder(webView)

        // Try to programmatically start demo audio once stims is ready.
        // If WebKit's autoplay policy blocks this, the user clicks "Demo" once
        // in the stims UI — after that, our frames take over automatically.
        DispatchQueue.main.asyncAfter(deadline: .now() + 1.5) {
            webView.evaluateJavaScript(
                "window.stimState?.enableDemoAudio?.().catch(function(){});",
                completionHandler: nil
            )
        }
    }

    func webView(_ webView: WKWebView, didFail navigation: WKNavigation!, withError error: Error) {
        print("[Stims] Navigation failed: \(error.localizedDescription)")
    }
}

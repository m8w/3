// swift-tools-version:5.9
//
// StimsVisualizer — Experimental
//
// Loads toil.fyi (zz-plant/stims) in a WKWebView and feeds BlackHole 2ch
// system audio into it via the stims postMessage audio bridge:
//   window.postMessage({ type: 'toil:audio_frame', bands: [32 × 0..1] }, '*')
//
// OPEN IN XCODE:
//   File → Open → select this Package.swift
//   Select "StimsVisualizer" scheme → My Mac → ⌘R
//
// AUDIO SETUP:
//   Requires BlackHole 2ch (https://existential.audio/blackhole/)
//   Audio MIDI Setup → Multi-Output Device → BlackHole 2ch + speakers/headphones
//   System Settings → Sound → Output → that Multi-Output Device
//
// FIRST LAUNCH:
//   App loads toil.fyi. Click "Demo" once in the stims UI to start audio.
//   After that, BlackHole audio drives the visuals automatically.
//   Needs internet to load toil.fyi.

import PackageDescription

let package = Package(
    name: "StimsVisualizer",
    platforms: [
        .macOS(.v13)
    ],
    targets: [
        .executableTarget(
            name: "StimsVisualizer",
            path: "Sources/StimsVisualizer"
        )
    ]
)

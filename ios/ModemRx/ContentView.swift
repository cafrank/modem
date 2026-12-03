import AVFoundation
import SwiftUI

/// The camera's view, with the sender's frame outlined on top of it.
final class PreviewUIView: UIView {
    override class var layerClass: AnyClass { AVCaptureVideoPreviewLayer.self }
    var previewLayer: AVCaptureVideoPreviewLayer { layer as! AVCaptureVideoPreviewLayer }
    private let outline = CAShapeLayer()

    override init(frame: CGRect) {
        super.init(frame: frame)
        previewLayer.videoGravity = .resizeAspect
        outline.fillColor = nil
        outline.lineWidth = 4
        outline.lineJoin = .round
        layer.addSublayer(outline)
    }

    required init?(coder: NSCoder) {
        fatalError("not used")
    }

    override func layoutSubviews() {
        super.layoutSubviews()
        outline.frame = bounds
        // The app is locked to landscape with the camera's own orientation.
        if let connection = previewLayer.connection, connection.isVideoOrientationSupported {
            connection.videoOrientation = .landscapeRight
        }
    }

    func show(quad: [CGPoint], color: UIColor) {
        guard quad.count == 4 else {
            outline.path = nil
            return
        }
        let path = UIBezierPath()
        for (i, p) in quad.enumerated() {
            let q = previewLayer.layerPointConverted(fromCaptureDevicePoint: p)
            if i == 0 { path.move(to: q) } else { path.addLine(to: q) }
        }
        path.close()
        outline.strokeColor = color.cgColor
        outline.path = path.cgPath
    }
}

struct CameraPreview: UIViewRepresentable {
    let session: AVCaptureSession
    let quad: [CGPoint]
    let color: Color

    func makeUIView(context: Context) -> PreviewUIView {
        let view = PreviewUIView()
        view.previewLayer.session = session
        return view
    }

    func updateUIView(_ view: PreviewUIView, context: Context) {
        view.show(quad: quad, color: UIColor(color))
    }
}

struct ContentView: View {
    @StateObject private var model = ReceiverModel()

    var body: some View {
        ZStack {
            Color.black.ignoresSafeArea()
            if model.mode == .video {
                CameraPreview(session: model.camera.session, quad: model.quad, color: model.signal.color)
                    .ignoresSafeArea()
            } else {
                levelMeter
            }
            VStack(spacing: 0) {
                Text(model.advice)
                    .font(.title3.weight(.semibold))
                    .foregroundColor(model.signal.color)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(12)
                    .background(Color.black.opacity(0.65))
                Spacer()
                controls
            }
        }
        .onAppear { model.start() }
        .sheet(item: $model.received, onDismiss: { model.restart() }) { file in
            ReceivedView(file: file) { model.received = nil }
        }
        .alert("Problem", isPresented: Binding(get: { model.problem != nil },
                                               set: { if !$0 { model.problem = nil } })) {
            Button("OK", role: .cancel) {}
        } message: {
            Text(model.problem ?? "")
        }
    }

    private var levelMeter: some View {
        VStack(spacing: 16) {
            Image(systemName: "waveform")
                .font(.system(size: 72))
                .foregroundColor(model.signal.color)
            ProgressView(value: min(model.level * 4, 1))
                .tint(model.signal.color)
                .frame(width: 320)
            Text("microphone level")
                .font(.footnote)
                .foregroundColor(.gray)
        }
    }

    private var controls: some View {
        VStack(spacing: 10) {
            ProgressView(value: model.need > 0 ? Double(model.have) / Double(model.need) : 0)
                .tint(.green)
            Text(model.detail)
                .font(.footnote.monospacedDigit())
                .foregroundColor(.white)
                .frame(maxWidth: .infinity, alignment: .leading)
            HStack(spacing: 24) {
                Picker("Mode", selection: $model.mode) {
                    ForEach(Mode.allCases) { Text($0.rawValue).tag($0) }
                }
                .pickerStyle(.segmented)
                .frame(width: 220)
                if model.mode == .video {
                    Image(systemName: "minus.magnifyingglass").foregroundColor(.white)
                    Slider(value: $model.zoom, in: 1...6)
                    Image(systemName: "plus.magnifyingglass").foregroundColor(.white)
                } else {
                    Spacer()
                }
                Button("Start over") { model.restart() }
            }
        }
        .padding(12)
        .background(Color.black.opacity(0.65))
    }
}

struct ReceivedView: View {
    let file: ReceivedFile
    let again: () -> Void

    var body: some View {
        VStack(spacing: 20) {
            Image(systemName: "checkmark.seal.fill")
                .font(.system(size: 64))
                .foregroundColor(.green)
            Text("Received \(file.bytes) bytes")
                .font(.title2.weight(.semibold))
            Text("SHA-256 verified. \(file.fixed) bytes repaired on the way."
                 + (file.seconds >= 1
                    ? String(format: " %.1f kB/s over %.0f s.", Double(file.bytes) / file.seconds / 1000, file.seconds)
                    : ""))
                .multilineTextAlignment(.center)
                .foregroundColor(.secondary)
            Text(file.url.lastPathComponent)
                .font(.footnote.monospaced())
            ShareLink(item: file.url) {
                Label("Save or share the file", systemImage: "square.and.arrow.up")
            }
            .buttonStyle(.borderedProminent)
            Button("Receive another", action: again)
        }
        .padding(32)
    }
}

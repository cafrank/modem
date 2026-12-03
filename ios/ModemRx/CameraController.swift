import AVFoundation

/// Runs the back camera and hands every image to the video decoder.
final class CameraController: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    let session = AVCaptureSession()
    var onStatus: ((MDMVideoStatus) -> Void)?
    var onResult: ((Data, Int) -> Void)?
    var onProblem: ((String) -> Void)?

    private let queue = DispatchQueue(label: "modem.camera")
    private let receiver = MDMVideoReceiver()
    private var device: AVCaptureDevice?
    private var configured = false
    private var finished = false

    func start() {
        AVCaptureDevice.requestAccess(for: .video) { granted in
            guard granted else {
                self.report("Camera access is off. Allow it in Settings > Privacy > Camera.")
                return
            }
            self.queue.async {
                if !self.configured { self.configure() }
                guard self.configured else { return }
                self.receiver.reset()
                self.finished = false
                if !self.session.isRunning { self.session.startRunning() }
            }
        }
    }

    func stop() {
        queue.async {
            if self.session.isRunning { self.session.stopRunning() }
        }
    }

    /// Digital zoom, 1 = widest.
    func setZoom(_ factor: Double) {
        queue.async {
            guard let device = self.device else { return }
            let top = min(device.activeFormat.videoMaxZoomFactor, 6)
            do {
                try device.lockForConfiguration()
                device.videoZoomFactor = CGFloat(min(max(1, factor), Double(top)))
                device.unlockForConfiguration()
            } catch {
                // Zoom is a convenience; carry on without it.
            }
        }
    }

    private func configure() {
        guard let camera = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back),
              let input = try? AVCaptureDeviceInput(device: camera) else {
            report("No usable back camera.")
            return
        }
        session.beginConfiguration()
        session.sessionPreset = .hd1920x1080
        guard session.canAddInput(input) else {
            session.commitConfiguration()
            report("Could not use the camera.")
            return
        }
        session.addInput(input)
        let output = AVCaptureVideoDataOutput()
        output.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
        output.alwaysDiscardsLateVideoFrames = true      // decoding may be slower than the camera
        output.setSampleBufferDelegate(self, queue: queue)
        guard session.canAddOutput(output) else {
            session.commitConfiguration()
            report("Could not read images from the camera.")
            return
        }
        session.addOutput(output)
        session.commitConfiguration()
        if (try? camera.lockForConfiguration()) != nil {
            if camera.isFocusModeSupported(.continuousAutoFocus) { camera.focusMode = .continuousAutoFocus }
            if camera.isExposureModeSupported(.continuousAutoExposure) { camera.exposureMode = .continuousAutoExposure }
            camera.unlockForConfiguration()
        }
        device = camera
        configured = true
    }

    private func report(_ text: String) {
        DispatchQueue.main.async { self.onProblem?(text) }
    }

    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer,
                       from connection: AVCaptureConnection) {
        guard !finished, let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        let status = receiver.feed(pixelBuffer: pixelBuffer)
        var result: Data?
        if status.done {
            finished = true
            result = receiver.resultData()
        }
        let fixed = receiver.bytesFixed()
        DispatchQueue.main.async {
            self.onStatus?(status)
            if let result = result { self.onResult?(result, fixed) }
        }
    }
}

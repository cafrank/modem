import AVFoundation

/// Runs the microphone and hands 48 kHz mono samples to the audio decoder.
final class AudioController {
    var onStatus: ((MDMAudioStatus) -> Void)?
    var onResult: ((Data, Int) -> Void)?
    var onProblem: ((String) -> Void)?

    private let engine = AVAudioEngine()
    private let queue = DispatchQueue(label: "modem.audio")
    private let receiver = MDMAudioReceiver()
    private var converter: AVAudioConverter?
    private var finished = false
    private var running = false
    private let target = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 48000,
                                       channels: 1, interleaved: false)!

    func start() {
        AVAudioSession.sharedInstance().requestRecordPermission { granted in
            DispatchQueue.main.async {
                guard granted else {
                    self.onProblem?("Microphone access is off. Allow it in Settings > Privacy > Microphone.")
                    return
                }
                self.begin()
            }
        }
    }

    private func begin() {
        guard !running else { return }
        do {
            let session = AVAudioSession.sharedInstance()
            // Measurement mode turns off the automatic gain and voice
            // processing, which would distort the signal.
            try session.setCategory(.record, mode: .measurement)
            try session.setPreferredSampleRate(48000)
            try session.setActive(true)
            queue.sync {
                receiver.reset()
                finished = false
            }
            let input = engine.inputNode
            let format = input.outputFormat(forBus: 0)
            guard format.sampleRate > 0, let conv = AVAudioConverter(from: format, to: target) else {
                onProblem?("The microphone gave no usable audio format.")
                return
            }
            converter = conv
            input.removeTap(onBus: 0)
            input.installTap(onBus: 0, bufferSize: 4800, format: format) { [weak self] buffer, _ in
                self?.handle(buffer)
            }
            engine.prepare()
            try engine.start()
            running = true
        } catch {
            onProblem?("Could not start the microphone: \(error.localizedDescription)")
        }
    }

    func stop() {
        guard running else { return }
        engine.inputNode.removeTap(onBus: 0)
        engine.stop()
        running = false
        try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
    }

    private func handle(_ buffer: AVAudioPCMBuffer) {
        guard let converter = converter else { return }
        let ratio = target.sampleRate / buffer.format.sampleRate
        let capacity = AVAudioFrameCount(Double(buffer.frameLength) * ratio) + 64
        guard let out = AVAudioPCMBuffer(pcmFormat: target, frameCapacity: capacity) else { return }
        var given = false
        var failure: NSError?
        converter.convert(to: out, error: &failure) { _, status in
            if given {
                status.pointee = .noDataNow
                return nil
            }
            given = true
            status.pointee = .haveData
            return buffer
        }
        guard failure == nil, out.frameLength > 0, let channels = out.floatChannelData else { return }
        let samples = Array(UnsafeBufferPointer(start: channels[0], count: Int(out.frameLength)))
        queue.async {
            guard !self.finished else { return }
            let status = samples.withUnsafeBufferPointer { ptr in
                self.receiver.feed(samples: ptr.baseAddress!, count: ptr.count)
            }
            var result: Data?
            if status.done {
                self.finished = true
                result = self.receiver.resultData()
            }
            let fixed = self.receiver.bytesFixed()
            DispatchQueue.main.async {
                self.onStatus?(status)
                if let result = result { self.onResult?(result, fixed) }
            }
        }
    }
}

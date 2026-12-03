import AVFoundation
import SwiftUI

enum Mode: String, CaseIterable, Identifiable {
    case video = "Video"
    case audio = "Audio"
    var id: String { rawValue }
}

enum Signal {
    case none, weak, good
    var color: Color {
        switch self {
        case .none: return .red
        case .weak: return .orange
        case .good: return .green
        }
    }
}

struct ReceivedFile: Identifiable {
    let id = UUID()
    let url: URL
    let bytes: Int
    let fixed: Int
    let seconds: Double
}

/// Everything the screen shows, fed by the camera or the microphone.
final class ReceiverModel: ObservableObject {
    @Published var mode: Mode = .video { didSet { if mode != oldValue { restart() } } }
    @Published var advice = "Point the camera at the sender's screen."
    @Published var signal: Signal = .none
    @Published var have = 0
    @Published var need = 0
    @Published var detail = "waiting for data"
    @Published var quad: [CGPoint] = []          // corners, each 0...1 across the camera image
    @Published var level = 0.0                   // microphone level, 0...1
    @Published var zoom = 1.0 { didSet { camera.setZoom(zoom) } }
    @Published var received: ReceivedFile?
    @Published var problem: String?

    let camera = CameraController()
    private let audio = AudioController()
    private var firstData: Date?

    init() {
        camera.onStatus = { [weak self] in self?.show(video: $0) }
        camera.onResult = { [weak self] data, fixed in self?.finish(data, fixed: fixed) }
        camera.onProblem = { [weak self] in self?.problem = $0 }
        audio.onStatus = { [weak self] in self?.show(audio: $0) }
        audio.onResult = { [weak self] data, fixed in self?.finish(data, fixed: fixed) }
        audio.onProblem = { [weak self] in self?.problem = $0 }
    }

    func start() {
        have = 0
        need = 0
        quad = []
        signal = .none
        firstData = nil
        detail = "waiting for data"
        switch mode {
        case .video:
            advice = "Point the camera at the sender's screen."
            audio.stop()
            camera.start()
        case .audio:
            advice = "Listening. Start the sender."
            camera.stop()
            audio.start()
        }
    }

    func stop() {
        camera.stop()
        audio.stop()
    }

    func restart() {
        received = nil
        start()
    }

    private func rate() -> String {
        guard let began = firstData, need > 0 else { return "" }
        let seconds = max(Date().timeIntervalSince(began), 0.5)
        let perBlock = mode == .video ? 200.0 : 295.0
        return String(format: "  %.1f kB/s", Double(have) * perBlock / seconds / 1000)
    }

    private func show(video s: MDMVideoStatus) {
        guard received == nil, mode == .video else { return }
        have = s.have
        need = s.need
        if s.have > 0, firstData == nil { firstData = Date() }
        if s.failed {
            signal = .none
            advice = "Everything arrived but the checksum did not match. Start again."
            quad = []
            return
        }
        guard s.seen, s.imageWidth > 0, s.imageHeight > 0 else {
            quad = []
            signal = .none
            advice = "No screen in view. Point the camera at the sender's screen."
            return
        }
        let w = CGFloat(s.imageWidth), h = CGFloat(s.imageHeight)
        let corners = (0..<4).map { s.corner($0) }
        quad = corners.map { CGPoint(x: $0.x / w, y: $0.y / h) }
        let xs = corners.map { $0.x }, ys = corners.map { $0.y }
        let fill = (xs.max()! - xs.min()!) / w
        let cut = xs.min()! < 4 || ys.min()! < 4 || xs.max()! > w - 4 || ys.max()! > h - 4
        signal = s.good > 0 ? .good : .weak
        if cut {
            advice = "The frame is cut off at the edge. Move back or re-aim."
        } else if s.good == 0 && fill < 0.5 {
            advice = "Screen is small in view. Move closer or zoom in."
        } else if s.good == 0 {
            advice = "Frame found but not readable. Check focus, glare and distance."
        } else if s.good < s.bands {
            advice = "Reading \(s.good) of \(s.bands) bands. Hold steady."
        } else {
            advice = "Reading all \(s.bands) bands. Hold steady."
        }
        if s.need > 0 {
            detail = "\(100 * s.have / s.need)%  \(s.have)/\(s.need) blocks\(rate())  "
                + "\(s.cellsWide)x\(s.cellsHigh) cells, \(s.colors) colours"
        } else {
            detail = "waiting for data"
        }
    }

    private func show(audio s: MDMAudioStatus) {
        guard received == nil, mode == .audio else { return }
        have = s.have
        need = s.need
        level = s.level
        if s.have > 0, firstData == nil { firstData = Date() }
        if s.failed {
            signal = .none
            advice = "Everything arrived but the checksum did not match. Start again."
        } else if s.need > 0 {
            signal = .good
            advice = s.have < s.need
                ? "Receiving. If it stalls, run the sender again to fill the gaps."
                : "Receiving."
            detail = "\(100 * s.have / s.need)%  \(s.have)/\(s.need) frames  "
                + (s.robust ? "robust" : "normal") + " mode"
        } else {
            signal = s.level > 0.01 ? .weak : .none
            advice = s.level > 0.01 ? "Hearing sound, no data yet." : "Listening. Start the sender."
            detail = "waiting for data"
        }
    }

    private func finish(_ data: Data, fixed: Int) {
        guard received == nil else { return }
        stop()
        // A gzip stream is almost certainly the tar czf the sender piped in.
        let gzip = data.count >= 2 && data[data.startIndex] == 0x1f && data[data.startIndex + 1] == 0x8b
        let stamp = Int(Date().timeIntervalSince1970)
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("received-\(stamp).\(gzip ? "tgz" : "bin")")
        do {
            try data.write(to: url)
        } catch {
            problem = "Received \(data.count) bytes but could not save them: \(error.localizedDescription)"
            return
        }
        let seconds = firstData.map { Date().timeIntervalSince($0) } ?? 0
        signal = .good
        advice = "Done."
        received = ReceivedFile(url: url, bytes: data.count, fixed: fixed, seconds: seconds)
    }
}

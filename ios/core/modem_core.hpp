// Receiver half of modem.py in portable C++17 + OpenCV.
//
// This file and modem_core.cpp have no iOS dependencies: the same code is
// built into the iPad app and into a command-line test on Linux, where it
// is checked against pictures and sound produced by modem.py itself.
// The protocol is described in modem.py; keep the two in step.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <opencv2/core.hpp>

namespace modem {

// ------------------------------------------------------------ small pieces
uint32_t crc32(const uint8_t* data, size_t n);
std::array<uint8_t, 32> sha256(const uint8_t* data, size_t n);

// Reed-Solomon(255, 255 - nsym) over GF(256), polynomial 0x11D, roots
// alpha^0 .. alpha^(nsym-1). Same code as the RS class in modem.py.
class RS {
public:
    explicit RS(int nsym);
    int k() const { return 255 - nsym_; }
    void encode(const uint8_t* msg, uint8_t* cw) const;   // k bytes -> 255
    int decode(uint8_t* cw) const;                         // in place; bytes fixed, or -1
private:
    int nsym_;
    std::vector<uint8_t> gen_;                             // generator, highest power first, without the leading 1
};

// Which of a generation's blocks packet `pid` XORs together. Must match
// packet_mask() in modem.py bit for bit, including Python's random module.
std::vector<uint64_t> packet_mask(int gen, uint32_t pid, int kg);

// Blocks in each generation for a stream of this many bytes.
std::vector<int> gen_sizes(uint32_t total_len);

// -------------------------------------------------------------------- video
struct VideoStatus {
    bool seen = false;        // a bright four-sided outline is in view
    bool framed = false;      // ...and it checked out as the sender's frame
    float quad[8] = {0};      // its corners x0,y0 .. x3,y3 in image pixels
    bool tracking = false;    // following a region of the image
    int roi[4] = {0};         // that region: x0, y0, x1, y1
    int good = 0, bands = 0;  // bands read / expected in this image
    long have = 0, need = 0;  // blocks received / needed
    int cells_w = 0, cells_h = 0, colors = 0;   // detected layout, 0 until known
    bool done = false;
    bool failed = false;      // everything arrived but the SHA-256 did not match
};

class VideoReceiver {
public:
    VideoReceiver();
    ~VideoReceiver();
    VideoStatus feed(const cv::Mat& bgr);                  // one camera image, CV_8UC3
    bool done() const;
    const std::vector<uint8_t>& result() const;
    long bytes_fixed() const;
private:
    struct Impl;
    std::unique_ptr<Impl> d_;
};

// -------------------------------------------------------------------- audio
struct AudioStatus {
    long have = 0, need = 0;  // frames received / needed
    long failed = 0;          // sync hits that did not decode
    bool robust = false;
    double level = 0;         // RMS of the last samples fed, 0..1
    bool done = false;
    bool failed_hash = false;
};

class AudioReceiver {
public:
    AudioReceiver();
    ~AudioReceiver();
    AudioStatus feed(const float* samples, size_t n);     // 48 kHz mono
    bool done() const;
    const std::vector<uint8_t>& result() const;
    long bytes_fixed() const;
private:
    struct Impl;
    std::unique_ptr<Impl> d_;
};

}  // namespace modem

// Command-line check of modem_core against output from modem.py.
// Not part of the app. See ios/README.md for how it is used.
//
//   test_main mask GEN PID KG        print a packet mask as hex words
//   test_main video DIR OUT          feed DIR/0000.png, 0001.png, ... ; write result to OUT
//   test_main audio FILE.wav OUT     feed a 16-bit 48 kHz mono WAV; write result to OUT
#include "modem_core.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>

#include <opencv2/imgcodecs.hpp>

static int write_out(const char* path, const std::vector<uint8_t>& data) {
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
    return f.good() ? 0 : 2;
}

int main(int argc, char** argv) {
    if (argc >= 5 && !std::strcmp(argv[1], "mask")) {
        for (uint64_t w : modem::packet_mask(std::atoi(argv[2]), static_cast<uint32_t>(std::strtoul(argv[3], nullptr, 10)), std::atoi(argv[4])))
            std::printf("%016llx\n", static_cast<unsigned long long>(w));
        return 0;
    }
    if (argc >= 4 && !std::strcmp(argv[1], "video")) {
        modem::VideoReceiver rx;
        modem::VideoStatus s;
        int n = 0, good = 0;
        for (;; n++) {
            char name[1024];
            std::snprintf(name, sizeof name, "%s/%04d.png", argv[2], n);
            cv::Mat img = cv::imread(name, cv::IMREAD_COLOR);
            if (img.empty()) break;
            s = rx.feed(img);
            good += s.good;
            if (s.done || s.failed) { n++; break; }
        }
        std::fprintf(stderr, "images %d, bands read %d, blocks %ld/%ld, layout %dx%d %d colours, fixed %ld, %s\n", n, good,
                     s.have, s.need, s.cells_w, s.cells_h, s.colors, rx.bytes_fixed(),
                     s.done ? "DONE" : s.failed ? "HASH MISMATCH" : "incomplete");
        return s.done ? write_out(argv[3], rx.result()) : 1;
    }
    if (argc >= 4 && !std::strcmp(argv[1], "audio")) {
        std::ifstream f(argv[2], std::ios::binary);
        std::vector<char> raw((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        if (raw.size() < 44) return 2;
        size_t count = (raw.size() - 44) / 2;                  // plain 44-byte header, as modem.py writes
        std::vector<float> samples(count);
        for (size_t i = 0; i < count; i++) {
            int16_t v;
            std::memcpy(&v, raw.data() + 44 + 2 * i, 2);
            samples[i] = v / 32768.0f;
        }
        samples.resize(count + 48000, 0.0f);                    // flush the last frame through
        modem::AudioReceiver rx;
        modem::AudioStatus s;
        for (size_t i = 0; i < samples.size() && !s.done; i += 4800)
            s = rx.feed(samples.data() + i, std::min<size_t>(4800, samples.size() - i));
        std::fprintf(stderr, "frames %ld/%ld, %s, sync misses %ld, fixed %ld, %s\n", s.have, s.need,
                     s.robust ? "robust" : "normal", s.failed, rx.bytes_fixed(),
                     s.done ? "DONE" : s.failed_hash ? "HASH MISMATCH" : "incomplete");
        return s.done ? write_out(argv[3], rx.result()) : 1;
    }
    std::fprintf(stderr, "usage: test_main mask GEN PID KG | video DIR OUT | audio FILE.wav OUT\n");
    return 2;
}

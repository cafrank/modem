// See modem_core.hpp. Function names follow modem.py so the two can be
// read side by side.
#include "modem_core.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstring>

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/objdetect/aruco_detector.hpp>

namespace modem {

// ===================================================================== crc32
uint32_t crc32(const uint8_t* data, size_t n) {
    static uint32_t table[256];
    static bool ready = false;
    if (!ready) {
        for (uint32_t i = 0; i < 256; i++) {
            uint32_t c = i;
            for (int j = 0; j < 8; j++) c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            table[i] = c;
        }
        ready = true;
    }
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; i++) c = table[(c ^ data[i]) & 0xFF] ^ (c >> 8);
    return c ^ 0xFFFFFFFFu;
}

// ==================================================================== sha256
std::array<uint8_t, 32> sha256(const uint8_t* data, size_t n) {
    static const uint32_t K[64] = {
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
    uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    std::vector<uint8_t> msg(data, data + n);
    msg.push_back(0x80);
    while (msg.size() % 64 != 56) msg.push_back(0);
    uint64_t bits = static_cast<uint64_t>(n) * 8;
    for (int i = 7; i >= 0; i--) msg.push_back(static_cast<uint8_t>(bits >> (8 * i)));
    auto rotr = [](uint32_t x, int r) { return (x >> r) | (x << (32 - r)); };
    for (size_t off = 0; off < msg.size(); off += 64) {
        uint32_t w[64];
        for (int i = 0; i < 16; i++)
            w[i] = (uint32_t(msg[off + 4 * i]) << 24) | (uint32_t(msg[off + 4 * i + 1]) << 16) |
                   (uint32_t(msg[off + 4 * i + 2]) << 8) | uint32_t(msg[off + 4 * i + 3]);
        for (int i = 16; i < 64; i++) {
            uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; i++) {
            uint32_t s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t t1 = hh + s1 + ((e & f) ^ (~e & g)) + K[i] + w[i];
            uint32_t s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t t2 = s0 + ((a & b) ^ (a & c) ^ (b & c));
            hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }
    std::array<uint8_t, 32> out{};
    for (int i = 0; i < 8; i++)
        for (int j = 0; j < 4; j++) out[4 * i + j] = static_cast<uint8_t>(h[i] >> (24 - 8 * j));
    return out;
}

// ============================================================== Reed-Solomon
namespace {
struct GF {
    uint8_t exp[512];
    uint8_t log[256];
    GF() {
        int x = 1;
        for (int i = 0; i < 255; i++) {
            exp[i] = static_cast<uint8_t>(x);
            log[x] = static_cast<uint8_t>(i);
            x <<= 1;
            if (x & 0x100) x ^= 0x11D;
        }
        for (int i = 255; i < 512; i++) exp[i] = exp[i - 255];
        log[0] = 0;
    }
    uint8_t mul(uint8_t a, uint8_t b) const { return (a && b) ? exp[log[a] + log[b]] : 0; }
    uint8_t div(uint8_t a, uint8_t b) const { return a ? exp[(log[a] + 255 - log[b]) % 255] : 0; }
};
const GF& gf() {
    static const GF g;
    return g;
}
}  // namespace

RS::RS(int nsym) : nsym_(nsym) {
    const GF& g = gf();
    std::vector<uint8_t> poly{1};                          // highest power first
    for (int i = 0; i < nsym; i++) {
        std::vector<uint8_t> nxt(poly);
        nxt.push_back(0);
        for (size_t j = 0; j < poly.size(); j++) nxt[j + 1] ^= g.mul(poly[j], g.exp[i]);
        poly.swap(nxt);
    }
    gen_.assign(poly.begin() + 1, poly.end());
}

void RS::encode(const uint8_t* msg, uint8_t* cw) const {
    const GF& g = gf();
    std::vector<uint8_t> rem(nsym_, 0);
    for (int col = 0; col < k(); col++) {
        uint8_t f = msg[col] ^ rem[0];
        for (int i = 0; i + 1 < nsym_; i++) rem[i] = rem[i + 1];
        rem[nsym_ - 1] = 0;
        if (f)
            for (int i = 0; i < nsym_; i++) rem[i] ^= g.mul(gen_[i], f);
    }
    std::memcpy(cw, msg, k());
    std::memcpy(cw + k(), rem.data(), nsym_);
}

int RS::decode(uint8_t* cw) const {
    const GF& g = gf();
    const int nsym = nsym_;
    auto syndromes = [&](std::vector<uint8_t>& s) {
        bool any = false;
        for (int i = 0; i < nsym; i++) {
            uint8_t acc = 0;                               // Horner: cw[0] is the highest power
            for (int j = 0; j < 255; j++) acc = g.mul(acc, g.exp[i]) ^ cw[j];
            s[i] = acc;
            any = any || acc;
        }
        return any;
    };
    std::vector<uint8_t> s(nsym);
    if (!syndromes(s)) return 0;
    // Berlekamp-Massey; polynomials are lowest power first.
    std::vector<uint8_t> c{1}, b{1};
    int ln = 0, m = 1;
    uint8_t bb = 1;
    for (int n = 0; n < nsym; n++) {
        uint8_t d = s[n];
        for (int i = 1; i <= ln; i++)
            if (i < static_cast<int>(c.size())) d ^= g.mul(c[i], s[n - i]);
        if (d == 0) {
            m++;
            continue;
        }
        uint8_t coef = g.div(d, bb);
        std::vector<uint8_t> t(c);
        if (c.size() < b.size() + m) c.resize(b.size() + m, 0);
        for (size_t i = 0; i < b.size(); i++) c[i + m] ^= g.mul(coef, b[i]);
        if (2 * ln <= n) {
            ln = n + 1 - ln;
            b.swap(t);
            bb = d;
            m = 1;
        } else {
            m++;
        }
    }
    if (ln > nsym / 2) return -1;
    c.resize(ln + 1, 0);                                   // lambda
    std::vector<uint8_t> omega(nsym, 0);
    for (int i = 0; i < nsym; i++) {
        uint8_t acc = 0;
        for (int j = 0; j <= std::min(i, ln); j++) acc ^= g.mul(c[j], s[i - j]);
        omega[i] = acc;
    }
    auto ev = [&](const std::vector<uint8_t>& poly, int lx) {   // poly at alpha^lx
        uint8_t acc = 0;
        for (size_t i = 0; i < poly.size(); i++)
            if (poly[i]) acc ^= g.exp[(g.log[poly[i]] + lx * static_cast<int>(i)) % 255];
        return acc;
    };
    std::vector<uint8_t> dlam(ln, 0);                      // lambda'
    for (int i = 1; i <= ln; i++) dlam[i - 1] = (i % 2) ? c[i] : 0;
    int found = 0;
    for (int j = 0; j < 255; j++) {
        int p = 254 - j;                                   // locator X = alpha^p
        int inv = (255 - p) % 255;
        if (ev(c, inv)) continue;
        uint8_t den = ev(dlam, inv);
        if (den == 0) return -1;
        cw[j] ^= g.div(g.mul(g.exp[p], ev(omega, inv)), den);
        found++;
    }
    if (found != ln || syndromes(s)) return -1;
    return found;
}

// ================================================================== fountain
namespace {
// Python's random.Random(seed).getrandbits(k): MT19937 seeded by init_by_array.
struct PyRandom {
    uint32_t mt[624];
    int idx = 624;
    explicit PyRandom(uint64_t seed) {
        uint32_t key[2] = {static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32)};
        int len = key[1] ? 2 : 1;
        mt[0] = 19650218u;
        for (int i = 1; i < 624; i++) mt[i] = 1812433253u * (mt[i - 1] ^ (mt[i - 1] >> 30)) + i;
        int i = 1, j = 0;
        for (int k = std::max(624, len); k; k--) {
            mt[i] = (mt[i] ^ ((mt[i - 1] ^ (mt[i - 1] >> 30)) * 1664525u)) + key[j] + j;
            i++; j++;
            if (i >= 624) { mt[0] = mt[623]; i = 1; }
            if (j >= len) j = 0;
        }
        for (int k = 623; k; k--) {
            mt[i] = (mt[i] ^ ((mt[i - 1] ^ (mt[i - 1] >> 30)) * 1566083941u)) - i;
            i++;
            if (i >= 624) { mt[0] = mt[623]; i = 1; }
        }
        mt[0] = 0x80000000u;
    }
    uint32_t next() {
        if (idx >= 624) {
            for (int k = 0; k < 624; k++) {
                uint32_t y = (mt[k] & 0x80000000u) | (mt[(k + 1) % 624] & 0x7fffffffu);
                mt[k] = mt[(k + 397) % 624] ^ (y >> 1) ^ ((y & 1) ? 0x9908b0dfu : 0);
            }
            idx = 0;
        }
        uint32_t y = mt[idx++];
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c5680u;
        y ^= (y << 15) & 0xefc60000u;
        y ^= y >> 18;
        return y;
    }
};

const int V_BLOCK = 200, V_GEN = 1024;
const int MASK_WORDS = V_GEN / 64, ROW_WORDS = MASK_WORDS + V_BLOCK / 8;
using Row = std::array<uint64_t, ROW_WORDS>;              // block mask, then the XORed payload

int lowest_bit(const Row& r) {
    for (int w = 0; w < MASK_WORDS; w++)
        if (r[w]) return w * 64 + __builtin_ctzll(r[w]);
    return -1;
}
}  // namespace

std::vector<uint64_t> packet_mask(int gen, uint32_t pid, int kg) {
    std::vector<uint64_t> out(MASK_WORDS, 0);
    if (pid < static_cast<uint32_t>(kg)) {
        out[pid / 64] = 1ull << (pid % 64);
        return out;
    }
    PyRandom rng(static_cast<uint64_t>(pid) * 65537u + static_cast<uint64_t>(gen));
    bool any = false;
    int k = kg;
    for (int i = 0; k > 0; i++, k -= 32) {
        uint32_t r = rng.next();
        if (k < 32) r >>= (32 - k);
        out[i / 2] |= static_cast<uint64_t>(r) << (32 * (i % 2));
        any = any || r;
    }
    if (!any) out[0] = 1;
    return out;
}

std::vector<int> gen_sizes(uint32_t total_len) {
    int k = std::max(1, static_cast<int>((static_cast<uint64_t>(total_len) + V_BLOCK - 1) / V_BLOCK));
    int n = (k + V_GEN - 1) / V_GEN;
    std::vector<int> out(n);
    for (int g = 0; g < n; g++) out[g] = k / n + (g < k % n ? 1 : 0);
    return out;
}

namespace {
class FountainDecoder {
public:
    explicit FountainDecoder(uint32_t total) : total_(total), sizes_(gen_sizes(total)) {
        for (int kg : sizes_) {
            pivots_.emplace_back(kg);
            has_.emplace_back(kg, 0);
            need_ += kg;
        }
    }
    void add(int gen, uint32_t pid, const uint8_t* payload) {
        if (gen < 0 || gen >= static_cast<int>(sizes_.size())) return;
        if (!seen_.insert({gen, pid}).second) return;
        int kg = sizes_[gen];
        Row row{};
        std::vector<uint64_t> mask = packet_mask(gen, pid, kg);
        std::copy(mask.begin(), mask.end(), row.begin());
        std::memcpy(row.data() + MASK_WORDS, payload, V_BLOCK);
        for (;;) {
            int bit = lowest_bit(row);
            if (bit < 0) return;                           // nothing new in this packet
            if (!has_[gen][bit]) {
                pivots_[gen][bit] = row;
                has_[gen][bit] = 1;
                have_++;
                return;
            }
            const Row& p = pivots_[gen][bit];
            for (int w = 0; w < ROW_WORDS; w++) row[w] ^= p[w];
        }
    }
    bool done() const { return have_ == need_; }
    long have() const { return have_; }
    long need() const { return need_; }
    std::vector<uint8_t> data() {
        std::vector<uint8_t> out;
        for (size_t g = 0; g < sizes_.size(); g++) {
            int kg = sizes_[g];
            auto& piv = pivots_[g];
            for (int bit = kg - 1; bit >= 0; bit--) {      // back-substitute, highest first
                Row row = piv[bit];
                Row rest = row;
                rest[bit / 64] &= ~(1ull << (bit % 64));
                for (int w = 0; w < MASK_WORDS; w++) {
                    uint64_t bits = rest[w];
                    while (bits) {
                        int other = w * 64 + __builtin_ctzll(bits);
                        bits &= bits - 1;
                        for (int i = 0; i < ROW_WORDS; i++) row[i] ^= piv[other][i];
                    }
                }
                piv[bit] = row;
            }
            for (int i = 0; i < kg; i++) {
                const uint8_t* p = reinterpret_cast<const uint8_t*>(piv[i].data() + MASK_WORDS);
                out.insert(out.end(), p, p + V_BLOCK);
            }
        }
        out.resize(total_);
        return out;
    }
private:
    uint32_t total_;
    std::vector<int> sizes_;
    std::vector<std::vector<Row>> pivots_;
    std::vector<std::vector<char>> has_;
    std::set<std::pair<int, uint32_t>> seen_;
    long have_ = 0, need_ = 0;
};

uint32_t be32(const uint8_t* p) { return (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | p[3]; }
uint16_t be16(const uint8_t* p) { return static_cast<uint16_t>((p[0] << 8) | p[1]); }

double median(std::vector<double> v) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

// ===================================================================== video
const int FRAME = 8, GAPC = 1, EDGE = FRAME + GAPC, MARK = 6, MARK_AT = 1, RECT = 5;
const int V_MAGIC = 0xB1, V_HDR = 19;

struct Layout {
    int w, rows, colors, bits, band_rows, bands, inner_rows, inner_cols;
    Layout(int width, int rows_, int colors_) : w(width), rows(rows_), colors(colors_) {
        bits = colors == 2 ? 1 : colors == 4 ? 2 : 3;
        band_rows = 255 * 8 / (w * bits);
        bands = rows / band_rows;
        inner_rows = rows + 2 + 2 * EDGE;
        inner_cols = w + 2 * EDGE;
    }
    bool same_shape(const Layout& o) const { return inner_rows == o.inner_rows && inner_cols == o.inner_cols; }
};

const std::vector<Layout>& all_layouts() {
    static const std::vector<Layout> v{Layout(170, 84, 4), Layout(170, 84, 8), Layout(170, 84, 2),
                                       Layout(85, 48, 4),  Layout(85, 48, 8),  Layout(85, 48, 2)};
    return v;
}

using Quad = std::array<cv::Point2d, 4>;

// Lens model: a point seen at distance r from the image centre really lies
// at r * (1 + k r^2), with r measured in half-diagonals.
cv::Point2d undistort(cv::Point2d p, double k, cv::Size sz) {
    cv::Point2d c(sz.width / 2.0, sz.height / 2.0), d = p - c;
    double r2 = d.dot(d) / c.dot(c);
    return c + d * (1 + k * r2);
}

cv::Point2d distort(cv::Point2d p, double k, cv::Size sz) {
    cv::Point2d c(sz.width / 2.0, sz.height / 2.0), d = p - c, out = d;
    for (int i = 0; i < 6; i++) out = d * (1.0 / (1 + k * out.dot(out) / c.dot(c)));
    return c + out;
}

double bend(const std::vector<std::vector<cv::Point2d>>& sides, double k, cv::Size sz) {
    double total = 0;
    for (const auto& side : sides) {
        double mx = 0, my = 0;
        std::vector<cv::Point2d> p(side.size());
        for (size_t i = 0; i < side.size(); i++) {
            p[i] = undistort(side[i], k, sz);
            mx += p[i].x;
            my += p[i].y;
        }
        mx /= p.size();
        my /= p.size();
        double a = 0, b = 0, c = 0;
        for (const auto& q : p) {
            a += (q.x - mx) * (q.x - mx);
            c += (q.y - my) * (q.y - my);
            b += (q.x - mx) * (q.y - my);
        }
        a /= p.size(); b /= p.size(); c /= p.size();
        total += ((a + c) / 2 - std::sqrt((a - c) * (a - c) / 4 + b * b)) / (a + c);
    }
    return total;
}

bool corners_of(const std::vector<std::vector<cv::Point2d>>& sides, double k, cv::Size sz, Quad& out) {
    cv::Vec4f lines[4];
    for (int i = 0; i < 4; i++) {
        std::vector<cv::Point2f> p;
        for (const auto& q : sides[i]) {
            cv::Point2d u = undistort(q, k, sz);
            p.emplace_back(static_cast<float>(u.x), static_cast<float>(u.y));
        }
        cv::fitLine(p, lines[i], cv::DIST_L2, 0, 0.01, 0.01);
    }
    Quad p;
    for (int i = 0; i < 4; i++) {
        const cv::Vec4f& l1 = lines[(i + 3) % 4];
        const cv::Vec4f& l2 = lines[i];
        double det = double(l1[0]) * l2[1] - double(l1[1]) * l2[0];
        if (std::abs(det) < 1e-6) return false;
        double t = ((double(l2[2]) - l1[2]) * l2[1] - (double(l2[3]) - l1[3]) * l2[0]) / det;
        p[i] = cv::Point2d(l1[2] + t * l1[0], l1[3] + t * l1[1]);
    }
    // Clockwise as seen, starting from the corner nearest the image's
    // top-left. The markers say later which corner is really which.
    double area2 = 0;
    for (int i = 0; i < 4; i++) area2 += p[i].x * p[(i + 1) % 4].y - p[i].y * p[(i + 1) % 4].x;
    if (area2 < 0) std::reverse(p.begin(), p.end());
    int first = 0;
    for (int i = 1; i < 4; i++)
        if (p[i].x + p[i].y < p[first].x + p[first].y) first = i;
    for (int i = 0; i < 4; i++) out[i] = p[(i + first) % 4];
    return true;
}

struct Found {
    Quad quad;
    double k;
};

std::vector<Found> find_quads(const cv::Mat& img, const cv::Rect* roi) {
    cv::Point2d off(0, 0);
    cv::Mat part = img;
    if (roi) {
        off = cv::Point2d(roi->x, roi->y);
        part = img(*roi);
    }
    cv::Mat gray, bw;
    cv::cvtColor(part, gray, cv::COLOR_BGR2GRAY);
    cv::GaussianBlur(gray, gray, cv::Size(5, 5), 0);
    cv::threshold(gray, bw, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(bw, contours, cv::RETR_LIST, cv::CHAIN_APPROX_NONE);
    double min_area = 0.01 * part.rows * part.cols;
    struct Cand {
        double area, k;
        std::vector<std::vector<cv::Point2d>> sides;
        cv::Point2d centre;
    };
    std::vector<Cand> found;
    for (const auto& c : contours) {
        if (c.size() < 200) continue;
        double area = cv::contourArea(c);
        if (area < min_area) continue;
        size_t n = c.size();
        std::vector<cv::Point2d> pts(n);
        cv::Point2d centre(0, 0);
        for (size_t i = 0; i < n; i++) {
            pts[i] = cv::Point2d(c[i].x, c[i].y) + off;
            centre += pts[i];
        }
        centre *= 1.0 / n;
        // Corners: the outline's extreme points along the two diagonals,
        // after turning the outline square-on so this works at any rotation.
        cv::RotatedRect rr = cv::minAreaRect(c);
        double ang = rr.angle * CV_PI / 180.0, ca = std::cos(ang), sa = std::sin(ang);
        cv::Point2d rc = cv::Point2d(rr.center.x, rr.center.y) + off;
        size_t i_smin = 0, i_smax = 0, i_dmin = 0, i_dmax = 0;
        double smin = 1e300, smax = -1e300, dmin = 1e300, dmax = -1e300;
        for (size_t i = 0; i < n; i++) {
            cv::Point2d q = pts[i] - rc;
            double lx = q.x * ca + q.y * sa, ly = -q.x * sa + q.y * ca;
            double s = lx + ly, d = lx - ly;
            if (s < smin) { smin = s; i_smin = i; }
            if (s > smax) { smax = s; i_smax = i; }
            if (d < dmin) { dmin = d; i_dmin = i; }
            if (d > dmax) { dmax = d; i_dmax = i; }
        }
        std::set<size_t> uniq{i_smin, i_dmax, i_smax, i_dmin};
        if (uniq.size() < 4) continue;
        std::vector<size_t> at(uniq.begin(), uniq.end());
        double rough = 0;
        for (int i = 0; i < 4; i++) {
            const cv::Point2d &a = pts[at[i]], &b = pts[at[(i + 1) % 4]];
            rough += a.x * b.y - a.y * b.x;
        }
        rough = 0.5 * std::abs(rough);
        if (std::abs(rough - area) > 0.2 * area) continue;       // not four-sided
        std::vector<std::vector<cv::Point2d>> sides;
        bool ok = true;
        for (int i = 0; i < 4 && ok; i++) {
            size_t a = at[i], b = at[(i + 1) % 4];
            size_t len = (b + n - a) % n;
            if (len < 16) { ok = false; break; }
            double lo = static_cast<double>(len / 8), hi = static_cast<double>(len - len / 8);
            std::vector<cv::Point2d> side(80);
            for (int j = 0; j < 80; j++) side[j] = pts[(a + static_cast<size_t>(lo + (hi - lo) * j / 79.0)) % n];
            sides.push_back(std::move(side));
        }
        if (!ok) continue;
        // A lens bows straight edges. Find the lens factor that makes all
        // four sides straightest.
        double best = 1e300, k = 0;
        for (int i = 0; i <= 80; i++) {
            double kk = -0.4 + 0.01 * i, v = bend(sides, kk, img.size());
            if (v < best) { best = v; k = kk; }
        }
        double k0 = k;
        best = 1e300;
        for (int i = 0; i <= 40; i++) {
            double kk = k0 - 0.01 + 0.0005 * i, v = bend(sides, kk, img.size());
            if (v < best) { best = v; k = kk; }
        }
        found.push_back({area, k, std::move(sides), centre});
    }
    std::stable_sort(found.begin(), found.end(), [](const Cand& a, const Cand& b) { return a.area > b.area; });
    // Our white frame gives two outlines, its outer and its inner edge.
    // Uneven brightness nudges the measured lens factor in opposite
    // directions for the two; their average is more accurate than either.
    std::vector<char> inner(found.size(), 0);
    for (size_t i = 0; i < found.size(); i++)
        for (size_t j = i + 1; j < found.size(); j++) {
            cv::Point2d dc = found[i].centre - found[j].centre;
            if (!inner[j] && found[j].area > 0.45 * found[i].area && found[j].area < 0.98 * found[i].area &&
                std::sqrt(dc.dot(dc)) < 0.05 * std::sqrt(found[i].area)) {
                found[i].k = (found[i].k + found[j].k) / 2;
                inner[j] = 1;
                break;
            }
        }
    std::vector<Found> out;
    for (size_t i = 0; i < found.size() && out.size() < 4; i++) {
        if (inner[i]) continue;
        Found f;
        f.k = found[i].k;
        if (corners_of(found[i].sides, f.k, img.size(), f.quad)) out.push_back(f);
    }
    return out;
}

using Marks = std::map<int, std::array<cv::Point2d, 4>>;

Marks find_markers(const cv::Mat& img, const cv::Rect* roi) {
    static cv::aruco::ArucoDetector* detector = nullptr;
    if (!detector) {
        cv::aruco::DetectorParameters p;
        p.cornerRefinementMethod = cv::aruco::CORNER_REFINE_SUBPIX;
        p.perspectiveRemoveIgnoredMarginPerCell = 0.25;    // read each square near its middle
        detector = new cv::aruco::ArucoDetector(cv::aruco::getPredefinedDictionary(cv::aruco::DICT_4X4_50), p);
    }
    cv::Point2d off(0, 0);
    cv::Mat part = img;
    if (roi) {
        off = cv::Point2d(roi->x, roi->y);
        part = img(*roi);
    }
    cv::Mat gray;
    cv::cvtColor(part, gray, cv::COLOR_BGR2GRAY);
    double scale = 1.0;
    if (gray.cols > 2560) {                                // plenty of detail; save time
        scale = 2560.0 / gray.cols;
        cv::resize(gray, gray, cv::Size(), scale, scale, cv::INTER_AREA);
    } else if (gray.cols <= 1280) {                        // markers may be a few pixels per square
        scale = 2.0;
        cv::resize(gray, gray, cv::Size(), scale, scale, cv::INTER_CUBIC);
    }
    std::vector<std::vector<cv::Point2f>> corners;
    std::vector<int> ids;
    detector->detectMarkers(gray, corners, ids);
    Marks out;
    for (size_t i = 0; i < ids.size(); i++) {
        if (ids[i] < 0 || ids[i] > 3 || out.count(ids[i])) continue;
        std::array<cv::Point2d, 4> c;
        for (int j = 0; j < 4; j++) c[j] = cv::Point2d(corners[i][j].x / scale, corners[i][j].y / scale) + off;
        out[ids[i]] = c;
    }
    return out;
}

// How many corners the outline's order is rotated from the frame's own,
// judged by which marker sits at which corner; -1 if none do.
int marker_turn(const Quad& quad, double k, const Marks& marks, cv::Size sz) {
    cv::Point2d diag = quad[2] - quad[0];
    double reach = 0.2 * std::sqrt(diag.dot(diag));
    int votes[4] = {0, 0, 0, 0}, any = 0;
    for (const auto& m : marks) {
        cv::Point2d centre = (m.second[0] + m.second[1] + m.second[2] + m.second[3]) * 0.25;
        centre = undistort(centre, k, sz);
        int best = 0;
        double bd = 1e300;
        for (int j = 0; j < 4; j++) {
            cv::Point2d d = quad[j] - centre;
            double dist = std::sqrt(d.dot(d));
            if (dist < bd) { bd = dist; best = j; }
        }
        if (bd < reach) {
            votes[((best - m.first) % 4 + 4) % 4]++;
            any++;
        }
    }
    if (!any) return -1;
    int turn = 0;
    for (int i = 1; i < 4; i++)
        if (votes[i] > votes[turn]) turn = i;
    return turn;
}

Quad quad_from_markers(const Marks& marks, int rows, int cols) {
    std::vector<cv::Point2d> src, dst;
    for (const auto& m : marks) {
        int i = m.first;
        double x0 = (i == 0 || i == 3) ? MARK_AT : cols - MARK_AT - MARK;
        double y0 = (i == 0 || i == 1) ? MARK_AT : rows - MARK_AT - MARK;
        src.emplace_back(x0, y0);
        src.emplace_back(x0 + MARK, y0);
        src.emplace_back(x0 + MARK, y0 + MARK);
        src.emplace_back(x0, y0 + MARK);
        for (int j = 0; j < 4; j++) dst.push_back(m.second[j]);
    }
    cv::Mat h = cv::findHomography(src, dst);
    std::vector<cv::Point2d> box{{0, 0}, {double(cols), 0}, {double(cols), double(rows)}, {0, double(rows)}}, res;
    cv::perspectiveTransform(box, res, h);
    return Quad{res[0], res[1], res[2], res[3]};
}

// Straighten the framed area: one average colour per cell (CV_64FC3,
// rows x cols), or an empty matrix if it does not look like our frame.
cv::Mat read_cells(const cv::Mat& img, const Quad& quad, double k, const Layout& lay) {
    int rows = lay.inner_rows, cols = lay.inner_cols, w = cols * RECT, h = rows * RECT;
    cv::Point2f dst[4] = {{-0.5f, -0.5f}, {w - 0.5f, -0.5f}, {w - 0.5f, h - 0.5f}, {-0.5f, h - 0.5f}};
    cv::Point2f src[4];
    for (int i = 0; i < 4; i++) src[i] = cv::Point2f(static_cast<float>(quad[i].x), static_cast<float>(quad[i].y));
    cv::Mat back = cv::getPerspectiveTransform(dst, src);
    std::vector<cv::Point2f> grid(static_cast<size_t>(w) * h), where;
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) grid[static_cast<size_t>(y) * w + x] = cv::Point2f(float(x), float(y));
    cv::perspectiveTransform(grid, where, back);
    cv::Mat mapx(h, w, CV_32F), mapy(h, w, CV_32F);
    bool lens = std::abs(k) > 1e-4;
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            cv::Point2d p(where[static_cast<size_t>(y) * w + x]);
            if (lens) p = distort(p, k, img.size());
            mapx.at<float>(y, x) = static_cast<float>(p.x);
            mapy.at<float>(y, x) = static_cast<float>(p.y);
        }
    cv::Mat warp;
    cv::remap(img, warp, mapx, mapy, cv::INTER_LINEAR);
    cv::Mat cells(rows, cols, CV_64FC3);
    std::vector<double> ring, gap;
    for (int r = 0; r < rows; r++)
        for (int c = 0; c < cols; c++) {
            double sum[3] = {0, 0, 0};
            for (int y = 1; y < 4; y++)
                for (int x = 1; x < 4; x++) {
                    const cv::Vec3b& px = warp.at<cv::Vec3b>(r * RECT + y, c * RECT + x);
                    sum[0] += px[0]; sum[1] += px[1]; sum[2] += px[2];
                }
            cells.at<cv::Vec3d>(r, c) = cv::Vec3d(sum[0] / 9, sum[1] / 9, sum[2] / 9);
            double lum = (sum[0] + sum[1] + sum[2]) / 27;
            int edge = std::min(std::min(r, rows - 1 - r), std::min(c, cols - 1 - c));
            if (edge < FRAME) ring.push_back(lum);
            else if (edge < EDGE) gap.push_back(lum);
        }
    double white = median(ring), black = median(gap);
    if (white < 50 || black > 0.7 * white) return cv::Mat();
    return cells;
}

// Cell colours -> the bands' received codewords, 255 bytes each.
std::vector<std::array<uint8_t, 255>> classify(const cv::Mat& cells, const Layout& lay) {
    int w = lay.w, rows = lay.rows;
    std::vector<cv::Vec3d> pal(lay.colors);
    for (int c = 0; c < lay.colors; c++) {
        std::vector<double> ch[3];
        for (int x = c; x < w; x += lay.colors)
            for (int r : {EDGE, EDGE + rows + 1}) {
                const cv::Vec3d& v = cells.at<cv::Vec3d>(r, EDGE + x);
                for (int i = 0; i < 3; i++) ch[i].push_back(v[i]);
            }
        pal[c] = cv::Vec3d(median(ch[0]), median(ch[1]), median(ch[2]));
    }
    std::vector<std::array<uint8_t, 255>> out(lay.bands);
    for (int b = 0; b < lay.bands; b++) {
        out[b].fill(0);
        int bit = 0;
        for (int r = 0; r < lay.band_rows; r++)
            for (int x = 0; x < w; x++) {
                const cv::Vec3d& v = cells.at<cv::Vec3d>(EDGE + 1 + b * lay.band_rows + r, EDGE + x);
                int best = 0;
                double bd = 1e300;
                for (int c = 0; c < lay.colors; c++) {
                    cv::Vec3d d = v - pal[c];
                    double dist = d.dot(d);
                    if (dist < bd) { bd = dist; best = c; }
                }
                for (int i = lay.bits - 1; i >= 0; i--, bit++)
                    if ((best >> i) & 1) out[b][bit / 8] |= static_cast<uint8_t>(0x80 >> (bit % 8));
            }
    }
    return out;
}

struct Packet {
    std::array<uint8_t, 8> digest;
    uint32_t total, pid;
    int gen, fixed;
    const uint8_t* payload;
};

bool parse_packet(std::array<uint8_t, 255>& cw, Packet& out) {
    static const RS rs(32);
    const int k = rs.k();
    out.fixed = 0;
    if (crc32(cw.data(), k - 4) != be32(cw.data() + k - 4)) {
        int fixed = rs.decode(cw.data());
        if (fixed < 0 || crc32(cw.data(), k - 4) != be32(cw.data() + k - 4)) return false;
        out.fixed = fixed;
    }
    if (cw[0] != V_MAGIC) return false;
    std::memcpy(out.digest.data(), cw.data() + 1, 8);
    out.total = be32(cw.data() + 9);
    out.gen = be16(cw.data() + 13);
    out.pid = be32(cw.data() + 15);
    out.payload = cw.data() + V_HDR;
    return true;
}
}  // namespace

struct VideoReceiver::Impl {
    std::map<std::pair<std::array<uint8_t, 8>, uint32_t>, std::unique_ptr<FountainDecoder>> sessions;
    std::vector<uint8_t> result;
    bool done = false, failed = false;
    const Layout* layout = nullptr;   // the layout that last worked
    bool has_quad = false, framed = false, has_roi = false;
    Quad quad;                        // where the frame was last seen (as it appears, lens curve included)
    cv::Rect roi;                     // the part of the image being tracked
    int turn = -1;                    // how the frame is rotated in view, once the markers have said
    int misses = 0, lost = 0;
    int last_good = 0, last_bands = 0;
    long fixed = 0;

    void set_quad(const Quad& q, double k, cv::Size sz) {
        for (int i = 0; i < 4; i++) quad[i] = distort(q[i], k, sz);
        has_quad = true;
    }

    void accept(const Packet& p) {
        if (done || failed) return;
        auto key = std::make_pair(p.digest, p.total);
        auto it = sessions.find(key);
        if (it == sessions.end()) it = sessions.emplace(key, std::make_unique<FountainDecoder>(p.total)).first;
        FountainDecoder& dec = *it->second;
        dec.add(p.gen, p.pid, p.payload);
        fixed += p.fixed;
        if (dec.done()) {
            std::vector<uint8_t> data = dec.data();
            auto h = sha256(data.data(), data.size());
            if (std::memcmp(h.data(), p.digest.data(), 8) != 0) {
                failed = true;
                return;
            }
            result.swap(data);
            done = true;
        }
    }

    // marks: corner markers seen (may be empty); looked=false if not looked for.
    int attempt(const cv::Mat& img, const Marks& marks, bool looked) {
        std::vector<const Layout*> layouts;
        if (layout) layouts.push_back(layout);
        else for (const Layout& l : all_layouts()) layouts.push_back(&l);
        struct Candidate {
            Quad quad;
            double k;
            int turn;                 // -1: not from the outline
            const Layout* only;       // restrict to this layout's shape, or null
        };
        std::vector<Candidate> cands;
        for (const Found& f : find_quads(img, has_roi ? &roi : nullptr)) {
            int t;
            if (!looked) t = turn;
            else if (!marks.empty()) {
                t = marker_turn(f.quad, f.k, marks, img.size());
                if (t < 0) continue;  // some other bright rectangle
            } else t = 0;             // too small or blurred for markers: assume upright
            Candidate c{f.quad, f.k, t, nullptr};
            for (int i = 0; i < 4; i++) c.quad[i] = f.quad[(i + t) % 4];
            cands.push_back(c);
        }
        if (looked && marks.size() == 4) {
            // The outline can fail (uneven light, an edge out of view) while
            // the markers are still readable; they locate the frame too.
            std::vector<const Layout*> shapes;
            for (const Layout* l : layouts) {
                bool dup = false;
                for (const Layout* s : shapes) dup = dup || s->same_shape(*l);
                if (!dup) shapes.push_back(l);
            }
            for (const Layout* s : shapes)
                cands.push_back({quad_from_markers(marks, s->inner_rows, s->inner_cols), 0.0, -1, s});
        }
        for (const Candidate& c : cands) {
            if (!has_quad && !c.only) set_quad(c.quad, c.k, img.size());   // amber unless confirmed below
            std::vector<std::pair<const Layout*, cv::Mat>> by_shape;
            for (const Layout* lay : layouts) {
                if (c.only && !lay->same_shape(*c.only)) continue;
                const cv::Mat* cells = nullptr;
                for (auto& s : by_shape)
                    if (s.first->same_shape(*lay)) cells = &s.second;
                if (!cells) {
                    by_shape.emplace_back(lay, read_cells(img, c.quad, c.k, *lay));
                    cells = &by_shape.back().second;
                }
                if (cells->empty()) continue;
                set_quad(c.quad, c.k, img.size());
                framed = true;
                int good = 0;
                for (auto& cw : classify(*cells, *lay)) {
                    Packet p;
                    if (!parse_packet(cw, p)) continue;
                    good++;
                    accept(p);
                }
                if (good) {
                    layout = lay;
                    misses = 0;
                    if (c.turn >= 0) turn = c.turn;
                    last_good = good;
                    last_bands = lay->bands;
                    return good;
                }
            }
        }
        misses++;
        if (misses > 30) layout = nullptr;   // sender may have restarted with other settings
        return 0;
    }

    void look(const cv::Mat& img) {
        // While following a frame whose rotation is known, the outline alone
        // is enough and quicker; look for the markers only if that fails.
        bool following = has_roi && turn >= 0;
        if (following && attempt(img, Marks(), false)) return;
        attempt(img, find_markers(img, has_roi ? &roi : nullptr), true);
    }
};

VideoReceiver::VideoReceiver() : d_(new Impl) {}
VideoReceiver::~VideoReceiver() = default;
bool VideoReceiver::done() const { return d_->done; }
const std::vector<uint8_t>& VideoReceiver::result() const { return d_->result; }
long VideoReceiver::bytes_fixed() const { return d_->fixed; }

VideoStatus VideoReceiver::feed(const cv::Mat& img) {
    Impl& d = *d_;
    d.has_quad = d.framed = false;
    d.last_good = 0;
    d.last_bands = d.layout ? d.layout->bands : 0;
    if (!d.done && !d.failed) d.look(img);
    if (d.framed) {
        // Track it: next time search only around where the frame is.
        double x0 = 1e300, y0 = 1e300, x1 = -1e300, y1 = -1e300;
        for (const auto& p : d.quad) {
            x0 = std::min(x0, p.x); y0 = std::min(y0, p.y);
            x1 = std::max(x1, p.x); y1 = std::max(y1, p.y);
        }
        double mx = 0.12 * (x1 - x0), my = 0.12 * (y1 - y0);
        int ax = std::max(0, static_cast<int>(x0 - mx)), ay = std::max(0, static_cast<int>(y0 - my));
        int bx = std::min(img.cols, static_cast<int>(x1 + mx)), by = std::min(img.rows, static_cast<int>(y1 + my));
        if (bx > ax && by > ay) {
            d.roi = cv::Rect(ax, ay, bx - ax, by - ay);
            d.has_roi = true;
        }
        d.lost = 0;
    } else if (++d.lost > 5) {        // moved away: look at the whole view again
        d.has_roi = false;
        d.turn = -1;
    }
    VideoStatus s;
    s.seen = d.has_quad;
    s.framed = d.framed;
    if (d.has_quad)
        for (int i = 0; i < 4; i++) {
            s.quad[2 * i] = static_cast<float>(d.quad[i].x);
            s.quad[2 * i + 1] = static_cast<float>(d.quad[i].y);
        }
    s.tracking = d.has_roi;
    if (d.has_roi) {
        s.roi[0] = d.roi.x; s.roi[1] = d.roi.y;
        s.roi[2] = d.roi.x + d.roi.width; s.roi[3] = d.roi.y + d.roi.height;
    }
    s.good = d.last_good;
    s.bands = d.last_bands;
    for (const auto& kv : d.sessions)
        if (kv.second->have() >= s.have) {
            s.have = kv.second->have();
            s.need = kv.second->need();
        }
    if (d.layout) {
        s.cells_w = d.layout->w;
        s.cells_h = d.layout->rows;
        s.colors = d.layout->colors;
    }
    s.done = d.done;
    s.failed = d.failed;
    return s;
}

// ===================================================================== audio
namespace {
const int FS = 48000, NFFT = 4096, CP = 1024, NC = 512, K0 = 86, NSYM = 4;
const int CHIRP = 2048, GAP = 512, TAIL = 256, BACKOFF = 64, SYM = NFFT + CP;
const int FRAME_LEN = CHIRP + GAP + (NSYM + 1) * SYM + TAIL;
const double THRESH = 0.2;
const int RS_K = 159, A_HDR = 19;
const int MAGIC = 0xA7, MAGIC_ROBUST = 0xA8;
const int QMAP[4] = {0, 1, 3, 2};                          // Gray: dibit <-> quarter turns
using cplx = std::complex<double>;

std::vector<double> make_chirp() {
    std::vector<double> c(CHIRP);
    double f0 = double(K0) * FS / NFFT, f1 = double(K0 + NC) * FS / NFFT;
    const int edge = 96;
    for (int n = 0; n < CHIRP; n++) {
        double t = double(n) / FS;
        double win = 1.0;
        if (n < edge) win = 0.5 - 0.5 * std::cos(2 * CV_PI * n / (2 * edge - 1));
        else if (n >= CHIRP - edge) win = 0.5 - 0.5 * std::cos(2 * CV_PI * (n - (CHIRP - edge) + edge) / (2 * edge - 1));
        c[n] = 0.5 * win * std::sin(2 * CV_PI * (f0 * t + (f1 - f0) * t * t / (2.0 * CHIRP / FS)));
    }
    return c;
}

struct AudioFrame {
    std::array<uint8_t, 8> digest;
    bool robust;
    uint32_t seq, total;
    std::vector<uint8_t> payload;
    int fixed;
};

// One frame's bytes off air: 2 interleaved codewords, or 1 if robust.
bool parse_block(const std::vector<uint8_t>& block, AudioFrame& out) {
    static const RS rs(96);
    int ncw = static_cast<int>(block.size()) / 256;
    bool robust = ncw == 1;
    std::vector<uint8_t> body;
    int fixed = 0;
    for (int i = 0; i < ncw; i++) {
        uint8_t cw[255];
        for (int j = 0; j < 255; j++) cw[j] = block[i + j * ncw];
        int f = rs.decode(cw);
        if (f < 0) return false;
        fixed += f;
        body.insert(body.end(), cw, cw + RS_K);
    }
    size_t n = body.size();
    if (crc32(body.data(), n - 4) != be32(body.data() + n - 4)) return false;
    int payload_size = ncw * RS_K - A_HDR - 4;
    uint32_t seq = be32(body.data() + 9), total = be32(body.data() + 13);
    int length = be16(body.data() + 17);
    if (body[0] != (robust ? MAGIC_ROBUST : MAGIC) || length > payload_size || seq >= total) return false;
    std::memcpy(out.digest.data(), body.data() + 1, 8);
    out.robust = robust;
    out.seq = seq;
    out.total = total;
    out.payload.assign(body.begin() + A_HDR, body.begin() + A_HDR + length);
    out.fixed = fixed;
    return true;
}

// Symbol-to-symbol phase steps (data symbol, carrier) -> bytes.
std::vector<uint8_t> decide(const std::vector<cplx>& diff, int carriers) {
    std::vector<uint8_t> out(NSYM * carriers * 2 / 8, 0);
    for (int i = 0; i < NSYM * carriers; i++) {
        int turns = static_cast<int>(std::nearbyint(std::arg(diff[i]) / (CV_PI / 2)));
        int dibit = QMAP[((turns % 4) + 4) % 4];
        if (dibit & 2) out[(2 * i) / 8] |= static_cast<uint8_t>(0x80 >> ((2 * i) % 8));
        if (dibit & 1) out[(2 * i + 1) / 8] |= static_cast<uint8_t>(0x80 >> ((2 * i + 1) % 8));
    }
    return out;
}
}  // namespace

struct AudioReceiver::Impl {
    std::vector<double> buf;
    std::vector<double> chirp = make_chirp();
    double chirp_e = 0;
    std::map<int, cv::Mat> chirp_spec;                     // by FFT size
    struct Session {
        uint32_t total;
        std::map<uint32_t, std::vector<uint8_t>> frames;
    };
    std::map<std::pair<std::array<uint8_t, 8>, bool>, Session> sessions;
    std::vector<uint8_t> result;
    bool done = false, failed_hash = false, last_robust = false;
    long fixed = 0, failed = 0;
    double level = 0;

    Impl() {
        for (double v : chirp) chirp_e += v * v;
    }

    // Frame whose chirp starts at buf[p] -> NSYM x NC phase steps, with the
    // two sound cards' clock difference undone.
    std::vector<cplx> demodulate(size_t p) {
        size_t start = p + CHIRP + GAP + CP - BACKOFF;
        std::vector<cplx> spec((NSYM + 1) * NC);
        for (int s = 0; s <= NSYM; s++) {
            cv::Mat w(1, NFFT, CV_64F, buf.data() + start + static_cast<size_t>(s) * SYM), W;
            cv::dft(w, W, cv::DFT_COMPLEX_OUTPUT);
            for (int c = 0; c < NC; c++) {
                const cv::Vec2d& v = W.at<cv::Vec2d>(0, K0 + c);
                spec[s * NC + c] = cplx(v[0], v[1]);
            }
        }
        std::vector<cplx> diff(NSYM * NC), z(NC, cplx(0, 0));
        for (int s = 0; s < NSYM; s++)
            for (int c = 0; c < NC; c++) {
                cplx d = spec[(s + 1) * NC + c] * std::conj(spec[s * NC + c]);
                diff[s * NC + c] = d;
                double a = std::abs(d);
                z[c] += d * d * d * d / (a * a * a + 1e-30);     // 4th power strips the QPSK data
            }
        double best = -1e300, step = 0;
        for (int ppm = -400; ppm <= 400; ppm += 4) {            // try each plausible clock error
            double st = 2 * CV_PI * SYM / NFFT * ppm * 1e-6, score = 0;
            for (int c = 0; c < NC; c++) score += (std::polar(1.0, -4 * st * (K0 + c)) * z[c]).real();
            if (score > best) { best = score; step = st; }
        }
        for (int s = 0; s < NSYM; s++)
            for (int c = 0; c < NC; c++) diff[s * NC + c] *= std::polar(1.0, -step * (K0 + c));
        return diff;
    }

    bool decode_frame(size_t p, AudioFrame& out) {
        std::vector<cplx> diff = demodulate(p);
        if (parse_block(decide(diff, NC), out)) return true;
        // Robust frames: adding the two copies weights each by its strength.
        std::vector<cplx> half(NSYM * NC / 2);
        for (int s = 0; s < NSYM; s++)
            for (int c = 0; c < NC / 2; c++) half[s * NC / 2 + c] = diff[s * NC + c] + diff[s * NC + NC / 2 + c];
        return parse_block(decide(half, NC / 2), out);
    }

    void accept(const AudioFrame& f) {
        auto key = std::make_pair(f.digest, f.robust);
        auto it = sessions.find(key);
        if (it == sessions.end()) it = sessions.emplace(key, Session{f.total, {}}).first;
        Session& s = it->second;
        if (s.total != f.total) return;
        s.frames[f.seq] = f.payload;
        fixed += f.fixed;
        last_robust = f.robust;
        if (s.frames.size() == s.total) {
            std::vector<uint8_t> data;
            for (auto& kv : s.frames) data.insert(data.end(), kv.second.begin(), kv.second.end());
            auto h = sha256(data.data(), data.size());
            if (std::memcmp(h.data(), f.digest.data(), 8) != 0) {
                failed_hash = true;
                return;
            }
            result.swap(data);
            done = true;
        }
    }

    void process() {
        while (!done && !failed_hash) {
            if (buf.size() <= static_cast<size_t>(FRAME_LEN)) return;
            size_t n_search = buf.size() - FRAME_LEN;
            int size = 1;
            while (size < static_cast<int>(buf.size())) size <<= 1;
            cv::Mat& cs = chirp_spec[size];
            if (cs.empty()) {
                cv::Mat c = cv::Mat::zeros(1, size, CV_64F);
                std::memcpy(c.ptr<double>(0), chirp.data(), sizeof(double) * CHIRP);
                cv::dft(c, cs, cv::DFT_COMPLEX_OUTPUT);
            }
            cv::Mat x = cv::Mat::zeros(1, size, CV_64F), X, P, corr;
            std::memcpy(x.ptr<double>(0), buf.data(), sizeof(double) * buf.size());
            cv::dft(x, X, cv::DFT_COMPLEX_OUTPUT);
            cv::mulSpectrums(X, cs, P, 0, true);
            cv::dft(P, corr, cv::DFT_INVERSE | cv::DFT_SCALE | cv::DFT_REAL_OUTPUT);
            const double* cr = corr.ptr<double>(0);
            std::vector<double> cum(buf.size() + 1, 0.0);
            for (size_t i = 0; i < buf.size(); i++) cum[i + 1] = cum[i] + buf[i] * buf[i];
            auto metric = [&](size_t p) {
                return std::abs(cr[p]) / std::sqrt(chirp_e * (cum[p + CHIRP] - cum[p]) + 1e-12);
            };
            size_t p0 = n_search;
            for (size_t p = 0; p < n_search; p++)
                if (metric(p) > THRESH) { p0 = p; break; }
            if (p0 == n_search) {
                buf.erase(buf.begin(), buf.begin() + n_search);
                return;
            }
            if (p0 + CP > n_search) {                      // peak may not be in view yet
                buf.erase(buf.begin(), buf.begin() + p0);
                return;
            }
            size_t p = p0;
            double bm = -1;
            for (size_t q = p0; q < p0 + CP; q++) {
                double m = metric(q);
                if (m > bm) { bm = m; p = q; }
            }
            AudioFrame f;
            if (!decode_frame(p, f)) {
                failed++;
                buf.erase(buf.begin(), buf.begin() + p + 32);
                continue;
            }
            buf.erase(buf.begin(), buf.begin() + p + FRAME_LEN - TAIL / 2);
            accept(f);
        }
    }
};

AudioReceiver::AudioReceiver() : d_(new Impl) {}
AudioReceiver::~AudioReceiver() = default;
bool AudioReceiver::done() const { return d_->done; }
const std::vector<uint8_t>& AudioReceiver::result() const { return d_->result; }
long AudioReceiver::bytes_fixed() const { return d_->fixed; }

AudioStatus AudioReceiver::feed(const float* samples, size_t n) {
    Impl& d = *d_;
    double sum = 0;
    for (size_t i = 0; i < n; i++) {
        d.buf.push_back(samples[i]);
        sum += double(samples[i]) * samples[i];
    }
    if (n) d.level = std::sqrt(sum / n);
    d.process();
    AudioStatus s;
    for (const auto& kv : d.sessions)
        if (static_cast<long>(kv.second.frames.size()) >= s.have) {
            s.have = static_cast<long>(kv.second.frames.size());
            s.need = kv.second.total;
        }
    s.failed = d.failed;
    s.robust = d.last_robust;
    s.level = d.level;
    s.done = d.done;
    s.failed_hash = d.failed_hash;
    return s;
}

}  // namespace modem

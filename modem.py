#!/usr/bin/env python3
"""Air-gap modem: bytes -> sound or pictures -> the same bytes.

Sound, speaker to microphone (~0.5 kB/s):

    System 1 (start first):  python modem.py --decode > out.tgz
    System 2:                tar czf - dir | python modem.py --encode

Pictures, screen to camera (tens of kB/s), add --video to both:

    System 1:  python modem.py --decode --video > out.tgz
    System 2:  tar czf - dir | python modem.py --encode --video

The video decoder opens a window showing what the camera sees, with the
sender's frame outlined and a line of advice, to help aim it. It looks for
the screen at 1280x720; once found it follows just that part of the view,
and if the screen is small or hard to read there it reopens the camera at
--zoom-res (1920x1080 unless told otherwise) for more detail.

Either way nothing is written to stdout until the whole stream has
arrived and its SHA-256 matches. Video is described where its code starts,
further down; the rest of this text is about sound.

Signal: 48 kHz mono. Data goes out in self-contained frames of ~0.59 s:

    chirp (sync) | gap | reference symbol | 4 OFDM data symbols | gap

Each OFDM symbol has 512 carriers between 1 and 7 kHz, differential QPSK
from one symbol to the next, and a 21 ms cyclic prefix against echo.
A frame carries two interleaved Reed-Solomon(255,159) codewords, so up to
48 wrong bytes per codeword are repaired, and a CRC-32 over the frame
rejects anything that was not repaired exactly. Net rate is ~500 bytes/s.

--robust on the encoder sends every bit on two carriers 3 kHz apart and
one codeword per frame: ~230 bytes/s, but it survives strong echo and
noise as loud as the signal. The decoder recognises either kind by itself.

Sound is one-way, so the decoder cannot ask for a resend. Every frame
carries its sequence number, the frame count and a SHA-256 prefix of the
whole stream: the decoder collects frames in any order, keeps listening
until it has all of them, verifies the hash, and only then writes stdout.
A frame that was missed is filled in by --repeat N on the encoder, or by
simply running the same --encode again while the decoder is still waiting.

Needs numpy. Audio I/O uses the sounddevice package when installed,
otherwise ALSA's aplay/arecord. --wav FILE swaps the sound card for a file.
--video also needs opencv-python.
"""
import argparse
import hashlib
import os
import queue
import random
import shutil
import struct
import subprocess
import sys
import time
import wave
import zlib

import numpy as np

# ---------------------------------------------------------------- parameters
FS = 48000            # sample rate
NFFT = 4096           # OFDM symbol body: 85.3 ms, 11.7 Hz carrier spacing
CP = 1024             # cyclic prefix: 21.3 ms of echo tolerance
NC = 512              # carriers
K0 = 86               # first carrier bin: 1008 Hz (last is 6996 Hz)
NSYM = 4              # data symbols per frame
CHIRP = 2048          # sync chirp length
GAP = 512             # silence after the chirp, lets its echo die down
TAIL = 256            # silence after the frame
BACKOFF = 64          # start FFT windows this early, inside the prefix
SYM = NFFT + CP
FRAME_LEN = CHIRP + GAP + (NSYM + 1) * SYM + TAIL
THRESH = 0.2          # normalised chirp correlation that counts as a hit

RS_N, RS_K = 255, 159
RS_T2 = RS_N - RS_K   # 96 parity bytes -> corrects 48 byte errors
MAGIC, MAGIC_ROBUST = 0xA7, 0xA8
HDR = struct.Struct(">B8sIIH")          # magic, digest, seq, total, length

QMAP = np.array([0, 1, 3, 2])           # Gray: dibit <-> quarter turns
REF_PHASE = np.random.default_rng(1).uniform(0, 2 * np.pi, NC)


def _make_chirp():
    t = np.arange(CHIRP) / FS
    f0, f1 = K0 * FS / NFFT, (K0 + NC) * FS / NFFT
    c = np.sin(2 * np.pi * (f0 * t + (f1 - f0) * t * t / (2 * CHIRP / FS)))
    edge = 96
    win = np.ones(CHIRP)
    win[:edge] = np.hanning(2 * edge)[:edge]
    win[-edge:] = np.hanning(2 * edge)[edge:]
    return 0.5 * c * win


CHIRP_SIG = _make_chirp()
CHIRP_E = float(np.dot(CHIRP_SIG, CHIRP_SIG))

# ------------------------------------------------- Reed-Solomon over GF(256)
GF_EXP = np.zeros(512, dtype=np.int64)
GF_LOG = np.zeros(256, dtype=np.int64)
_x = 1
for _i in range(255):
    GF_EXP[_i] = _x
    GF_LOG[_x] = _i
    _x <<= 1
    if _x & 0x100:
        _x ^= 0x11D
GF_EXP[255:510] = GF_EXP[:255]
_EXP = GF_EXP.tolist()
_LOG = GF_LOG.tolist()


def _mul(a, b):
    return _EXP[_LOG[a] + _LOG[b]] if a and b else 0


def _div(a, b):
    return _EXP[(_LOG[a] - _LOG[b]) % 255] if a else 0


class RS:
    """Reed-Solomon(255, 255 - nsym): repairs up to nsym // 2 wrong bytes."""

    def __init__(self, nsym):
        self.nsym, self.k = nsym, RS_N - nsym
        g = [1]                               # generator, highest power first
        for i in range(nsym):
            nxt = g + [0]
            for j, c in enumerate(g):
                nxt[j + 1] ^= _mul(c, _EXP[i])
            g = nxt
        gen = np.array(g[1:])
        self._gen_log = GF_LOG[gen]
        self._gen_zero = gen == 0
        # _syn_pow[i, j]: exponent of alpha^i raised to byte j's position
        self._syn_pow = (np.arange(nsym)[:, None] * (RS_N - 1 - np.arange(RS_N))[None, :]) % 255

    def encode_many(self, msgs):
        """(n, k) message bytes -> (n, 255) systematic codewords."""
        msgs = np.asarray(msgs, dtype=np.int64)
        rem = np.zeros((msgs.shape[0], self.nsym), dtype=np.int64)
        for col in range(self.k):
            f = msgs[:, col] ^ rem[:, 0]
            rem[:, :-1] = rem[:, 1:]
            rem[:, -1] = 0
            nz = np.nonzero(f)[0]
            if nz.size:
                prod = GF_EXP[self._gen_log[None, :] + GF_LOG[f[nz]][:, None]]
                prod[:, self._gen_zero] = 0
                rem[nz] ^= prod
        return np.hstack([msgs, rem]).astype(np.uint8)

    def encode(self, msg):
        return bytes(self.encode_many(np.frombuffer(bytes(msg), dtype=np.uint8)[None, :])[0])

    def syndromes(self, cw):
        nz = np.nonzero(cw)[0]
        if nz.size == 0:
            return np.zeros(self.nsym, dtype=np.int64)
        terms = GF_EXP[(GF_LOG[cw[nz]][None, :] + self._syn_pow[:, nz]) % 255]
        return np.bitwise_xor.reduce(terms, axis=1)

    def decode(self, cw):
        """255 received bytes -> (message bytes, bytes fixed), or None."""
        nsym = self.nsym
        cw = np.array(cw, dtype=np.int64)
        syn = self.syndromes(cw)
        if not syn.any():
            return bytes(cw[:self.k].astype(np.uint8)), 0
        s = syn.tolist()
        # Berlekamp-Massey; polynomials are lowest power first.
        c, b, ln, m, bb = [1], [1], 0, 1, 1
        for n in range(nsym):
            d = s[n]
            for i in range(1, ln + 1):
                if i < len(c):
                    d ^= _mul(c[i], s[n - i])
            if d == 0:
                m += 1
                continue
            coef = _div(d, bb)
            t = c[:]
            if len(c) < len(b) + m:
                c = c + [0] * (len(b) + m - len(c))
            for i, v in enumerate(b):
                c[i + m] ^= _mul(coef, v)
            if 2 * ln <= n:
                ln, b, bb, m = n + 1 - ln, t, d, 1
            else:
                m += 1
        if ln > nsym // 2:
            return None
        lam = c[: ln + 1]
        omega = [0] * nsym
        for i in range(nsym):
            acc = 0
            for j in range(min(i, ln) + 1):
                acc ^= _mul(lam[j], s[i - j])
            omega[i] = acc

        def ev(poly, lx):                 # evaluate poly at alpha^lx
            acc = 0
            for i, v in enumerate(poly):
                if v:
                    acc ^= _EXP[(_LOG[v] + lx * i) % 255]
            return acc

        dlam = [lam[i] if i % 2 else 0 for i in range(1, ln + 1)]  # Lambda'
        found = 0
        for j in range(RS_N):
            p = RS_N - 1 - j              # locator X = alpha^p
            inv = (255 - p) % 255
            if ev(lam, inv):
                continue
            den = ev(dlam, inv)
            if den == 0:
                return None
            cw[j] ^= _div(_mul(_EXP[p], ev(omega, inv)), den)
            found += 1
        if found != ln or self.syndromes(cw).any():
            return None
        return bytes(cw[:self.k].astype(np.uint8)), found


_RS_AUDIO = RS(RS_T2)
rs_encode = _RS_AUDIO.encode
rs_decode = _RS_AUDIO.decode


# ------------------------------------------------------------------- framing
def payload_size(robust):
    return (1 if robust else 2) * RS_K - HDR.size - 4


def build_block(digest, seq, total, payload, robust=False):
    """One frame's bytes on air: 2 interleaved codewords, or 1 if robust."""
    ncw = 1 if robust else 2
    body = HDR.pack(MAGIC_ROBUST if robust else MAGIC, digest, seq, total, len(payload))
    body += payload.ljust(payload_size(robust), b"\0")
    body += struct.pack(">I", zlib.crc32(body))
    block = np.zeros(ncw * 256, dtype=np.uint8)
    # Byte-interleave the codewords so a burst is shared between them.
    for i in range(ncw):
        cw = rs_encode(body[i * RS_K:(i + 1) * RS_K])
        block[i:ncw * RS_N:ncw] = np.frombuffer(cw, dtype=np.uint8)
    return block


def parse_block(block):
    """-> (digest, robust, seq, total, payload, bytes_fixed) or None."""
    ncw = len(block) // 256
    robust = ncw == 1
    body, fixed = b"", 0
    for i in range(ncw):
        got = rs_decode(block[i:ncw * RS_N:ncw])
        if got is None:
            return None
        body += got[0]
        fixed += got[1]
    if zlib.crc32(body[:-4]) != struct.unpack(">I", body[-4:])[0]:
        return None
    magic, digest, seq, total, length = HDR.unpack_from(body)
    if magic != (MAGIC_ROBUST if robust else MAGIC) or length > payload_size(robust) or seq >= total:
        return None
    return digest, robust, seq, total, body[HDR.size:HDR.size + length], fixed


# ---------------------------------------------------------------- modulation
_BINS = K0 + np.arange(NC)
# Phase step per carrier bin, per symbol, for clock errors of -400..400 ppm.
_DRIFT_STEP = 2 * np.pi * SYM / NFFT * np.arange(-400, 401, 4) * 1e-6


def _ofdm(phases):
    spec = np.zeros((phases.shape[0], NFFT // 2 + 1), dtype=complex)
    spec[:, K0:K0 + NC] = np.exp(1j * phases)
    body = np.fft.irfft(spec, NFFT, axis=1)
    sym = np.concatenate([body[:, -CP:], body], axis=1).ravel()
    return sym * (0.18 / np.sqrt(np.mean(sym * sym)))


def modulate(block):
    bits = np.unpackbits(block).reshape(NSYM, -1, 2).astype(np.int64)
    turns = QMAP[bits[:, :, 0] * 2 + bits[:, :, 1]]
    if turns.shape[1] == NC // 2:     # robust: same data on both band halves
        turns = np.hstack([turns, turns])
    turns = np.vstack([np.zeros((1, NC), dtype=np.int64), np.cumsum(turns, axis=0)]) % 4
    sig = np.concatenate([
        CHIRP_SIG, np.zeros(GAP),
        _ofdm(REF_PHASE[None, :] + turns * (np.pi / 2)),
        np.zeros(TAIL),
    ])
    return np.clip(sig, -1, 1).astype(np.float32)


def demodulate(buf, p):
    """Frame whose chirp starts at buf[p] -> symbol-to-symbol phase steps,
    one complex number per (data symbol, carrier)."""
    start = p + CHIRP + GAP + CP - BACKOFF
    idx = start + SYM * np.arange(NSYM + 1)[:, None] + np.arange(NFFT)[None, :]
    spec = np.fft.rfft(buf[idx], axis=1)[:, K0:K0 + NC]
    diff = spec[1:] * np.conj(spec[:-1])
    # The two sound cards' clocks differ slightly, which turns every symbol
    # by an angle proportional to frequency. Raising to the 4th power strips
    # the QPSK data; then try each plausible clock error and keep the one
    # that lines all carriers up.
    z = np.sum(diff ** 4 / (np.abs(diff) ** 3 + 1e-30), axis=0)
    score = np.real(np.exp(-4j * _DRIFT_STEP[:, None] * _BINS[None, :]) @ z)
    step = _DRIFT_STEP[int(np.argmax(score))]
    return diff * np.exp(-1j * step * _BINS)[None, :]


def decide(diff):
    turns = np.rint(np.angle(diff) / (np.pi / 2)).astype(np.int64) % 4
    dibit = QMAP[turns]
    bits = np.stack([dibit >> 1, dibit & 1], axis=-1).astype(np.uint8)
    return np.packbits(bits.ravel())


def decode_frame(buf, p):
    diff = demodulate(buf, p)
    got = parse_block(decide(diff))
    if got is None:
        # Robust frames: adding the two copies weights each by its strength,
        # so a carrier lost in an echo notch is covered by its twin.
        got = parse_block(decide(diff[:, :NC // 2] + diff[:, NC // 2:]))
    return got


def frame_count(nbytes, robust=False):
    return max(1, -(-nbytes // payload_size(robust)))


def frames_for(data, repeat=1, robust=False):
    """Yield float32 audio chunks for the whole transmission."""
    digest = hashlib.sha256(data).digest()[:8]
    size = payload_size(robust)
    total = frame_count(len(data), robust)
    yield np.zeros(FS // 4, dtype=np.float32)
    # Warm-up noise: lets amplifiers wake and microphone gain control settle.
    warm = _ofdm(np.random.default_rng(2).uniform(0, 2 * np.pi, (3, NC)))
    yield warm.astype(np.float32)
    yield np.zeros(TAIL, dtype=np.float32)
    for _ in range(repeat):
        for seq in range(total):
            chunk = data[seq * size:(seq + 1) * size]
            yield modulate(build_block(digest, seq, total, chunk, robust))
    yield np.zeros(FS // 4, dtype=np.float32)


# ------------------------------------------------------------------ receiver
class Receiver:
    def __init__(self, log=None):
        self.buf = np.zeros(0)
        self.sessions = {}            # (digest, robust) -> {"total": n, "frames": {seq: bytes}}
        self.result = None
        self.fixed = 0
        self.failed = 0
        self.log = log or (lambda msg: None)

    def feed(self, samples):
        self.buf = np.concatenate([self.buf, np.asarray(samples, dtype=np.float64)])
        while self.result is None:
            n_search = len(self.buf) - FRAME_LEN
            if n_search <= 0:
                return
            buf = self.buf
            size = 1 << (len(buf) - 1).bit_length()
            corr = np.fft.irfft(np.fft.rfft(buf, size) * np.conj(np.fft.rfft(CHIRP_SIG, size)), size)
            cs = np.concatenate([[0.0], np.cumsum(buf * buf)])
            energy = cs[CHIRP:CHIRP + n_search] - cs[:n_search]
            metric = np.abs(corr[:n_search]) / np.sqrt(CHIRP_E * energy + 1e-12)
            hits = np.nonzero(metric > THRESH)[0]
            if hits.size == 0:
                self.buf = buf[n_search:]
                return
            p0 = int(hits[0])
            if p0 + CP > n_search:    # peak may not be in view yet
                self.buf = buf[p0:]
                return
            p = p0 + int(np.argmax(metric[p0:p0 + CP]))
            got = decode_frame(buf, p)
            if got is None:
                self.failed += 1
                self.buf = buf[p + 32:]
                continue
            self.buf = buf[p + FRAME_LEN - TAIL // 2:]
            self._accept(*got)

    def _accept(self, digest, robust, seq, total, payload, fixed):
        sess = self.sessions.setdefault((digest, robust), {"total": total, "frames": {}})
        if sess["total"] != total:
            return
        new = seq not in sess["frames"]
        sess["frames"][seq] = payload
        self.fixed += fixed
        have = len(sess["frames"])
        if new:
            self.log(f"frame {seq + 1}/{total}  have {have}/{total}  repaired {fixed} bytes")
        if have == total:
            data = b"".join(sess["frames"][i] for i in range(total))
            if hashlib.sha256(data).digest()[:8] != digest:
                raise SystemExit("modem: all frames received but SHA-256 does not match; output withheld")
            self.result = data

    def missing(self):
        if not self.sessions:
            return None
        sess = max(self.sessions.values(), key=lambda s: len(s["frames"]))
        return [i for i in range(sess["total"]) if i not in sess["frames"]]


# ------------------------------------------------------------------ audio io
def _to_pcm(chunk, volume):
    return (np.clip(chunk * volume, -1, 1) * 32767).astype("<i2").tobytes()


def play(chunks, device, volume):
    try:
        import sounddevice as sd
    except ImportError:
        sd = None
    if sd is not None:
        with sd.OutputStream(samplerate=FS, channels=1, dtype="float32", device=device) as out:
            for chunk in chunks:
                out.write(np.clip(chunk * volume, -1, 1).reshape(-1, 1))
        return
    if not shutil.which("aplay"):
        raise SystemExit("modem: no audio output. pip install sounddevice, or install aplay, or use --wav FILE")
    cmd = ["aplay", "-q", "-t", "raw", "-f", "S16_LE", "-c", "1", "-r", str(FS)]
    if device:
        cmd += ["-D", str(device)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        for chunk in chunks:
            proc.stdin.write(_to_pcm(chunk, volume))
        proc.stdin.close()
        if proc.wait() != 0:
            raise SystemExit("modem: aplay failed")
    finally:
        if proc.poll() is None:
            proc.kill()


def record(device):
    """Yield float arrays from the microphone until the caller stops."""
    try:
        import sounddevice as sd
    except ImportError:
        sd = None
    if sd is not None:
        q = queue.Queue()
        with sd.InputStream(samplerate=FS, channels=1, dtype="float32", device=device,
                            blocksize=FS // 10, callback=lambda d, *_: q.put(d[:, 0].copy())):
            while True:
                try:
                    yield q.get(timeout=0.5)
                except queue.Empty:
                    yield np.zeros(0, dtype=np.float32)
        return
    if not shutil.which("arecord"):
        raise SystemExit("modem: no audio input. pip install sounddevice, or install arecord, or use --wav FILE")
    cmd = ["arecord", "-q", "-t", "raw", "-f", "S16_LE", "-c", "1", "-r", str(FS)]
    if device:
        cmd += ["-D", str(device)]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    try:
        while True:
            raw = proc.stdout.read(FS // 10 * 2)
            if not raw:
                raise SystemExit("modem: arecord stopped")
            yield np.frombuffer(raw[:len(raw) & ~1], dtype="<i2") / 32768.0
    finally:
        proc.kill()


def read_wav(path):
    with wave.open(path, "rb") as w:
        if w.getframerate() != FS or w.getsampwidth() != 2:
            raise SystemExit(f"modem: {path} must be 16-bit, {FS} Hz")
        ch = w.getnchannels()
        while True:
            raw = w.readframes(FS)
            if not raw:
                break
            yield np.frombuffer(raw, dtype="<i2").reshape(-1, ch)[:, 0] / 32768.0
    yield np.zeros(FRAME_LEN + 2 * CP)       # flush the last frame through


# ===================================================================== video
# Screen to camera. The sender fills its screen with a grid of coloured
# cells inside a white frame; the receiver finds the frame in each camera
# image, straightens it, and reads the cells.
#
#   quiet (black) | white frame | black gap | data area | gap | frame | quiet
#
# Each corner of the white frame holds an ArUco marker (ids 0-3, clockwise
# from top-left). The frame's long straight edges give its exact position
# and the lens's curvature; the markers say that it is ours and not some
# other bright rectangle, which way up it is, and where it is when the
# outline cannot be traced.
#
# The data area is: one reference row showing the palette in order, then
# the data rows, then another reference row. The receiver learns what each
# colour looks like through this camera from the reference rows, so white
# balance and exposure do not matter.
#
# Data rows are grouped into horizontal bands. Each band is one independent
# Reed-Solomon(255,223) codeword holding one packet with its own CRC. A
# camera reads the image top to bottom while the screen changes, so a
# capture is often the top of one picture and the bottom of the next; with
# bands only the one band on the seam is lost.
#
# Packets are a fountain code: the stream is cut into 200-byte blocks in
# generations of up to 1024, and each packet is the XOR of a random subset
# of one generation's blocks (the first pass sends the blocks themselves).
# The receiver needs any set of packets about as large as the data, in any
# order, so missed captures cost time and nothing else.
V_RS = RS(32)
V_HDR = struct.Struct(">B8sIHI")        # magic, digest, stream length, generation, packet id
V_MAGIC = 0xB1
V_BLOCK = V_RS.k - V_HDR.size - 4       # 200 bytes of user data per packet
V_GEN = 1024                            # most blocks per generation
QUIET, FRAME, GAPC = 2, 8, 1            # border widths, in cells
MARK, MARK_AT = 6, 1                    # corner marker size, and its inset from the frame's outer edge
EDGE = FRAME + GAPC                     # frame's outer edge to the data area
RECT = 5                                # pixels per cell after straightening

# BGR. Four colours are the corners of the colour cube furthest from each
# other; eight are all of its corners.
PALETTES = {
    2: [(0, 0, 0), (255, 255, 255)],
    4: [(0, 0, 0), (0, 255, 255), (255, 0, 255), (255, 255, 0)],
    8: [(0, 0, 0), (0, 0, 255), (0, 255, 0), (0, 255, 255),
        (255, 0, 0), (255, 0, 255), (255, 255, 0), (255, 255, 255)],
}


class Layout:
    def __init__(self, width, rows, colors):
        self.w, self.rows, self.colors = width, rows, colors
        self.bits = {2: 1, 4: 2, 8: 3}[colors]
        self.band_rows = RS_N * 8 // (width * self.bits)   # rows per codeword
        self.bands = rows // self.band_rows
        self.cols_total = width + 2 * (QUIET + EDGE)
        self.rows_total = rows + 2 + 2 * (QUIET + EDGE)
        self.inner = (rows + 2 + 2 * EDGE, width + 2 * EDGE)   # cells inside the frame's outer edge

    def __repr__(self):
        return f"{self.w}x{self.rows} cells, {self.colors} colours"


def layout_for(colors, coarse):
    return Layout(85, 48, colors) if coarse else Layout(170, 84, colors)


# What the receiver tries, in order, until something decodes.
LAYOUTS = [layout_for(c, coarse) for coarse in (False, True) for c in (4, 8, 2)]


def gen_sizes(total_len):
    """Blocks in each generation, as evenly as they divide."""
    k = max(1, -(-total_len // V_BLOCK))
    n = -(-k // V_GEN)
    return [k // n + (1 if g < k % n else 0) for g in range(n)]


def packet_mask(gen, pid, kg):
    """Which of a generation's blocks packet `pid` XORs together (bit i = block i)."""
    if pid < kg:
        return 1 << pid
    return random.Random(pid * 65537 + gen).getrandbits(kg) or 1


class FountainEncoder:
    def __init__(self, data):
        self.digest = hashlib.sha256(data).digest()[:8]
        self.total = len(data)
        self.sizes = gen_sizes(len(data))
        self.gens, pos = [], 0
        for kg in self.sizes:
            self.gens.append([int.from_bytes(data[pos + i * V_BLOCK:pos + (i + 1) * V_BLOCK].ljust(V_BLOCK, b"\0"), "big")
                              for i in range(kg)])
            pos += kg * V_BLOCK

    def packet(self, gen, pid):
        """-> the 223 message bytes of one codeword."""
        blocks, mask, acc = self.gens[gen], packet_mask(gen, pid, self.sizes[gen]), 0
        while mask:
            low = mask & -mask
            acc ^= blocks[low.bit_length() - 1]
            mask ^= low
        body = V_HDR.pack(V_MAGIC, self.digest, self.total, gen, pid) + acc.to_bytes(V_BLOCK, "big")
        return body + struct.pack(">I", zlib.crc32(body))

    def packets(self):
        """Endless: every block once, then random mixes, generations in turn."""
        for pid in range(max(self.sizes)):
            for gen, kg in enumerate(self.sizes):
                if pid < kg:
                    yield self.packet(gen, pid)
        pid = V_GEN
        while True:
            for gen in range(len(self.sizes)):
                yield self.packet(gen, pid)
            pid += 1


class FountainDecoder:
    """Gaussian elimination as packets arrive. A row is one big integer:
    the block mask in the low bits, the XORed payload above it."""

    def __init__(self, total_len):
        self.total = total_len
        self.sizes = gen_sizes(total_len)
        self.pivots = [{} for _ in self.sizes]
        self.seen = set()
        self.have = 0
        self.need = sum(self.sizes)

    def add(self, gen, pid, payload):
        if gen >= len(self.sizes) or (gen, pid) in self.seen:
            return False
        self.seen.add((gen, pid))
        kg, piv = self.sizes[gen], self.pivots[gen]
        low_bits = (1 << kg) - 1
        row = (int.from_bytes(payload, "big") << kg) | packet_mask(gen, pid, kg)
        while True:
            mask = row & low_bits
            if not mask:
                return False              # nothing new in this packet
            bit = (mask & -mask).bit_length() - 1
            if bit not in piv:
                piv[bit] = row
                self.have += 1
                return True
            row ^= piv[bit]

    def done(self):
        return self.have == self.need

    def data(self):
        out = []
        for kg, piv in zip(self.sizes, self.pivots):
            low_bits = (1 << kg) - 1
            for bit in range(kg - 1, -1, -1):      # back-substitute, highest first
                row = piv[bit]
                rest = (row & low_bits) ^ (1 << bit)
                while rest:
                    low = rest & -rest
                    row ^= piv[low.bit_length() - 1]
                    rest ^= low
                piv[bit] = row
            out.extend((piv[i] >> kg).to_bytes(V_BLOCK, "big") for i in range(kg))
        return b"".join(out)[:self.total]


def render(layout, bodies):
    """Packets (223 bytes each, one per band) -> one picture, a pixel per cell."""
    cw = V_RS.encode_many(np.frombuffer(b"".join(bodies), dtype=np.uint8).reshape(len(bodies), -1))
    bits = np.unpackbits(cw, axis=1).reshape(len(bodies), -1, layout.bits)
    cells = bits @ (1 << np.arange(layout.bits)[::-1])
    idx = np.zeros((layout.rows, layout.w), dtype=np.int64)
    idx[:len(bodies) * layout.band_rows] = cells.reshape(-1, layout.w)
    pal = np.array(PALETTES[layout.colors], dtype=np.uint8)
    img = np.zeros((layout.rows_total, layout.cols_total, 3), dtype=np.uint8)
    q, d = QUIET, QUIET + EDGE
    img[q:-q, q:-q] = 255
    img[q + FRAME:-(q + FRAME), q + FRAME:-(q + FRAME)] = 0
    near, far_y, far_x = q + MARK_AT, layout.rows_total - q - MARK_AT - MARK, layout.cols_total - q - MARK_AT - MARK
    for i, (y, x) in enumerate(((near, near), (near, far_x), (far_y, far_x), (far_y, near))):
        img[y:y + MARK, x:x + MARK] = _aruco()["images"][i][:, :, None]
    ref = pal[np.arange(layout.w) % layout.colors]
    img[d, d:d + layout.w] = ref
    img[d + 1 + layout.rows, d:d + layout.w] = ref
    img[d + 1:d + 1 + layout.rows, d:d + layout.w] = pal[idx]
    return img


def video_pictures(data, layout):
    """Endless stream of pictures for `data`."""
    packets = FountainEncoder(data).packets()
    while True:
        yield render(layout, [next(packets) for _ in range(layout.bands)])


def _undistort(pts, k, shape):
    """Lens model: a point seen at distance r from the image centre really
    lies at r * (1 + k r^2), with r measured in half-diagonals."""
    c = np.array([shape[1] / 2.0, shape[0] / 2.0])
    d = pts - c
    r2 = (d * d).sum(axis=-1, keepdims=True) / (c * c).sum()
    return c + d * (1 + k * r2)


def _distort(pts, k, shape):
    """Inverse of _undistort, by fixed-point iteration."""
    c = np.array([shape[1] / 2.0, shape[0] / 2.0])
    d = pts - c
    out = d.copy()
    for _ in range(6):
        r2 = (out * out).sum(axis=-1, keepdims=True) / (c * c).sum()
        out = d / (1 + k * r2)
    return c + out


def _bend(sides, ks, shape):
    """How far from straight the four sides are after undoing lens factor k."""
    total = np.zeros(len(ks))
    for side in sides:
        p = _undistort(side[None, :, :], ks[:, None, None], shape)
        p = p - p.mean(axis=1, keepdims=True)
        a, c = (p[:, :, 0] ** 2).mean(axis=1), (p[:, :, 1] ** 2).mean(axis=1)
        b = (p[:, :, 0] * p[:, :, 1]).mean(axis=1)
        total += ((a + c) / 2 - np.sqrt(((a - c) / 2) ** 2 + b * b)) / (a + c)
    return total


def find_quads(img, roi=None):
    """Bright four-sided outlines in a camera image, largest first, as
    (corners, k): 4 corners (x, y) with lens curvature k already undone,
    clockwise from the one nearest the image's top-left. With roi
    (x0, y0, x1, y1) only that part of the image is searched; corners are
    still in whole-image coordinates."""
    import cv2
    ox, oy, part = 0, 0, img
    if roi:
        ox, oy = roi[0], roi[1]
        part = img[roi[1]:roi[3], roi[0]:roi[2]]
    gray = cv2.GaussianBlur(cv2.cvtColor(part, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(bw, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    min_area = 0.01 * part.shape[0] * part.shape[1]
    found = []
    for c in contours:
        if len(c) < 200:
            continue
        area = cv2.contourArea(c)
        if area < min_area:
            continue
        pts = c[:, 0, :].astype(np.float64) + (ox, oy)
        # Corners: the outline's extreme points along the two diagonals.
        # (Turn the outline square-on first, so this works at any rotation.)
        (cx, cy), _, angle = cv2.minAreaRect(c)
        ca, sa = np.cos(np.radians(angle)), np.sin(np.radians(angle))
        level = (pts - (cx, cy)) @ np.array([[ca, -sa], [sa, ca]])
        s, d = level.sum(axis=1), level[:, 0] - level[:, 1]
        at = sorted({int(np.argmin(s)), int(np.argmax(d)), int(np.argmax(s)), int(np.argmin(d))})
        if len(at) < 4:
            continue
        rough = pts[at]
        x, y = rough[:, 0], rough[:, 1]
        rough_area = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
        if abs(rough_area - area) > 0.2 * area:       # not four-sided
            continue
        sides = []
        for i in range(4):
            a, b = at[i], at[(i + 1) % 4]
            n = (b - a) % len(pts)
            take = np.linspace(n // 8, n - n // 8, 80).astype(int)
            sides.append(pts[(a + take) % len(pts)])
        if min(len(np.unique(side, axis=0)) for side in sides) < 8:
            continue
        # A lens bows straight edges. Find the lens factor that makes all
        # four sides straightest.
        ks = np.linspace(-0.4, 0.4, 81)
        k = ks[int(np.argmin(_bend(sides, ks, img.shape)))]
        ks = k + np.linspace(-0.01, 0.01, 41)
        k = float(ks[int(np.argmin(_bend(sides, ks, img.shape)))])
        found.append({"area": area, "sides": sides, "k": k, "centre": pts.mean(axis=0)})
    found.sort(key=lambda f: -f["area"])
    # Our white frame gives two outlines, its outer and its inner edge. Uneven
    # brightness nudges the traced edge, and so the measured lens factor, in
    # opposite directions for the two; their average is more accurate than
    # either. The inner one is then dropped.
    inner = set()
    for i, a in enumerate(found):
        for j in range(i + 1, len(found)):
            b = found[j]
            if (j not in inner and 0.45 * a["area"] < b["area"] < 0.98 * a["area"]
                    and np.linalg.norm(a["centre"] - b["centre"]) < 0.05 * np.sqrt(a["area"])):
                a["k"] = (a["k"] + b["k"]) / 2
                inner.add(j)
                break
    out = []
    for i, f in enumerate(found):
        if i in inner:
            continue
        quad = _corners(f["sides"], f["k"], img.shape)
        if quad is not None:
            out.append((quad, f["k"]))
    return out[:4]


def _corners(sides, k, shape):
    """Four sides' points -> the outline's corners with lens factor k undone."""
    import cv2
    lines = []
    for side in sides:
        p = _undistort(side, k, shape).astype(np.float32)
        lines.append(cv2.fitLine(p, cv2.DIST_L2, 0, 0.01, 0.01).ravel())
    corners = []
    for i in range(4):
        vx1, vy1, x1, y1 = lines[i - 1]
        vx2, vy2, x2, y2 = lines[i]
        det = vx1 * vy2 - vy1 * vx2
        if abs(det) < 1e-6:
            return None
        t = ((x2 - x1) * vy2 - (y2 - y1) * vx2) / det
        corners.append((x1 + t * vx1, y1 + t * vy1))
    p = np.array(corners, dtype=np.float64)
    # Clockwise as seen, starting from the corner nearest the image's
    # top-left. The markers say later which corner is really which.
    x, y = p[:, 0], p[:, 1]
    if np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)) < 0:
        p = p[::-1]
    return np.roll(p, -int(np.argmin(p.sum(axis=1))), axis=0)


_ARUCO = {}


def _aruco():
    import cv2
    if not _ARUCO:
        d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        p = cv2.aruco.DetectorParameters()
        p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        p.perspectiveRemoveIgnoredMarginPerCell = 0.25   # read each square near its middle: helps when blurred
        _ARUCO["dict"], _ARUCO["detector"] = d, cv2.aruco.ArucoDetector(d, p)
        _ARUCO["images"] = [cv2.aruco.generateImageMarker(d, i, MARK) for i in range(4)]
    return _ARUCO


def find_markers(img, roi=None):
    """Our corner markers in a camera image: {id: 4 corners (x, y)}.
    Ids 0-3 are the frame's top-left, top-right, bottom-right, bottom-left."""
    import cv2
    ox, oy, part = 0, 0, img
    if roi:
        ox, oy = roi[0], roi[1]
        part = img[roi[1]:roi[3], roi[0]:roi[2]]
    gray = cv2.cvtColor(part, cv2.COLOR_BGR2GRAY)
    scale = 1.0
    if gray.shape[1] > 2560:          # plenty of detail; save time
        scale = 2560 / gray.shape[1]
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    elif gray.shape[1] <= 1280:       # markers may be only a few pixels per square; enlarging helps
        scale = 2.0
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    corners, ids, _ = _aruco()["detector"].detectMarkers(gray)
    out = {}
    if ids is not None:
        for c, i in zip(corners, ids.ravel()):
            if int(i) < 4 and int(i) not in out:
                out[int(i)] = c.reshape(4, 2).astype(np.float64) / scale + (ox, oy)
    return out


def marker_turn(quad, k, marks, shape):
    """How many corners the outline's order is rotated from the frame's own
    (0-3), judged by which marker sits at which corner. None if the markers
    are not at this outline's corners."""
    reach = 0.2 * np.linalg.norm(quad[2] - quad[0])
    votes = []
    for i, c in marks.items():
        centre = _undistort(c.mean(axis=0), k, shape)
        dist = np.linalg.norm(quad - centre, axis=1)
        j = int(np.argmin(dist))
        if dist[j] < reach:
            votes.append((j - i) % 4)
    if not votes:
        return None
    return max(set(votes), key=votes.count)


def quad_from_markers(marks, inner):
    """The frame's four outer corners, from where its markers are."""
    import cv2
    rows, cols = inner
    src, dst = [], []
    for i, c in marks.items():
        x0 = MARK_AT if i in (0, 3) else cols - MARK_AT - MARK
        y0 = MARK_AT if i in (0, 1) else rows - MARK_AT - MARK
        src += [(x0, y0), (x0 + MARK, y0), (x0 + MARK, y0 + MARK), (x0, y0 + MARK)]
        dst += list(c)
    h, _ = cv2.findHomography(np.array(src, dtype=np.float64), np.array(dst, dtype=np.float64))
    box = np.array([[[0, 0], [cols, 0], [cols, rows], [0, rows]]], dtype=np.float64)
    return cv2.perspectiveTransform(box, h)[0]


def read_cells(img, quad, k, layout):
    """Straighten the framed area and return one average colour per cell,
    or None if it does not look like our frame."""
    import cv2
    rows, cols = layout.inner
    w, h = cols * RECT, rows * RECT
    dst = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32) - 0.5
    back = cv2.getPerspectiveTransform(dst, quad.astype(np.float32))
    grid = np.stack(np.meshgrid(np.arange(w), np.arange(h)), axis=-1).astype(np.float32)
    where = cv2.perspectiveTransform(grid.reshape(1, -1, 2), back).reshape(h, w, 2).astype(np.float64)
    if abs(k) > 1e-4:
        where = _distort(where, k, img.shape)
    where = where.astype(np.float32)
    warp = cv2.remap(img, where[:, :, 0], where[:, :, 1], cv2.INTER_LINEAR)
    cells = warp.reshape(rows, RECT, cols, RECT, 3)[:, 1:4, :, 1:4].mean(axis=(1, 3))
    lum = cells.mean(axis=2)
    ring = np.ones((rows, cols), dtype=bool)
    ring[FRAME:-FRAME, FRAME:-FRAME] = False
    gap = ~ring
    gap[EDGE:-EDGE, EDGE:-EDGE] = False
    white, black = np.median(lum[ring]), np.median(lum[gap])
    if white < 50 or black > 0.7 * white:
        return None
    return cells


def classify(cells, layout):
    """Cell colours -> the bands' received codewords, (bands, 255) bytes."""
    w, rows = layout.w, layout.rows
    area = cells[EDGE:EDGE + rows + 2, EDGE:EDGE + w]
    ref = np.concatenate([area[0], area[-1]])
    label = np.tile(np.arange(w) % layout.colors, 2)
    pal = np.array([np.median(ref[label == c], axis=0) for c in range(layout.colors)])
    data = area[1:-1][:layout.bands * layout.band_rows]
    dist = ((data[:, :, None, :] - pal[None, None]) ** 2).sum(axis=3)
    idx = np.argmin(dist, axis=2).reshape(layout.bands, -1)
    bits = (idx[:, :, None] >> np.arange(layout.bits)[::-1]) & 1
    return np.packbits(bits.reshape(layout.bands, -1).astype(np.uint8), axis=1)


def parse_packet(cw):
    """-> (digest, total, gen, pid, payload, bytes_fixed) or None."""
    body, fixed = bytes(cw[:V_RS.k]), 0
    if zlib.crc32(body[:-4]) != struct.unpack(">I", body[-4:])[0]:
        got = V_RS.decode(cw)
        if got is None:
            return None
        body, fixed = got
        if zlib.crc32(body[:-4]) != struct.unpack(">I", body[-4:])[0]:
            return None
    magic, digest, total, gen, pid = V_HDR.unpack_from(body)
    if magic != V_MAGIC:
        return None
    return digest, total, gen, pid, body[V_HDR.size:-4], fixed


class VideoReceiver:
    def __init__(self):
        self.sessions = {}            # (digest, length) -> FountainDecoder
        self.result = None
        self.layout = None            # the layout that last worked
        self.quad = None              # where the frame was last seen
        self.framed = False           # ...and whether it checked out as our frame
        self.roi = None               # (x0, y0, x1, y1): the part of the image being tracked
        self.turn = None              # how the frame is rotated in view, once the markers have said
        self.misses = self.lost = 0
        self.last = (0, 0)            # bands read, bands expected, in the latest image
        self.images = self.bands_ok = self.bands_bad = self.fixed = 0

    def feed(self, img):
        """One camera image (BGR). Returns how many bands decoded."""
        self.images += 1
        self.quad, self.framed = None, False
        self.last = (0, self.layout.bands if self.layout else 0)
        good = self._look(img)
        if self.framed:
            # Track it: next time search only around where the frame is.
            x0, y0 = self.quad.min(axis=0)
            x1, y1 = self.quad.max(axis=0)
            mx, my = 0.12 * (x1 - x0), 0.12 * (y1 - y0)
            self.roi = (max(0, int(x0 - mx)), max(0, int(y0 - my)),
                        min(img.shape[1], int(x1 + mx)), min(img.shape[0], int(y1 + my)))
            self.lost = 0
        else:
            self.lost += 1
            if self.lost > 5:         # moved away: look at the whole view again
                self.roi = self.turn = None
        return good

    def _look(self, img):
        # While following a frame whose rotation is known, the outline alone
        # is enough and quicker; look for the markers only if that fails.
        following = self.roi is not None and self.turn is not None
        for use_marks in ((False, True) if following else (True,)):
            good = self._try(img, find_markers(img, self.roi) if use_marks else None)
            if good:
                return good
        return 0

    def _try(self, img, marks):
        """marks: corner markers seen, {} if none were, None if not looked for."""
        layouts = LAYOUTS if self.layout is None else [self.layout]
        candidates = []               # (corners, lens k, turn, only this shape)
        for quad, k in find_quads(img, self.roi):
            if marks is None:
                turn = self.turn
            elif marks:
                turn = marker_turn(quad, k, marks, img.shape)
                if turn is None:      # some other bright rectangle
                    continue
            else:
                turn = 0              # too small or blurred for markers: assume upright
            candidates.append((np.roll(quad, -turn, axis=0), k, turn, None))
        if marks and len(marks) == 4:
            # The outline can fail (uneven light, an edge out of view) while
            # the markers are still readable; they locate the frame too.
            for shape in sorted({lay.inner for lay in layouts}):
                candidates.append((quad_from_markers(marks, shape), 0.0, None, shape))
        for quad, k, turn, only in candidates:
            if self.quad is None and only is None:
                self.quad = _distort(quad, k, img.shape)   # shown in amber unless confirmed below
            cells_by_shape = {}
            for layout in layouts:
                if only is not None and layout.inner != only:
                    continue
                if layout.inner not in cells_by_shape:
                    cells_by_shape[layout.inner] = read_cells(img, quad, k, layout)
                cells = cells_by_shape[layout.inner]
                if cells is None:
                    continue
                self.quad, self.framed = _distort(quad, k, img.shape), True
                good = 0
                for cw in classify(cells, layout):
                    got = parse_packet(cw)
                    if got is None:
                        self.bands_bad += 1
                        continue
                    good += 1
                    self._accept(*got)
                if good:
                    self.layout, self.misses = layout, 0
                    if turn is not None:
                        self.turn = turn
                    self.bands_ok += good
                    self.last = (good, layout.bands)
                    return good
        self.misses += 1
        if self.misses > 30:          # sender may have restarted with other settings
            self.layout = None
        return 0

    def _accept(self, digest, total, gen, pid, payload, fixed):
        if self.result is not None:
            return
        key = (digest, total)
        if key not in self.sessions:
            self.sessions[key] = FountainDecoder(total)
        dec = self.sessions[key]
        dec.add(gen, pid, payload)
        self.fixed += fixed
        if dec.done():
            data = dec.data()
            if hashlib.sha256(data).digest()[:8] != digest:
                raise SystemExit("modem: all packets received but SHA-256 does not match; output withheld")
            self.result = data

    def progress(self):
        if not self.sessions:
            return None
        dec = max(self.sessions.values(), key=lambda d: d.have)
        return dec.have, dec.need


def show_video(data, layout, fps):
    import cv2
    win = "modem"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    cv2.imshow(win, np.zeros((layout.rows_total, layout.cols_total, 3), dtype=np.uint8))
    cv2.waitKey(300)
    try:
        _, _, sw, sh = cv2.getWindowImageRect(win)
    except cv2.error:
        sw = sh = 0
    if sw < layout.cols_total or sh < layout.rows_total:
        sw, sh = 1920, 1080
    scale = min(sw // layout.cols_total, sh // layout.rows_total)
    gw, gh = layout.cols_total * scale, layout.rows_total * scale
    x0, y0 = (sw - gw) // 2, (sh - gh) // 2
    canvas = np.zeros((sh, sw, 3), dtype=np.uint8)
    log(f"showing {layout} at {scale} px per cell, {fps:g} pictures/s. Press q or Esc to stop.")
    period, due, shown = 1.0 / fps, time.monotonic(), 0
    try:
        for pic in video_pictures(data, layout):
            canvas[y0:y0 + gh, x0:x0 + gw] = np.repeat(np.repeat(pic, scale, axis=0), scale, axis=1)
            cv2.imshow(win, canvas)
            shown += 1
            due += period
            key = cv2.waitKey(max(1, int((due - time.monotonic()) * 1000))) & 0xFF
            if key in (27, ord("q")) or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
            if due < time.monotonic() - 1:    # fell behind; do not try to catch up
                due = time.monotonic()
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
    return shown


def need_display(what):
    """OpenCV's window code aborts the whole process when there is no
    display to open, so check first and say what to do."""
    if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
        raise SystemExit(
            f"modem: {what} needs a graphical display, and DISPLAY is not set.\n"
            "  Run this from a terminal on that machine's desktop. Over ssh, if someone is\n"
            "  logged in to the desktop there, try:  DISPLAY=:0 python modem.py ...\n"
            "  (or :1; `ls /tmp/.X11-unix` lists the displays that exist).")


def do_encode_video(args):
    need_display("--video")
    try:
        import cv2  # noqa: F401
    except ImportError:
        raise SystemExit("modem: --video needs OpenCV: pip install opencv-python")
    data = sys.stdin.buffer.read()
    layout = layout_for(args.colors, args.coarse)
    rate = layout.bands * V_BLOCK * args.fps
    log(f"{len(data)} bytes, {sum(gen_sizes(len(data)))} blocks; "
        f"up to {rate / 1000:.0f} kB/s on screen, so at least {len(data) / rate:.0f} s")
    shown = show_video(data, layout, args.fps)
    log(f"stopped after {shown} pictures")


GUIDE_W, GUIDE_H = 960, 540             # size of the aiming window


def draw_guide(img, rx, rate, note=""):
    """The camera's view with aiming help drawn on it: the frame outline
    (green when data is being read, amber when the frame is seen but not
    readable), one line of advice, and a progress bar. Once the frame is
    being tracked the view closes in on it, with the whole camera view
    kept as a small inset."""
    import cv2
    ih, iw = img.shape[:2]
    green, amber, red, white = (80, 220, 80), (0, 190, 255), (70, 70, 255), (255, 255, 255)
    good, bands = rx.last
    if rx.quad is None:
        colour, advice = red, "No screen in view. Point the camera at the sender's screen."
    else:
        q = rx.quad
        fill = (q[:, 0].max() - q[:, 0].min()) / iw
        cut = q.min() < 4 or q[:, 0].max() > iw - 4 or q[:, 1].max() > ih - 4
        colour = green if good else amber
        if cut:
            advice = "The frame is cut off at the edge. Move back or re-aim."
        elif not good and fill < 0.5:
            advice = "Screen is small in view. Move closer."
        elif not good:
            advice = "Frame found but not readable. Check focus, glare and distance."
        elif good < bands:
            advice = f"Reading {good} of {bands} bands. Hold steady."
        else:
            advice = f"Reading all {bands} bands. Hold steady."
    x0, y0, x1, y1 = rx.roi or (0, 0, iw, ih)
    scale = min(GUIDE_W / (x1 - x0), GUIDE_H / (y1 - y0))
    part = cv2.resize(img[y0:y1, x0:x1], None, fx=scale, fy=scale,
                      interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    view = np.zeros((GUIDE_H, GUIDE_W, 3), dtype=np.uint8)
    ph, pw = part.shape[:2]
    ox, oy = (GUIDE_W - pw) // 2, (GUIDE_H - ph) // 2
    view[oy:oy + ph, ox:ox + pw] = part
    if rx.quad is not None:
        pts = (rx.quad - (x0, y0)) * scale + (ox, oy)
        cv2.polylines(view, [np.round(pts).astype(np.int32)], True, colour, 3, cv2.LINE_AA)
    h, w = GUIDE_H, GUIDE_W
    if rx.roi:                                        # inset: where this is in the whole view
        sw = 200
        s = sw / iw
        small = cv2.resize(img, (sw, int(round(ih * s))), interpolation=cv2.INTER_AREA)
        cv2.rectangle(small, (int(x0 * s), int(y0 * s)), (int(x1 * s) - 1, int(y1 * s) - 1), colour, 2)
        sh = small.shape[0]
        view[40:40 + sh, w - sw - 8:w - 8] = small
        cv2.rectangle(view, (w - sw - 9, 39), (w - 8, 40 + sh), white, 1)
    # Dark strips behind the text so it stays legible over any picture.
    for a, b in ((0, 34), (h - 44, h)):
        view[a:b] = (view[a:b] * 0.3).astype(np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(view, advice, (10, 24), font, 0.6, colour, 2, cv2.LINE_AA)
    prog = rx.progress()
    done = prog[0] / prog[1] if prog else 0.0
    cv2.rectangle(view, (10, h - 32), (w - 10, h - 12), (90, 90, 90), 1)
    if done:
        cv2.rectangle(view, (11, h - 31), (11 + int((w - 22) * done), h - 13), green, -1)
    if prog:
        label = f"{100 * done:.0f}%  {prog[0]}/{prog[1]} blocks  {rate / 1000:.1f} kB/s  {rx.layout or ''}"
    else:
        label = "waiting for data    q or Esc to give up"
    label += f"    camera {iw}x{ih}{note}"
    cv2.putText(view, label, (18, h - 17), font, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(view, label, (18, h - 17), font, 0.45, white, 1, cv2.LINE_AA)
    return view


class Camera:
    """A camera that can be reopened at another resolution."""

    def __init__(self, source, res):
        self.source, self.cap = source, None
        self.live = isinstance(source, int)
        self.open(res)

    def open(self, res):
        import cv2
        self.release()
        self.cap = cv2.VideoCapture(self.source)
        if not self.cap.isOpened():
            raise SystemExit(f"modem: cannot open camera {self.source}")
        if self.live:
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))  # most webcams need this for full frame rate
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, res[0])
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, res[1])

    def read(self):
        return self.cap.read()

    def release(self):
        if self.cap is None:
            return
        # The Linux camera layer prints "ioctl(VIDIOC_QBUF): Bad file
        # descriptor" straight to stderr while closing. It is harmless, so
        # point stderr elsewhere for just that call.
        sys.stderr.flush()
        saved, null = os.dup(2), os.open(os.devnull, os.O_WRONLY)
        try:
            os.dup2(null, 2)
            self.cap.release()
        finally:
            os.dup2(saved, 2)
            os.close(saved)
            os.close(null)
        self.cap = None


def parse_res(text):
    try:
        w, h = (int(v) for v in text.lower().split("x"))
        return w, h
    except ValueError:
        raise SystemExit(f"modem: resolution must look like 1280x720, not {text!r}")


ZOOM_AFTER = 15       # images with the frame seen but poorly read before zooming in


def do_decode_video(args):
    try:
        import cv2
    except ImportError:
        raise SystemExit("modem: --video needs OpenCV: pip install opencv-python")
    guide = not args.no_preview
    if guide and sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
        log("no graphical display here, so no aiming window; progress is printed instead")
        guide = False
    wide, close = parse_res(args.res), parse_res(args.zoom_res)
    cam = Camera(int(args.camera) if args.camera.isdigit() else args.camera, wide)
    can_zoom = cam.live and not args.no_zoom and close[0] * close[1] > wide[0] * wide[1]
    rx = VideoReceiver()
    win = "modem: camera view"
    log("watching... point the camera at the sender's screen (Ctrl-C to give up)")
    start = last = time.monotonic()
    deadline = start + args.timeout if args.timeout else None
    rate, first_data, shown, size, poor, note = 0.0, None, False, None, 0, ""
    try:
        while rx.result is None:
            ok, img = cam.read()
            if not ok:
                if cam.live:
                    raise SystemExit("modem: camera stopped")
                break                                  # end of a video file
            if size != img.shape[:2]:
                size = img.shape[:2]
                log(f"camera gives {size[1]}x{size[0]}")
            rx.feed(img)
            now = time.monotonic()
            prog = rx.progress()
            if prog:
                first_data = first_data or now
                rate = prog[0] * V_BLOCK / max(now - first_data, 0.5)
            if can_zoom:
                # Zoom in: the search runs at a low resolution, which is
                # quick and usually the camera's fastest mode. If the frame
                # is in view but small or mostly unreadable there, reopen
                # the camera at its high resolution for more pixels per cell.
                good, bands = rx.last
                seen = rx.quad is not None     # a small frame may be too blurred to confirm as ours
                small = seen and (rx.quad[:, 0].max() - rx.quad[:, 0].min()) < 0.55 * size[1]
                poor = poor + 1 if seen and (small or 2 * good < max(bands, 1)) else 0
                if poor >= ZOOM_AFTER:
                    can_zoom = False
                    log(f"frame is {'small' if small else 'hard to read'} at {size[1]}x{size[0]}; "
                        f"asking the camera for {close[0]}x{close[1]}")
                    cam.open(close)
                    ok, img = cam.read()
                    if not ok:
                        log("camera refused that; going back")
                        cam.open(wide)
                    elif img.shape[0] * img.shape[1] <= size[0] * size[1]:
                        log("camera has no higher resolution; carrying on as before")
                    else:
                        note = "  (zoomed in)"
                    rx.roi = None
                    continue
            if guide:
                cv2.imshow(win, draw_guide(img, rx, rate, note))
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")) or (shown and cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1):
                    break
                shown = True
            if now - last >= 1 and not args.quiet:
                last = now
                if prog:
                    log(f"{prog[0]}/{prog[1]} blocks ({100 * prog[0] // prog[1]}%), {rx.layout}")
                else:
                    log("frame found, nothing readable yet" if rx.quad is not None else "no screen in view")
            if deadline and now > deadline:
                log("timeout")
                break
    except KeyboardInterrupt:
        pass
    finally:
        cam.release()
        if guide:
            cv2.destroyAllWindows()
    if rx.result is None:
        prog = rx.progress()
        log(f"incomplete: {prog[0]}/{prog[1]} blocks. No output written." if prog else "nothing received")
        return 1
    sys.stdout.buffer.write(rx.result)
    sys.stdout.buffer.flush()
    end = time.monotonic()
    aim, xfer = first_data - start, end - first_data
    speed = f" ({len(rx.result) / xfer / 1000:.1f} kB/s)" if xfer >= 1 else ""
    log(f"done: {len(rx.result)} bytes, SHA-256 verified, {rx.fixed} bytes repaired on the way. "
        f"{aim:.0f} s until the first data, then {xfer:.1f} s of transfer{speed}")
    return 0


# ----------------------------------------------------------------------- cli
def log(msg):
    print(f"modem: {msg}", file=sys.stderr, flush=True)


def do_encode(args):
    data = sys.stdin.buffer.read()
    total = frame_count(len(data), args.robust)
    secs = args.repeat * total * FRAME_LEN / FS + 1
    log(f"{len(data)} bytes, {total} frames x{args.repeat}, about {secs:.0f} s of audio")
    chunks = frames_for(data, args.repeat, args.robust)
    if args.wav:
        with wave.open(args.wav, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(FS)
            for chunk in chunks:
                w.writeframes(_to_pcm(chunk, args.volume))
    else:
        play(chunks, args.device, args.volume)
    log("sent")


def do_decode(args):
    rx = Receiver(log=None if args.quiet else log)
    source = read_wav(args.wav) if args.wav else record(args.device)
    if not args.wav:
        log("listening... (Ctrl-C to give up)")
    deadline = time.monotonic() + args.timeout if args.timeout else None
    try:
        for samples in source:
            rx.feed(samples)
            if rx.result is not None:
                break
            if deadline and time.monotonic() > deadline:
                log("timeout")
                break
    except KeyboardInterrupt:
        pass
    finally:
        source.close()
    if rx.result is None:
        miss = rx.missing()
        if miss is None:
            log("nothing received")
        else:
            shown = ", ".join(str(i + 1) for i in miss[:20]) + (" ..." if len(miss) > 20 else "")
            log(f"incomplete: missing {len(miss)} frame(s): {shown}. No output written.")
        return 1
    sys.stdout.buffer.write(rx.result)
    sys.stdout.buffer.flush()
    log(f"done: {len(rx.result)} bytes, SHA-256 verified, {rx.fixed} bytes repaired on the way")
    return 0


def main():
    ap = argparse.ArgumentParser(description="Send bytes as sound (speaker to microphone) or pictures (screen to camera).")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("-e", "--encode", action="store_true", help="stdin -> speaker (or screen)")
    mode.add_argument("-d", "--decode", action="store_true", help="microphone (or camera) -> stdout")
    ap.add_argument("--video", action="store_true",
                    help="use screen and camera instead of speaker and microphone")
    ap.add_argument("--colors", type=int, choices=(2, 4, 8), default=4,
                    help="video encode: colours per cell (default 4; decoder detects it)")
    ap.add_argument("--coarse", action="store_true",
                    help="video encode: cells twice as large, for low-resolution or distant cameras")
    ap.add_argument("--fps", type=float, default=15, help="video encode: pictures per second (default 15)")
    ap.add_argument("--camera", default="0",
                    help="video decode: camera index (default 0), or a video file or stream URL")
    ap.add_argument("--res", default="1280x720",
                    help="video decode: camera resolution used to find the screen (default 1280x720)")
    ap.add_argument("--zoom-res", default="1920x1080",
                    help="video decode: resolution to switch to when the screen is found but small "
                         "or hard to read (default 1920x1080)")
    ap.add_argument("--no-zoom", action="store_true", help="video decode: never switch resolution")
    ap.add_argument("--no-preview", action="store_true",
                    help="video decode: do not open the window that shows the camera's view for aiming")
    ap.add_argument("--wav", metavar="FILE", help="write/read a WAV file instead of using the sound card")
    ap.add_argument("--repeat", type=int, default=1, help="encode: send everything N times (default 1)")
    ap.add_argument("--robust", action="store_true",
                    help="encode: half speed, much more tolerant of echo and noise (decoder detects it)")
    ap.add_argument("--volume", type=float, default=1.0, help="encode: output scale 0..1 (default 1)")
    ap.add_argument("--timeout", type=float, default=0, help="decode: give up after this many seconds")
    ap.add_argument("--device", help="sound device (sounddevice name/index, or ALSA name)")
    ap.add_argument("--quiet", action="store_true", help="decode: no per-frame progress")
    args = ap.parse_args()
    if args.device and args.device.isdigit():
        args.device = int(args.device)
    if args.video:
        sys.exit(do_encode_video(args) if args.encode else do_decode_video(args))
    sys.exit(do_encode(args) if args.encode else do_decode(args))


if __name__ == "__main__":
    main()

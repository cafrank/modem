#!/usr/bin/env python3
"""Acoustic modem: bytes -> sound -> the same bytes, speaker to microphone.

    System 1 (start first):  python modem.py --decode > out.tgz
    System 2:                tar czf - dir | python modem.py --encode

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
"""
import argparse
import hashlib
import queue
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


def _make_gen():
    g = [1]                                   # highest power first
    for i in range(RS_T2):
        r = _EXP[i]
        nxt = g + [0]
        for j, c in enumerate(g):
            nxt[j + 1] ^= _mul(c, r)
        g = nxt
    return g


_GEN_LOG = GF_LOG[np.array(_make_gen()[1:])]  # all coefficients are non-zero
# _SYN_POW[i, j]: exponent of alpha^i raised to the power of byte j's position
_SYN_POW = (np.arange(RS_T2)[:, None] * (RS_N - 1 - np.arange(RS_N))[None, :]) % 255


def rs_encode(msg):
    """159 bytes -> 255-byte systematic codeword."""
    rem = np.zeros(RS_T2, dtype=np.int64)
    for b in msg:
        f = b ^ int(rem[0])
        rem[:-1] = rem[1:]
        rem[-1] = 0
        if f:
            rem ^= GF_EXP[_GEN_LOG + _LOG[f]]
    return bytes(msg) + bytes(rem.astype(np.uint8))


def _syndromes(cw):
    nz = np.nonzero(cw)[0]
    if nz.size == 0:
        return np.zeros(RS_T2, dtype=np.int64)
    terms = GF_EXP[(GF_LOG[cw[nz]][None, :] + _SYN_POW[:, nz]) % 255]
    return np.bitwise_xor.reduce(terms, axis=1)


def rs_decode(cw):
    """255 received bytes -> (159 message bytes, bytes fixed), or None."""
    cw = np.array(cw, dtype=np.int64)
    syn = _syndromes(cw)
    if not syn.any():
        return bytes(cw[:RS_K].astype(np.uint8)), 0
    s = syn.tolist()
    # Berlekamp-Massey; polynomials are lowest power first.
    c, b, ln, m, bb = [1], [1], 0, 1, 1
    for n in range(RS_T2):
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
    if ln > RS_T2 // 2:
        return None
    lam = c[: ln + 1]
    omega = [0] * RS_T2
    for i in range(RS_T2):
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
    if found != ln or _syndromes(cw).any():
        return None
    return bytes(cw[:RS_K].astype(np.uint8)), found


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
    ap = argparse.ArgumentParser(description="Send bytes as sound, speaker to microphone.")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("-e", "--encode", action="store_true", help="stdin -> speaker")
    mode.add_argument("-d", "--decode", action="store_true", help="microphone -> stdout")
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
    sys.exit(do_encode(args) if args.encode else do_decode(args))


if __name__ == "__main__":
    main()

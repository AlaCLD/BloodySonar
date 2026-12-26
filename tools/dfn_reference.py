"""Runs the original DeepFilterNet3 networks in onnxruntime, with the signal path of libDF around
them, and writes what comes out for a short noisy recording. The test in dsp/mic_tests.blood compares the
Blood version with it.

usage: python dfn_reference.py <folder with enc/erb_dec/df_dec.onnx> <speech, 48 kHz mono wav> <output file>
needs: numpy, onnxruntime, soundfile
"""
import sys
import numpy as np
import onnxruntime as ort
import soundfile as sf

RATE, SIZE, HOP = 48000, 960, 480
BANDS, DEEP, ORDER = 32, 96, 5  # bands of the mask, bins of the deep filter, and its length in frames
DELAY = 3 * HOP


def band_widths():
    """How many bins belong to each band (ERB scale, at least two)."""
    to_erb = lambda f: 9.265 * np.log1p(f / (24.7 * 9.265))
    to_hz = lambda e: 24.7 * 9.265 * (np.exp(e / 9.265) - 1)
    step = to_erb(RATE / 2) / BANDS
    out, last, over = [], 0, 0
    for i in range(1, BANDS + 1):
        edge = int(np.floor(to_hz(i * step) / (RATE / SIZE) + 0.5))
        n = edge - last - over
        over = max(2 - n, 0)
        out.append(max(n, 2))
        last = edge
    out[-1] += 1
    out[-1] -= max(sum(out) - (SIZE // 2 + 1), 0)
    return out


WIDTHS = band_widths()
BAND = np.repeat(np.arange(BANDS), WIDTHS)
WINDOW = np.sin(0.5 * np.pi * np.sin(0.5 * np.pi * (np.arange(SIZE) + 0.5) / HOP) ** 2).astype(np.float32)


def load(folder):
    quiet = ort.SessionOptions()
    quiet.log_severity_level = 3
    return {k: ort.InferenceSession(f"{folder}/{k}.onnx", quiet, providers=["CPUExecutionProvider"]) for k in ("enc", "erb_dec", "df_dec")}


def clean(nets, x):
    """Returns the cleaned sound, which comes out `DELAY` samples late, the SNR estimate and the mask."""
    frames = len(x) // HOP
    x = np.concatenate([np.zeros(HOP, np.float32), x[: frames * HOP]]).astype(np.float32)
    spec = np.stack([np.fft.rfft(x[t * HOP : t * HOP + SIZE] * WINDOW) for t in range(frames)]).astype(np.complex64) / SIZE

    # features: band levels and bins, both relative to their recent average
    keep = 0.99
    levels, level = np.zeros((frames, BANDS), np.float32), np.linspace(-60, -90, BANDS)
    bins, size = np.zeros((frames, DEEP), np.complex64), np.linspace(1e-3, 1e-4, DEEP)
    for t in range(frames):
        db = 10 * np.log10(np.bincount(BAND, np.abs(spec[t]) ** 2, BANDS) / WIDTHS + 1e-10)
        level = db * (1 - keep) + level * keep
        levels[t] = (db - level) / 40
        size = np.abs(spec[t, :DEEP]) * (1 - keep) + size * keep
        bins[t] = spec[t, :DEEP] / np.sqrt(size)

    enc = ["e0", "e1", "e2", "e3", "emb", "c0", "lsnr"]
    feed = {"feat_erb": levels[None, None], "feat_spec": np.stack([bins.real, bins.imag])[None].astype(np.float32)}
    e = dict(zip(enc, nets["enc"].run(enc, feed)))
    mask = nets["erb_dec"].run(["m"], {k: e[k] for k in ("emb", "e3", "e2", "e1", "e0")})[0][0, 0]
    taps = nets["df_dec"].run(["coefs"], {"emb": e["emb"], "c0": e["c0"]})[0][0].reshape(frames, DEEP, ORDER, 2)
    taps = taps[..., 0] + 1j * taps[..., 1]

    past = np.concatenate([np.zeros((ORDER - 1, SIZE // 2 + 1), np.complex64), spec])
    out = np.zeros((frames + 1) * HOP)
    for t in range(frames):
        y = past[t + 2] * mask[t][BAND]  # two frames back, so that the filter can look ahead
        y[:DEEP] = (past[t : t + ORDER, :DEEP].T * taps[t]).sum(1)
        out[t * HOP : t * HOP + SIZE] += np.fft.irfft(y * SIZE) * WINDOW
    return out[: frames * HOP].astype(np.float32), e["lsnr"][0, :, 0], mask


def add_noise(speech):
    """A room with a fan and somebody typing."""
    n, rng = len(speech), np.random.default_rng(5)
    t, f = np.arange(n) / RATE, np.fft.rfftfreq(n, 1 / RATE)
    pink = np.fft.irfft(np.fft.rfft(rng.standard_normal(n)) / np.sqrt(np.maximum(f, 40)), n)
    fan = sum(np.sin(2 * np.pi * h * 118 * t + h) / h for h in range(1, 9))
    keys = np.zeros(n)
    for at in np.arange(0.7, n / RATE - 0.1, 0.23):
        i = int((at + rng.uniform(-0.05, 0.05)) * RATE)
        k = min(2400, n - i)
        keys[i : i + k] += rng.standard_normal(k) * np.exp(-np.arange(k) / 260)
    return (speech + 0.010 * pink / pink.std() + 0.006 * fan / fan.std() + 0.05 * keys).astype(np.float32)


def si_sdr(ref, y):
    ref, y = ref - ref.mean(), y - y.mean()
    t = (y @ ref) / (ref @ ref) * ref
    return 10 * np.log10((t @ t) / ((y - t) @ (y - t)))


if __name__ == "__main__":
    folder, speech, target = sys.argv[1:4]
    nets = load(folder)
    x, rate = sf.read(speech, dtype="float32")
    assert rate == RATE and x.ndim == 1, "48 kHz, one channel"
    x = np.concatenate([np.zeros(RATE // 2, np.float32), x])
    x *= 0.25 / np.abs(x).max()
    noisy = add_noise(x)
    y, _, _ = clean(nets, noisy)
    a, b = RATE, len(y) - DELAY
    print(f"voice to noise before {si_sdr(x[a:b], noisy[a:b]):.2f} dB, after {si_sdr(x[a:b], y[a + DELAY:b + DELAY]):.2f} dB")

    # 0.6 s for the test, starting inside a word
    frames = 60
    piece = np.round(noisy[2 * RATE : 2 * RATE + frames * HOP] * 32767).astype("<i2")
    y, snr, mask = clean(nets, piece.astype(np.float32) / 32767)
    with open(target, "wb") as f:
        f.write(np.uint32(frames).tobytes() + piece.tobytes())
        for part in (snr, mask, y):
            f.write(part.astype("<f4").tobytes())

"""Classical speech clean-up: spectral gating with a noise profile taken from the pauses,
plus the ffmpeg filters that lift and even out the voices."""
import numpy as np

from .audio import SR, rms_db

EQ = "equalizer=f=2000:t=h:w=1000:g=6"  # presence boost, crisper consonants
LEVEL = "dynaudnorm=f=150:g=15"  # lifts quiet / far voices
SLOW_LEVEL = "dynaudnorm=f=200:g=21"  # same, slower, so the background does not pump
GATE = "agate=threshold=0.01:ratio=3:range=0.06:attack=5:release=150"  # under -40 dBFS: down up to 24 dB
LOUD = ("acompressor=threshold=0.1:ratio=3:attack=10:release=120:makeup=3,"
        "alimiter=limit=0.84:level=0:latency=1")  # loud and even, peaks stay under -1.5 dBFS


def hiss_gate(noise_db):
    """pushes the steady hiss down (up to 18 dB) before the voices are lifted, so the pauses
    stay quiet; it opens 2 dB under the measured noise level, so faint speech is left alone"""
    return f"agate=threshold={10 ** ((noise_db - 2) / 20):.5f}:ratio=3:range=0.125:attack=10:release=300"


def noise_profile(x, block_s=0.5, share=0.10):
    """the quietest 10% of half-second blocks (the pauses), joined into one clip"""
    n = int(block_s * SR)
    if len(x) < 4 * n:
        return None  # too short, noisereduce then uses the whole clip
    blocks = x[: len(x) // n * n].reshape(-1, n)
    rms = np.sqrt(np.mean(np.square(blocks, dtype=np.float64), axis=1))
    rms[rms < 1e-6] = np.inf  # skip digital silence
    pick = np.argsort(rms)[: max(4, int(len(blocks) * share))]
    pick = np.sort(pick[np.isfinite(rms[pick])])
    return blocks[pick].ravel() if len(pick) else None


def noise_level(x):
    """steady background level in dBFS, from the pauses"""
    noise = noise_profile(x)
    return rms_db(noise) if noise is not None else -50.0


def spectral_gate(x, strength=0.8):
    """stationary spectral gating (noisereduce); strength 0.8 takes the noise down about 14 dB"""
    import noisereduce as nr
    y = nr.reduce_noise(y=x, sr=SR, y_noise=noise_profile(x), stationary=True, prop_decrease=strength)
    return y.astype(np.float32)

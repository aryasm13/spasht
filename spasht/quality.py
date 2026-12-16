"""How clean and how loud: DNSMOS scores and level changes per kind of frame."""
import numpy as np

from .audio import SR, frame_db
from .models import fetch

WINDOW = int(9.01 * SR)  # DNSMOS looks at 9.01 s at a time
# polynomial fits from Microsoft's dnsmos_local.py (DNS Challenge), raw score -> MOS
FITS = {
    "SIG": np.poly1d([-0.08397278, 1.22083953, 0.0052439]),
    "BAK": np.poly1d([-0.13166888, 1.60915514, -0.39604546]),
    "OVRL": np.poly1d([-0.06766283, 1.11546468, 0.04602535]),
}


class DNSMOS:
    """Microsoft DNSMOS P.835: predicts listener ratings (1 to 5) without a clean reference.
    SIG = speech quality, BAK = background noise (higher = less noise), OVRL = overall."""

    def __init__(self, threads=4):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(fetch("dnsmos")), opts, providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0].name

    def __call__(self, x, hop_s=2):
        x = np.asarray(x, dtype=np.float32)
        while len(x) < WINDOW:  # short clips are repeated, as in the reference code
            x = np.concatenate([x, x])
        starts = range(0, len(x) - WINDOW + 1, hop_s * SR)
        segs = np.stack([x[s:s + WINDOW] for s in starts])
        raw = np.concatenate([self.session.run(None, {self.input: segs[i:i + 16]})[0]
                              for i in range(0, len(segs), 16)])
        return {k: float(np.mean(fit(raw[:, i]))) for i, (k, fit) in enumerate(FITS.items())}


def level_changes(before, after):
    """average change in dB for frames that were hiss, quiet speech or loud speech before"""
    a, b = frame_db(before), frame_db(after)
    k = min(len(a), len(b))
    a, d = a[:k], b[:k] - a[:k]

    def mean_in(lo, hi):
        pick = (a >= lo) & (a < hi)
        return float(np.mean(d[pick])) if pick.any() else float("nan")

    # bands fit these recordings: hiss floor near -52 dBFS, speech peaks near -20 dBFS
    return {"hiss": mean_in(-56, -50), "quiet": mean_in(-45, -35), "loud": mean_in(-30, -20)}

"""AI speech denoisers (DPDFNet, GTCRN), run on the CPU with sherpa-onnx."""
import numpy as np

from .audio import SR
from .models import fetch

DENOISERS = ["gtcrn", "dpdfnet8", "dpdfnet4", "dpdfnet2"]


class Denoiser:
    """GTCRN: ultra-light grouped temporal convolutional recurrent network (ICASSP 2024), 0.5 MB.
    DPDFNet: DeepFilterNet with dual-path RNN blocks (Ceva, 2025), the number = how many blocks.
    On my far-away phone recordings DPDFNet removed the speech itself, so GTCRN is the default.

    limit_db caps how far DPDFNet may turn anything down (0 = no cap)."""

    def __init__(self, name="gtcrn", limit_db=0.0, threads=4):
        import sherpa_onnx
        if name not in DENOISERS:
            raise ValueError(f"unknown denoiser {name!r}, pick one of {DENOISERS}")
        cfg = sherpa_onnx.OfflineSpeechDenoiserModelConfig(num_threads=threads)
        if name == "gtcrn":
            cfg.gtcrn.model = str(fetch(name))
        else:
            cfg.dpdfnet.model = str(fetch(name))
            cfg.dpdfnet.attenuation_limit_db = float(limit_db)
        self.model = sherpa_onnx.OfflineSpeechDenoiser(sherpa_onnx.OfflineSpeechDenoiserConfig(model=cfg))
        self.name, self.limit_db = name, limit_db

    def __call__(self, x):
        out = self.model.run(np.asarray(x, dtype=np.float32), SR)
        if out.sample_rate != SR:
            raise RuntimeError(f"{self.name} returned {out.sample_rate} Hz audio, expected {SR}")
        y = np.asarray(out.samples, dtype=np.float32)
        return np.pad(y, (0, max(0, len(x) - len(y))))[: len(x)]  # same length as the input

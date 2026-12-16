"""Marathi speech to text, and Marathi text to English. All models run locally."""
import re

import numpy as np

from .audio import SR
from .models import fetch, hf_snapshot

PIECE_S = 18  # piece length in seconds, cut at the quietest moment within +-4 s
UNCLEAR = {"marathi": "[अस्पष्ट]", "english": "[unclear]"}
HEADER = {
    "marathi": "{name} - मराठी उतारा (संगणकाने केलेला; [अस्पष्ट] = स्पष्ट ऐकू आले नाही)",
    "english": "{name} - English translation (machine-made; [unclear] = could not be made out)",
}


def pieces(x, target=PIECE_S, search=4.0):
    """(start, end) sample ranges of about `target` s, cut at the quietest 100 ms nearby"""
    n = SR // 10
    if len(x) < 2 * n:
        return [(0, len(x))]
    energy = np.convolve(np.mean(x[: len(x) // n * n].reshape(-1, n) ** 2, axis=1), np.ones(3) / 3, "same")
    cuts, t = [0], target
    while t < len(x) / SR - search:
        lo, hi = int((t - search) * 10), int((t + search) * 10)
        cuts.append((lo + int(np.argmin(energy[lo:hi]))) * n)
        t = cuts[-1] / SR + target
    cuts.append(len(x))
    return list(zip(cuts[:-1], cuts[1:]))


def tidy(text):
    """drop noise fragments: one-letter bits and bits that start with a vowel sign"""
    keep = [w for w in text.split()
            if (len(w) > 1 or w == "व") and not re.match(r"[ऀ-ःऺ-ॏ]", w)]
    return " ".join(keep)


def indicconformer():
    """AI4Bharat IndicConformer for Marathi (CTC, ONNX export by OpenVoiceOS), about 0.5 GB"""
    import onnx_asr
    model = onnx_asr.load_model("nemo-conformer-ctc", hf_snapshot("indicconformer"))
    return lambda audio: tidy(model.recognize(audio, sample_rate=SR))


def omnilingual(threads=4):
    """Meta Omnilingual ASR, CTC 1B v2 (int8), 1600+ languages, about 0.8 GB"""
    import sherpa_onnx
    folder = fetch("omnilingual")
    model = sherpa_onnx.OfflineRecognizer.from_omnilingual_asr_ctc(
        model=str(folder / "model.int8.onnx"), tokens=str(folder / "tokens.txt"), num_threads=threads)

    def recognize(audio):
        stream = model.create_stream()
        stream.accept_waveform(SR, np.asarray(audio, dtype=np.float32))
        model.decode_stream(stream)
        return tidy(stream.result.text)
    return recognize


ASR = {"indicconformer": indicconformer, "omnilingual": omnilingual}


def nllb():
    """Meta NLLB-200 distilled 600M, Marathi (mar_Deva) to English, about 2.5 GB"""
    import torch
    import transformers
    # load from the downloaded folder: by repo name, transformers starts a background download
    # of a converted copy (2.3 GB) and the program cannot exit until it is done
    path = hf_snapshot("nllb")
    tok = transformers.AutoTokenizer.from_pretrained(path, src_lang="mar_Deva")
    model = transformers.AutoModelForSeq2SeqLM.from_pretrained(path).eval()
    model.generation_config.max_length = None  # capped per batch below
    english = tok.convert_tokens_to_ids("eng_Latn")

    def translate(lines):
        out = []
        for i in range(0, len(lines), 8):
            batch = tok(lines[i:i + 8], return_tensors="pt", padding=True)
            limit = int(batch["input_ids"].shape[1] * 1.5) + 10  # English is never much longer
            with torch.no_grad():
                ids = model.generate(**batch, forced_bos_token_id=english, num_beams=4,
                                     max_new_tokens=limit, no_repeat_ngram_size=3)  # no looping lines
            out += [t.strip() for t in tok.batch_decode(ids, skip_special_tokens=True)]
        return out
    return translate


def clock(sample, srt=False):
    ms = int(round(sample / SR * 1000))
    h, m, s = ms // 3_600_000, ms // 60_000 % 60, ms // 1000 % 60
    if srt:
        return f"{h:02d}:{m:02d}:{s:02d},{ms % 1000:03d}"
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def write(out_dir, name, label, spans, texts):
    """name_label.txt (every piece, with times) and name_label.srt (subtitles, only pieces with words)"""
    base = out_dir / f"{name}_{label}"
    lines = [HEADER[label].format(name=name), ""]
    lines += [f"[{clock(a)} - {clock(b)}] {t or UNCLEAR[label]}" for (a, b), t in zip(spans, texts)]
    base.with_suffix(".txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    cues = [(a, b, t) for (a, b), t in zip(spans, texts) if t]
    srt = [f"{i}\n{clock(a, True)} --> {clock(b, True)}\n{t}\n" for i, (a, b, t) in enumerate(cues, 1)]
    base.with_suffix(".srt").write_text("\n".join(srt), encoding="utf-8")
    return [base.with_suffix(".txt"), base.with_suffix(".srt")]

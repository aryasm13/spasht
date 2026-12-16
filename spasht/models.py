"""Model files: downloaded once into a cache folder, after that everything runs offline."""
import os
import shutil
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

# plain HTTPS downloads from the Hugging Face hub; the Xet route kept stalling on my network
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

CACHE = Path(os.environ.get("SPASHT_CACHE", Path.home() / ".cache" / "spasht"))

SHERPA = "https://github.com/k2-fsa/sherpa-onnx/releases/download"
FILES = {
    # speech enhancement (ONNX exports from the sherpa-onnx project)
    "dpdfnet8": f"{SHERPA}/speech-enhancement-models/dpdfnet8.onnx",
    "dpdfnet4": f"{SHERPA}/speech-enhancement-models/dpdfnet4.onnx",
    "dpdfnet2": f"{SHERPA}/speech-enhancement-models/dpdfnet2.onnx",
    "gtcrn": f"{SHERPA}/speech-enhancement-models/gtcrn_simple.onnx",
    # speech quality (Microsoft DNSMOS P.835)
    "dnsmos": "https://github.com/microsoft/DNS-Challenge/raw/master/DNSMOS/DNSMOS/sig_bak_ovr.onnx",
    # speech recognition, 1600+ languages (Meta Omnilingual ASR, CTC 1B v2, int8)
    "omnilingual": f"{SHERPA}/asr-models/sherpa-onnx-omnilingual-asr-1600-languages-1B-ctc-v2-int8-2026-02-05.tar.bz2",
}
HF_REPOS = {
    "indicconformer": ("OpenVoiceOS-Model-Exports/ai4bharat-indicconformer-mr-onnx",
                       ["config.json", "vocab.txt", "model.onnx", "model.onnx_data"]),
    "nllb": ("facebook/nllb-200-distilled-600M",
             ["config.json", "generation_config.json", "special_tokens_map.json", "tokenizer.json",
              "tokenizer_config.json", "sentencepiece.bpe.model", "pytorch_model.bin"]),
}


def _download(url, dest, tries=30):
    """download with resume, so a dropped connection does not start a big file over"""
    part = dest.with_name(dest.name + ".part")
    for attempt in range(1, tries + 1):
        have = part.stat().st_size if part.exists() else 0
        headers = {"User-Agent": "spasht"}
        if have:
            headers["Range"] = f"bytes={have}-"
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as r:
                if have and r.status != 206:  # server sent the whole file again
                    have = 0
                size = r.headers.get("Content-Range", "").rpartition("/")[2] or r.headers.get("Content-Length")
                total = int(size) if size and size.isdigit() else None
                with open(part, "ab" if have else "wb") as f:
                    shutil.copyfileobj(r, f, 1 << 20)
            if total is not None and part.stat().st_size != total:
                raise IOError(f"got {part.stat().st_size} of {total} bytes")
            part.replace(dest)
            return dest
        except Exception as e:
            print(f"  download try {attempt} failed ({type(e).__name__}), retrying ...", file=sys.stderr)
            time.sleep(min(60, 3 * attempt))
    raise RuntimeError(f"could not download {url}")


def fetch(name):
    """local path of a model file (or unpacked model folder), downloading it the first time"""
    url = FILES[name]
    file = CACHE / url.rsplit("/", 1)[1]
    if file.name.endswith(".tar.bz2"):
        folder = CACHE / file.name.removesuffix(".tar.bz2")
        if folder.is_dir():
            return folder
        CACHE.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {name} ({file.name}), first run only ...")
        _download(url, file)
        # unpack next to the cache and move into place at the end, so a half-unpacked
        # folder is never mistaken for a finished one
        tmp = CACHE / f".unpack-{name}"
        shutil.rmtree(tmp, ignore_errors=True)
        safe = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}
        with tarfile.open(file) as t:
            t.extractall(tmp, **safe)
        (tmp / folder.name).replace(folder)
        shutil.rmtree(tmp, ignore_errors=True)
        file.unlink()
        return folder
    if not file.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {name} ({file.name}), first run only ...")
        _download(url, file)
    return file


def hf_snapshot(name):
    """local folder of a Hugging Face model, only the files that are needed"""
    from huggingface_hub import snapshot_download
    repo, files = HF_REPOS[name]
    return snapshot_download(repo, allow_patterns=files)

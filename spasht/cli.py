"""python -m spasht enhance | transcribe | compare  FILES ..."""
import argparse
import sys
import time
from pathlib import Path

from . import audio
from .denoise import DENOISERS
from .enhance import MIX

DEFAULT_DENOISER = "gtcrn"
NAMES = {"original": "original", "none": "spectral gating", "gtcrn": "GTCRN"}


def _denoiser(name, args):
    if name in ("none", "original"):
        return None
    from .denoise import Denoiser
    return Denoiser(name, args.limit, args.threads)


def cmd_enhance(args):
    from .enhance import VERSIONS, enhance
    denoiser = _denoiser(args.denoiser, args)
    for i, f in enumerate(args.files, 1):
        start = time.time()
        x = audio.load(f)
        print(f"[{i}/{len(args.files)}] {f.name} ({audio.length(x)})")
        for name, y in enhance(x, denoiser, args.mix).items():
            out = args.out / f"{f.stem}_{name}.wav"
            audio.save(out, y)
            print(f"  saved {out}")
        print(f"  done in {time.time() - start:.0f} s")
    print("\n" + "\n".join(f"{k}: {v}" for k, v in VERSIONS.items()))


def cmd_transcribe(args):
    from .enhance import asr_input
    from .transcribe import ASR, UNCLEAR, clock, nllb, pieces, write
    denoiser = _denoiser(args.denoiser, args)
    print(f"Loading {args.asr} ...")
    to_marathi = ASR[args.asr]()
    to_english = None
    if not args.marathi_only:
        print("Loading NLLB-200 for English ...")
        to_english = nllb()
    for i, f in enumerate(args.files, 1):
        start = time.time()
        x = asr_input(audio.load(f), denoiser, args.mix)
        spans = pieces(x)
        print(f"\n[{i}/{len(args.files)}] {f.name} ({audio.length(x)}, {len(spans)} pieces)")
        marathi = []
        for a, b in spans:
            marathi.append(to_marathi(x[a:b]))
            print(f"  [{clock(a)}] {marathi[-1] or UNCLEAR['marathi']}")
        written = write(args.out, f.stem, "marathi", spans, marathi)
        if to_english:
            heard = [t for t in marathi if t]
            english = iter(to_english(heard) if heard else [])
            written += write(args.out, f.stem, "english", spans, [next(english) if t else "" for t in marathi])
        print(f"  {sum(1 for t in marathi if t)} of {len(spans)} pieces had words, {time.time() - start:.0f} s")
        print("  saved " + ", ".join(p.name for p in written))


def cmd_compare(args):
    """front ends side by side on the same files: DNSMOS, level changes and words the ASR finds"""
    import numpy as np
    from .enhance import asr_input, enhance
    from .quality import DNSMOS, level_changes
    from .transcribe import ASR, pieces

    mos = DNSMOS(args.threads)
    xs = [audio.load(f) for f in args.files]
    inputs = {}  # what the speech model would hear, per front end
    print(f"{'front end':16s} {'version':12s} {'SIG':>5s} {'BAK':>5s} {'OVRL':>5s} "
          f"{'hiss':>6s} {'quiet':>6s} {'loud':>6s}   (dB change against the original)")
    for front in ["original", *args.denoisers]:
        start = time.time()
        den = _denoiser(front, args)
        rows = {}
        for x in xs:
            outs = {"as recorded": x} if front == "original" else enhance(x, den, args.mix)
            for version, y in outs.items():
                rows.setdefault(version, []).append([*mos(y).values(), *level_changes(x, y).values()])
        if not args.no_asr:
            inputs[front] = [x if front == "original" else asr_input(x, den, args.mix) for x in xs]
        for version, r in rows.items():
            m = np.mean(r, axis=0)
            print(f"{NAMES.get(front, front):16s} {version:12s} {m[0]:5.2f} {m[1]:5.2f} {m[2]:5.2f} "
                  f"{m[3]:+6.1f} {m[4]:+6.1f} {m[5]:+6.1f}   {time.time() - start:.0f} s")

    if inputs:
        print(f"\nwords found by {args.asr}, same pieces for every input")
        asr = ASR[args.asr]()
        spans = [pieces(x) for x in xs]  # cut once, on the original
        for front, zs in inputs.items():
            texts = [asr(z[a:b]) for z, sp in zip(zs, spans) for a, b in sp]
            print(f"{NAMES.get(front, front):16s} {sum(len(t.split()) for t in texts):5d} words, "
                  f"{sum(1 for t in texts if t)} of {len(texts)} pieces with words")


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    p = argparse.ArgumentParser(prog="spasht", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    def common(sp, single=True):
        sp.add_argument("files", nargs="+", type=Path, help="audio or video files")
        if single:
            sp.add_argument("--out", type=Path, default=Path("outputs"), help="output folder (default: outputs)")
            sp.add_argument("--denoiser", default=DEFAULT_DENOISER, choices=[*DENOISERS, "none"],
                            help=f"AI denoiser, or none for spectral gating only (default: {DEFAULT_DENOISER})")
        sp.add_argument("--mix", type=float, default=MIX,
                        help=f"share of the AI denoiser in all_voices and the speech-model input (default: {MIX})")
        sp.add_argument("--limit", type=float, default=0.0, help="DPDFNet attenuation limit in dB (0 = none)")
        sp.add_argument("--threads", type=int, default=4)

    sp = sub.add_parser("enhance", help="write the all_voices and main_voices versions of each file")
    common(sp)
    sp.set_defaults(run=cmd_enhance)

    sp = sub.add_parser("transcribe", help="Marathi transcript (.txt + .srt) and an English translation")
    common(sp)
    sp.add_argument("--asr", default="indicconformer", choices=["indicconformer", "omnilingual"])
    sp.add_argument("--marathi-only", action="store_true", help="skip the English translation")
    sp.set_defaults(run=cmd_transcribe)

    sp = sub.add_parser("compare", help="score front ends on the same files (DNSMOS, levels, ASR words)")
    common(sp, single=False)
    sp.add_argument("--denoisers", nargs="+", default=["none", "gtcrn"], choices=[*DENOISERS, "none"])
    sp.add_argument("--asr", default="indicconformer", choices=["indicconformer", "omnilingual"])
    sp.add_argument("--no-asr", action="store_true", help="skip the word count (faster)")
    sp.set_defaults(run=cmd_compare)

    args = p.parse_args(argv)
    missing = [str(f) for f in args.files if not f.exists()]
    if missing:
        sys.exit(f"missing file(s): {', '.join(missing)}")
    if getattr(args, "out", None):
        args.out.mkdir(parents=True, exist_ok=True)
    args.run(args)


if __name__ == "__main__":
    main()

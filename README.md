# Spasht

*स्पष्ट (spasht) = clear, in Marathi and Hindi.*

**Live demo: [spasht-aryasm13.streamlit.app](https://spasht-aryasm13.streamlit.app)**: upload audio or video, get the speech back clearer.

Clearer, louder speech from faint audio and video recordings, plus a Marathi transcript with an English translation.
Classical signal processing and free AI models, all running on a CPU. Upload a file in the web app, or run it
locally so the recordings never leave the machine.

## Why I built this

I had three iPhone videos (about 5 minutes each) of a conversation in Marathi that my parents needed to follow.
The phone was far from the people talking, so the voices are faint, a steady room hiss sits under everything, and the
audio track is only 8 kHz mono AAC. Turning the volume up just made the hiss louder, and a slowed-down copy did not help.

What I wanted:

- speech that is easy to follow by ear, with nothing that could change the words (no generative "restoration")
- a transcript with timestamps, to find the parts that matter
- everything local and free, because these are private family recordings

## What the recordings looked like

- 8 kHz AAC: there is nothing above 4 kHz, so I work at 16 kHz and lose nothing.
- The hiss is steady at about -52 dBFS. Near voices peak around -20 dBFS, far voices sit at -45 to -35 dBFS,
  only 7 to 17 dB above the hiss.
- So the real problem is faint speech more than loud noise: far voices need about +16 dB, and the hiss must not
  come up with them.

## Pipeline

```
video ─ ffmpeg: 16 kHz mono, high-pass 250 Hz, low-pass 4.5 kHz
  ├─ soft clean-up: 50% GTCRN (AI denoiser) + 50% spectral gating
  │    ├─ all_voices: hiss gate 2 dB under the noise floor ─ +6 dB at 2 kHz ─ slow leveling ─ compressor ─ limiter
  │    └─ transcript: +6 dB at 2 kHz ─ fast leveling ─ compressor ─ limiter ─ 18 s pieces cut at quiet moments
  │                   ─ IndicConformer (Marathi) ─ NLLB-200 (English)
  └─ strong clean-up: GTCRN
       └─ main_voices: +6 dB at 2 kHz ─ fast leveling ─ gate under -40 dBFS ─ compressor ─ limiter
```

- **Spectral gating:** noisereduce in stationary mode, with the noise profile taken from the quietest 10% of
  half-second blocks (the pauses). At 80% strength it takes the steady hiss down by about 14 dB.
- **GTCRN:** a tiny speech-enhancement network (0.5 MB) run with sherpa-onnx. It cleans 5 minutes of audio in
  about 22 s on my laptop (Ryzen 5 5625U, no GPU).
- **Hiss gate before leveling:** it opens 2 dB under the measured hiss, so faint speech passes, and the pauses do
  not get pumped up by the leveler that follows.
- **Leveling:** ffmpeg `dynaudnorm` lifts quiet passages by up to 20 dB. The slow setting for all_voices
  (200 ms frames, 21-frame window) keeps the background from breathing.
- **Compressor and limiter:** even, loud speech with sample peaks under -1.5 dBFS (true peaks under -0.3 dBFS).
  Every version comes out at about -14 LUFS.
- With `--denoiser none` everything is classical DSP: spectral gating at 80% (soft) and 100% (strong).

## Results

Measured on my three recordings (15 minutes in all, 52 pieces of about 18 s for the speech model).

**Listening versions.** DNSMOS is Microsoft's P.835 model that predicts how listeners would rate a clip from 1 to 5:
SIG = speech, BAK = background (higher = less noise), OVRL = overall. The last three columns are the average
change in dB for 50 ms frames that were hiss (-56 to -50 dBFS), quiet speech (-45 to -35) or loud speech
(-30 to -20) in the original. In bold: what the code does now.

| Version | Clean-up | SIG | BAK | OVRL | Hiss | Quiet speech | Loud speech |
|---|---|---|---|---|---|---|---|
| original | none | 1.53 | 1.47 | 1.29 | 0 | 0 | 0 |
| all_voices | spectral gating | 1.83 | 1.95 | 1.52 | -1.2 | +15.9 | +11.7 |
| all_voices | GTCRN only | 2.26 | 3.30 | 1.94 | -20.4 | +5.3 | +6.8 |
| **all_voices** | **50% GTCRN + 50% spectral gating** | **2.17** | **2.46** | **1.75** | **-8.1** | **+14.3** | **+11.5** |
| main_voices | spectral gating | 2.15 | 2.71 | 1.71 | -19.9 | +17.2 | +12.3 |
| **main_voices** | **GTCRN** | **2.21** | **3.40** | **1.92** | **-24.3** | **+5.6** | **+7.3** |

GTCRN alone gives the cleanest background, but it also turns the faint far voices down (+5 dB instead of +16 dB),
and those were the voices my parents needed to hear. Mixing it half and half with spectral gating keeps almost all
of the voice lift and still takes the hiss down 7 dB more, and all three DNSMOS scores go up.
The loud-speech column is lower for GTCRN most likely because it also removes room noise inside those frames:
the integrated loudness is about the same for every version (-13.4 to -14.7 LUFS).

**Speech model input.** IndicConformer on the same 52 pieces for every input. There is no reference transcript,
so the word count is only a proxy, and I also read the pieces side by side.

| Input to the speech model | Words | Pieces with words |
|---|---|---|
| original (band-limited only) | 247 | 42 of 52 |
| spectral gating + leveling | 227 | 44 of 52 |
| GTCRN + leveling | 236 | 34 of 52 |
| **50% GTCRN + 50% spectral gating + leveling** | **288** | **46 of 52** |

Piece by piece the blend is not better everywhere: against the unprocessed audio it has more words in 27 pieces and
fewer in 18, and it fills 8 pieces the unprocessed audio left empty while leaving 4 empty that had a word or a few.
In the ones I read, the pieces it fills are faint passages, and in some louder passages the unprocessed audio gave
the better line. GTCRN alone leaves the most pieces empty, the same faint-voice problem as above.

**Speech models.** On the original audio, Meta's Omnilingual ASR (CTC 1B v2) found 107 words in 26 pieces against
247 words in 42 pieces for IndicConformer. The CTC model is not told the language, and on this audio it wrote some
Marathi in Bengali or Latin script. IndicConformer only knows Marathi, which helps a lot here.

## What worked and what did not

- **Lifting before cleaning did not work.** Plain volume or leveling lifts the hiss with the voices
  (an early version: hiss +13 dB, quiet speech +18 dB, so only 5 dB more contrast).
- **ffmpeg `afftdn` (nf=-25)** turned quiet speech down by 7 to 12 dB, because the far voices are barely above the
  hiss. Spectral gating with a noise profile from the pauses kept them.
- **Gate placement matters.** A gate after the leveler cut faint words: the speech model found half as many words.
  A gate set just under the measured hiss, before the leveler, keeps the pauses quiet and leaves speech alone.
- **DPDFNet deleted the speech.** DPDFNet (2025) is the newer and much bigger model (10 to 15 MB against 0.5 MB),
  and it works fine on the sherpa-onnx test clip, but on my recordings DPDFNet-2 turned the loudest 20 s of speech
  in each file down by 65 to 68 dB, and DPDFNet-8 was no better. Filling the empty 4 to 8 kHz band with faint noise
  did not change that. My guess: distant speech in a room, through an 8 kHz AAC codec, looks like noise to it.
  GTCRN kept the speech, so GTCRN it is.
- **Whisper large-v3** made up fluent Hindi-like sentences and repeated loops on the faint parts. The CTC models
  (IndicConformer, Omnilingual) only write what they hear, which is what I want here.
- **Precision matters for faint speech:** the int8 IndicConformer found about 3 times fewer words than the fp32 one.
- **NLLB repeated phrases in loops** on broken Marathi input until I added `no_repeat_ngram_size=3` and a length cap.
- **A slowed-down copy** (0.8× with the pitch kept) did not help, so I dropped it.

## Limits

- The transcripts are rough: many pieces have only a few words, and the English translation of broken fragments
  can be odd. I use them as an index, to find the moment and then listen to it in all_voices.
- No reference transcript exists for these recordings, so the transcription numbers are word counts, not error rates.
- DNSMOS was trained on 16 kHz full-band speech, so every score here is low in absolute terms; I only use it to compare
  versions of the same recordings.

## Models

All free, all run locally on the CPU after a one-time download into `~/.cache/spasht`
(Hugging Face models go to the usual Hugging Face cache).

| Stage | Model | From | License | Size |
|---|---|---|---|---|
| Denoiser | [GTCRN](https://github.com/Xiaobin-Rong/gtcrn), grouped temporal convolutional recurrent network | Rong et al., ICASSP 2024 | MIT | 0.5 MB |
| Denoiser (tested) | [DPDFNet](https://github.com/ceva-ip/DPDFNet) 2 / 4 / 8, DeepFilterNet with dual-path RNN blocks | Ceva, 2025 | Apache-2.0 | 10 to 15 MB |
| Quality score | [DNSMOS P.835](https://github.com/microsoft/DNS-Challenge/tree/master/DNSMOS) | Microsoft | CC-BY-4.0 | 1.2 MB |
| Marathi speech to text | [IndicConformer, Marathi](https://huggingface.co/ai4bharat/indicconformer_stt_mr_hybrid_rnnt_large) ([ONNX export](https://huggingface.co/OpenVoiceOS-Model-Exports/ai4bharat-indicconformer-mr-onnx)) | AI4Bharat | MIT | 0.5 GB |
| Speech to text (compared) | [Omnilingual ASR](https://github.com/facebookresearch/omnilingual-asr) CTC 1B v2, int8, 1600+ languages | Meta FAIR, 2025 | Apache-2.0 | 1 GB |
| Marathi to English | [NLLB-200 distilled 600M](https://huggingface.co/facebook/nllb-200-distilled-600M) | Meta | CC-BY-NC-4.0 | 2.5 GB |

The denoisers and Omnilingual ASR run through [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx), IndicConformer
through [onnx-asr](https://github.com/istupakov/onnx-asr), NLLB through Hugging Face transformers. NLLB-200 is
licensed for non-commercial use only.

## Web app

Live at **https://spasht-aryasm13.streamlit.app** (Streamlit Community Cloud, free tier; if it has been idle it
takes a minute to wake up). `app.py` is a small Streamlit site: upload any audio or video file (up to 15 minutes), pick *All voices* or
*Main voices*, and download the clear audio, plus the video with the clear sound put back in (the picture is copied,
not re-encoded). It only runs the enhancement, which needs no big models (the AI denoiser is 0.5 MB), so it fits on
the free tier of Streamlit Community Cloud (`requirements.txt` and `packages.txt` are for that).

```
pip install -e ".[app]"
streamlit run app.py
```

## Setup

Python 3.10 or newer, and ffmpeg on the PATH (or `pip install imageio-ffmpeg`). I run it on Windows 11 with
Python 3.14, CPU only.

```
pip install -e ".[transcribe,dev]"    # or just  pip install -e .  for enhancement only
```

The first run downloads the models (about 3 GB with the translation model, 0.5 GB without it).

## Usage

```
python -m spasht enhance IMG_5747.MOV IMG_5748.MOV        # outputs/IMG_5747_all_voices.wav, ..._main_voices.wav
python -m spasht transcribe IMG_5747.MOV                   # outputs/IMG_5747_marathi.txt/.srt, ..._english.txt/.srt
python -m spasht transcribe IMG_5747.MOV --marathi-only
python -m spasht enhance IMG_5747.MOV --denoiser none      # spectral gating only, no AI
python -m spasht compare IMG_5747.MOV IMG_5748.MOV IMG_5749.MOV   # main rows of the results tables
python -m pytest                                             # quick checks on synthetic audio
```

On my laptop, per 5-minute recording: `enhance` takes about 40 s and `transcribe` about 2.5 minutes. `compare`
on all three recordings takes about 17 minutes. Any audio or video file that ffmpeg can read works. The `.srt` files are subtitles: open the video in VLC and drag
the `.srt` onto it. In the `.txt` files every 18 s piece gets a line with its time, and `[अस्पष्ट]` / `[unclear]`
marks pieces where nothing could be made out.

## Repo structure

```
app.py            the web app (Streamlit)
spasht/
  audio.py        ffmpeg in and out, levels
  dsp.py          noise profile from the pauses, spectral gating, filter chains
  denoise.py      GTCRN and DPDFNet through sherpa-onnx
  enhance.py      the two listening versions and the speech-model input
  quality.py      DNSMOS and level changes per kind of frame
  transcribe.py   18 s pieces, IndicConformer / Omnilingual ASR, NLLB, .txt and .srt
  models.py       model downloads (with resume) and cache
  cli.py          enhance / transcribe / compare
tests/
  test_signal.py  checks on synthetic speech, hiss and video
  test_models.py  model download and unpacking
```

## Privacy

My recordings, the cleaned audio and the transcripts are not in this repo (see `.gitignore`). Run locally, nothing
is uploaded anywhere: every model runs on the machine. The web app processes an upload on its server and deletes it
right after.

"""Spasht web app: upload audio or video, get the speech back clearer.  streamlit run app.py"""
import tempfile
from pathlib import Path

import streamlit as st

from spasht import audio
from spasht.enhance import VERSIONS, enhance

MAX_MINUTES = 15
TYPES = ["mp3", "wav", "m4a", "aac", "ogg", "opus", "flac", "amr", "mp4", "mov", "mkv", "webm", "avi", "3gp"]

st.set_page_config(page_title="Spasht: clearer speech", page_icon="🔊", layout="centered")


@st.cache_resource
def denoiser():
    from spasht.denoise import Denoiser
    return Denoiser("gtcrn", threads=2)


def clean(path, use_ai):
    x = audio.load(path)
    if len(x) < audio.SR:
        raise ValueError("The file has less than a second of audio.")
    if len(x) > MAX_MINUTES * 60 * audio.SR:
        raise ValueError(f"Please upload at most {MAX_MINUTES} minutes; this one is {audio.length(x)}.")
    return x, enhance(x, denoiser() if use_ai else None)


st.title("Spasht")
st.write("Upload a recording where the voices are faint or buried in hiss. Spasht lifts the voices and turns the "
         "background down, without changing any words: classical signal processing plus a small AI denoiser "
         "(GTCRN). Works best on speech; the result is 16 kHz mono, which is all speech needs.")

up = st.file_uploader("Audio or video file", type=TYPES)
version = st.radio("Version", list(VERSIONS), horizontal=True,
                   format_func=lambda v: {"all_voices": "All voices (recommended)", "main_voices": "Main voices"}[v],
                   help="All voices lifts even far-away voices. Main voices removes almost all background, "
                        "but faint far-away voices get quieter too.")
st.caption(VERSIONS[version])
use_ai = st.toggle("Use the AI denoiser", value=True, help="Off = classical spectral gating only")

if up is not None and st.button("Make it clearer", type="primary"):
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / f"input{Path(up.name).suffix.lower()}"
        src.write_bytes(up.getbuffer())
        stem = Path(up.name).stem
        try:
            with st.spinner("Cleaning ... about a minute for 5 minutes of audio"):
                x, outs = clean(src, use_ai)
                wav = Path(tmp) / f"{stem}_{version}.wav"
                audio.save(wav, outs[version])
                video = None
                if audio.has_video(src):
                    for ext in (".mp4", ".mkv"):  # some codecs only fit in mkv
                        try:
                            video = audio.mux(src, wav, Path(tmp) / f"{stem}_clear{ext}")
                            break
                        except RuntimeError:
                            video = None
        except Exception as e:
            st.error(f"Could not process this file: {e}")
            st.stop()

        st.success(f"Done: {audio.length(x)} of audio.")
        st.subheader("Before")
        st.audio(x, sample_rate=audio.SR)
        st.subheader("After")
        st.audio(wav.read_bytes(), format="audio/wav")
        st.download_button("Download clear audio (.wav)", wav.read_bytes(), file_name=wav.name, mime="audio/wav",
                           on_click="ignore")
        if video is not None:
            st.download_button(f"Download video with clear sound ({video.suffix})", video.read_bytes(),
                               file_name=video.name, mime="video/mp4" if video.suffix == ".mp4" else "video/x-matroska",
                               on_click="ignore")

st.divider()
st.caption("Files are processed on the server and deleted right after. "
           "Code: github.com/aryasm13/spasht")

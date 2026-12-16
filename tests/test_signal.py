"""Quick checks on synthetic audio (no model downloads)."""
import shutil

import numpy as np
import pytest
from scipy.signal import butter, sosfilt

from spasht.audio import SR, ffilter, frame_db, rms_db
from spasht.dsp import LOUD, noise_profile, spectral_gate
from spasht.transcribe import clock, pieces, tidy

rng = np.random.default_rng(0)


def speech_like(seconds=60, noise_db=-52):
    """speech-band noise bursts with pauses, over steady hiss"""
    t = np.arange(int(seconds * SR)) / SR
    voice = sosfilt(butter(4, [300, 3400], "bandpass", fs=SR, output="sos"), rng.normal(0, 1, len(t)))
    on = np.sin(2 * np.pi * 0.25 * t) > 0.3  # talking about 40% of the time
    hiss = rng.normal(0, 10 ** (noise_db / 20), len(t))
    return (0.05 * voice * on + hiss).astype(np.float32), on


def test_noise_profile_comes_from_the_pauses():
    x, on = speech_like()
    profile = noise_profile(x)
    assert abs(rms_db(profile) - rms_db(x[~on])) < 1.5


def test_spectral_gate_lowers_hiss_not_voice():
    x, on = speech_like()
    y = spectral_gate(x, 0.8)
    assert rms_db(y[~on]) < rms_db(x[~on]) - 8  # hiss down
    assert abs(rms_db(y[on]) - rms_db(x[on])) < 1.5  # voice kept


def test_pieces_cover_everything():
    x, _ = speech_like(95)
    spans = pieces(x)
    assert spans[0][0] == 0 and spans[-1][1] == len(x)
    assert all(a < b for a, b in spans)
    assert all(b == c for (_, b), (c, _) in zip(spans, spans[1:]))  # no gaps, no overlaps
    assert max(b - a for a, b in spans) <= 23 * SR


def test_tidy_drops_fragments():
    assert tidy("ा क आपण ं व जर") == "आपण व जर"


def test_clock():
    assert clock(SR * 75) == "01:15"
    assert clock(SR * 3725.5, srt=True) == "01:02:05,500"


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_limiter_keeps_peaks_down_and_length():
    x, _ = speech_like(20)
    y = ffilter(x * 15, LOUD)  # driven well past full scale
    assert abs(len(y) - len(x)) < SR // 100
    assert np.max(np.abs(y)) <= 0.85
    assert frame_db(y).max() < 0


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
@pytest.mark.parametrize("denoiser", [None, lambda x: 0.5 * x])  # spectral gating only, and a stand-in AI denoiser
def test_enhance_keeps_length_and_headroom(denoiser):
    from spasht.enhance import asr_input, enhance
    x, on = speech_like(30)
    outs = enhance(x, denoiser)
    assert set(outs) == {"all_voices", "main_voices"}
    for y in [*outs.values(), asr_input(x, denoiser)]:
        assert abs(len(y) - len(x)) < SR // 100
        assert np.max(np.abs(y)) <= 0.85
        assert rms_db(y[on]) > rms_db(x[on]) + 6  # voices come up


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_video_gets_the_clean_audio(tmp_path):
    import subprocess
    from spasht.audio import has_video, load, mux, save
    clip = tmp_path / "clip.mp4"
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=160x120:rate=10",
                    "-f", "lavfi", "-i", "sine=frequency=440", "-t", "3", "-c:v", "libx264", "-c:a", "aac",
                    str(clip)], check=True)
    sound = tmp_path / "sound.wav"
    save(sound, load(clip) * 0.5)
    assert has_video(clip) and not has_video(sound)
    out = mux(clip, sound, tmp_path / "out.mp4")
    assert has_video(out) and abs(len(load(out)) - 3 * SR) < SR // 5

"""Reading, filtering and writing audio with ffmpeg."""
import shutil
import subprocess

import numpy as np
import soundfile as sf

SR = 16000  # the phone audio here is 8 kHz, so 16 kHz keeps all of it


def find_ffmpeg():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
    except ImportError:
        raise SystemExit("ffmpeg not found: install it, or run  pip install imageio-ffmpeg")
    return imageio_ffmpeg.get_ffmpeg_exe()


def _ffmpeg(args, data=None):
    cmd = [find_ffmpeg(), "-hide_banner", "-loglevel", "error", "-nostdin", *args]
    r = subprocess.run(cmd, input=data, capture_output=True)
    if r.returncode != 0:
        raise RuntimeError("ffmpeg failed:\n" + r.stderr.decode("utf-8", "replace").strip())
    return r.stdout


def load(path, band="highpass=f=250,lowpass=f=4500"):
    """first audio track of any audio or video file, as 16 kHz mono float32"""
    # resample first: with -ar the resampling happens after the filters, so a 4500 Hz
    # low-pass would run on the 8 kHz signal
    chain = f"aresample={SR}" + (f",{band}" if band else "")
    out = _ffmpeg(["-i", str(path), "-map", "0:a:0", "-vn", "-af", chain, "-ac", "1", "-f", "f32le", "-"])
    return np.frombuffer(out, dtype=np.float32).copy()


def ffilter(x, chain):
    """run an ffmpeg audio filter chain on a 16 kHz mono signal"""
    args = ["-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "-", "-af", chain, "-f", "f32le", "-"]
    out = _ffmpeg(args, x.astype(np.float32).tobytes())
    return np.frombuffer(out, dtype=np.float32).copy()


def has_video(path):
    """True if the file has a real video track (not just cover art)"""
    r = subprocess.run([find_ffmpeg(), "-hide_banner", "-nostdin", "-i", str(path)], capture_output=True)
    info = r.stderr.decode("utf-8", "replace")
    return any("Video:" in line and "attached pic" not in line for line in info.splitlines())


def mux(video, wav, out):
    """the video with its sound replaced by the cleaned audio; the picture is copied, not re-encoded"""
    _ffmpeg(["-y", "-i", str(video), "-i", str(wav), "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy",
             "-c:a", "aac", "-b:a", "128k", "-shortest", "-movflags", "+faststart", str(out)])
    return out


def save(path, x):
    sf.write(str(path), np.clip(x, -1, 1), SR, subtype="PCM_16")


def db(x):
    return 20 * np.log10(max(float(x), 1e-10))


def rms_db(x):
    return db(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) if len(x) else -200.0


def frame_db(x, n=800):
    """level of each 50 ms frame in dBFS"""
    k = len(x) // n
    return 10 * np.log10(np.mean(np.square(x[: k * n].reshape(k, n), dtype=np.float64), axis=1) + 1e-20)


def length(x):
    m, s = divmod(round(len(x) / SR), 60)
    return f"{m}:{s:02d}"

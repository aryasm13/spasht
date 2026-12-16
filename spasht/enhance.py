"""The two listening versions and the speech-model input, built from the original audio."""
from .audio import ffilter
from .dsp import EQ, GATE, LEVEL, LOUD, SLOW_LEVEL, hiss_gate, noise_level, spectral_gate

VERSIONS = {
    "all_voices": "every voice lifted, even far-away ones; the hiss is turned down a bit, not removed",
    "main_voices": "background almost gone; nearer voices stay, faint far-away voices get turned down too",
}
MIX = 0.5  # share of the AI denoiser in the soft clean-up, the rest is spectral gating


def clean_up(x, denoiser=None, mix=MIX):
    """(soft, strong): soft keeps faint voices, strong removes the most background.
    The AI denoiser alone also turns faint far voices down, so the soft one only gets half of it."""
    gated = spectral_gate(x, 0.8)
    if denoiser is None:
        return gated, spectral_gate(x, 1.0)
    cleaned = denoiser(x)
    return mix * cleaned + (1 - mix) * gated, cleaned


def enhance(x, denoiser=None, mix=MIX):
    """{version: signal}; without a denoiser both versions use spectral gating only"""
    noise_db = noise_level(x)  # measured before any clean-up
    soft, strong = clean_up(x, denoiser, mix)
    return {
        "all_voices": ffilter(soft, f"{hiss_gate(noise_db)},{EQ},{SLOW_LEVEL},{LOUD}"),
        "main_voices": ffilter(strong, f"{EQ},{LEVEL},{GATE},{LOUD}"),
    }


def asr_input(x, denoiser=None, mix=MIX):
    """what the speech model hears: the soft clean-up, lifted, with no gate, so faint words survive"""
    gated = spectral_gate(x, 0.8)
    soft = gated if denoiser is None else mix * denoiser(x) + (1 - mix) * gated
    return ffilter(soft, f"{EQ},{LEVEL},{LOUD}")

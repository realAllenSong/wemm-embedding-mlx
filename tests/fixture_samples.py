"""The public parity fixture: inputs shared by tools/make_ref.py (Tencent's code) and tests/test_parity.py (this port).

Every file in tests/media is synthetic (ffmpeg test sources, tones and chirps, flat colours, drawn shapes): no
recorded speech, music, people or third-party content. ``call`` samples go through ``processor(**call)`` upstream and
``Preprocessor(**call)`` here; ``message`` samples through upstream's structured-message path and
``Preprocessor.message``.
"""
from pathlib import Path

import numpy as np

MEDIA = Path(__file__).resolve().parent / "media"


def wave40() -> np.ndarray:
    """40 s of 16 kHz float32 (two 30 s Whisper chunks): a slow two-tone warble with a quiet gap."""
    t = np.arange(40 * 16000, dtype=np.float64) / 16000
    x = 0.3 * np.sin(2 * np.pi * (300 + 40 * np.sin(2 * np.pi * 0.25 * t)) * t) + 0.1 * np.sin(2 * np.pi * 1200 * t)
    x[(t > 18) & (t < 22)] *= 0.02
    return x.astype(np.float32)


def m(name: str) -> str:
    return str(MEDIA / name)


TEXT_LONG = "The meeting moved to Thursday because the venue was double-booked. " * 8

SAMPLES = [
    ("text: short en", dict(call=dict(text="A dog runs on the grass."))),
    ("text: zh + instruction", dict(call=dict(text="谷歌发布了新的 Gemini 模型，主打长上下文",
                                              instruction="Find the video moment that matches this description"))),
    ("text: long en", dict(call=dict(text=TEXT_LONG))),
    ("image: shapes", dict(call=dict(image=m("shapes.png")))),
    ("image: flat green", dict(call=dict(image=m("green.png")))),
    ("video: test pattern", dict(call=dict(video=m("testsrc.mp4")))),
    ("audio: wav 16 kHz", dict(call=dict(audio=m("tone16k.wav")))),
    ("audio: mp3 44.1 kHz stereo, 7 s", dict(call=dict(audio=m("chirp44k_stereo.mp3")))),
    ("audio: m4a 22 kHz + text + instr.", dict(call=dict(audio=m("beep22k.m4a"), text="a short beep",
                                                         instruction="Find the sound that matches this description"))),
    ("audio: 40 s array (2 chunks)", dict(call=dict(audio="wave40"))),
    ("image + text", dict(call=dict(image=m("shapes.png"), text="Quarterly report slide with a blue box"))),
    ("video + text", dict(call=dict(video=m("testsrc.mp4"), text="a test pattern with a counter"))),
    ("video + own soundtrack", dict(call=dict(video=m("tone_bars.mp4"), use_audio_in_video=True))),
    ("video + separate audio", dict(call=dict(video=m("testsrc.mp4"), audio=m("tone16k.wav")))),
    ("message: text, image, text, audio", dict(message=[
        {"role": "user", "content": ["Picture ", {"type": "image", "image": m("green.png")}, " and sound ",
                                     {"type": "audio", "audio": m("beep22k.m4a")}, " together"]}])),
    ("message: two images", dict(message=[
        {"role": "user", "content": [{"type": "image", "image": m("green.png")}, " versus ",
                                     {"type": "image", "image": m("shapes.png")}]}])),
]


def resolve(call: dict) -> dict:
    return {k: (wave40() if v == "wave40" else v) for k, v in call.items()}

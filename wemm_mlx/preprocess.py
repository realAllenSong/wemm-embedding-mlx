"""Torch-free inputs for WeMM-Embedding-Omni: text, images, video (frames, or a file with or without its soundtrack),
audio, and any mix of them in one message.

Everything follows Tencent's processor (processing_wemm_embedding.py, revision 027287f5) and is checked token for
token and pixel for pixel against it (tests/test_parity.py):

    pre = Preprocessor(model_dir)
    pre.text("a red bicycle", instruction="Find the image that matches this description")
    pre.image("bike.jpg", text="my bike")                     # image + caption
    pre.audio("call.m4a")                                     # wav / mp3 / m4a / flac / ...
    pre.video("clip.mp4")                                     # frames at 1 fps, at most 64
    pre.video("clip.mp4", with_audio=True)                    # frames + the clip's own soundtrack
    pre.video("clip.mp4", audio="voice.wav")                  # frames + a separate soundtrack
    pre(text="...", image=..., video=..., audio=..., use_audio_in_video=..., instruction=...)   # upstream's call
    pre.message(["Compare", {"image": "a.png"}, "with", {"audio": "b.wav"}])                   # interleaved
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
from PIL import Image

from . import media as M

PATCH, MERGE, TEMPORAL = 16, 2, 2
FACTOR = PATCH * MERGE  # 32
IMAGE_MIN_TOKENS, IMAGE_MAX_TOKENS = 64, 8192           # EmbeddingInputProcessor.prepare: 64*32*32 .. 8192*32*32
VIDEO_MIN_PIXELS, VIDEO_MAX_PIXELS = 4 * FACTOR ** 2, 256 * FACTOR ** 2
VIDEO_TOTAL_PIXELS = 8192 * FACTOR ** 2
MAX_FRAMES = 64
MAX_TOKENS = 32768
STANDALONE_AUDIO_TEXT_LIMIT = 1024                        # embedding_inference.standalone_audio_text_token_limit
STANDALONE_AUDIO_FPS = 0.2                                # one timestamp per 5 s of standalone audio
MARKERS = ("<video_audio>", "<multi_images>", "<video>", "<image>", "<audio>")
_MARKER_RE = re.compile("(" + "|".join(re.escape(m) for m in MARKERS) + ")")

smart_resize = M.smart_resize


def _patchify(frames: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int]]:
    """frames: (T, H, W, 3) uint8 -> (patches, C*T*P*P) float32 and grid (t, h, w), Qwen2-VL order."""
    x = frames.astype(np.float32) / 255.0
    x = (x - 0.5) / 0.5
    x = x.transpose(0, 3, 1, 2)  # T C H W
    if x.shape[0] % TEMPORAL:
        x = np.concatenate([x, np.repeat(x[-1:], TEMPORAL - x.shape[0] % TEMPORAL, 0)])
    T, C, H, W = x.shape
    gt, gh, gw = T // TEMPORAL, H // PATCH, W // PATCH
    x = x.reshape(gt, TEMPORAL, C, gh // MERGE, MERGE, PATCH, gw // MERGE, MERGE, PATCH)
    x = x.transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)
    return np.ascontiguousarray(x.reshape(gt * gh * gw, C * TEMPORAL * PATCH * PATCH)), (gt, gh, gw)


def _rgb(value) -> Image.Image:
    if isinstance(value, Image.Image):
        return value.convert("RGB")
    if isinstance(value, np.ndarray):
        return Image.fromarray(value).convert("RGB")
    with Image.open(value) as im:
        return im.convert("RGB")


def _pair_means(times: list[float]) -> list[float]:
    """_calculate_qwen3_video_timestamps(times, 1.0, 2): pad to even with the last value, mean of each pair."""
    t = list(times)
    if len(t) % 2:
        t.append(t[-1])
    return [(t[i] + t[i + 1]) / 2.0 for i in range(0, len(t), 2)]


def _split_audio(length: int, groups: int, per_group: float) -> list[int]:
    """split_into_groups_3vl with second_per_grid_ts: floor boundaries, the remainder goes to the last group."""
    bounds = [0] + [min(max(int(math.floor(i * per_group)), 0), length) for i in range(1, groups)] + [length]
    return [bounds[i + 1] - bounds[i] for i in range(groups)]


def video_frames(path: str | Path, start: float, end: float, fps: float = 1.0, height: int = 480) -> list:
    """Decode frames at `fps` from [start, end) with ffmpeg (no Python video stack needed). Used by the search index's
    visual-only video windows; ``Preprocessor.video`` decodes whole files exactly as upstream does."""
    import subprocess
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{end - start:.3f}", "-i", str(path),
                        "-vf", f"fps={fps},scale=-2:{height}", f"{d}/%04d.png"], check=True, timeout=120)
        return [Image.open(p).copy() for p in sorted(Path(d).glob("*.png"))]


class Preprocessor:
    def __init__(self, model_dir: str | Path, tokenizer=None):
        from tokenizers import Tokenizer
        self.tok = tokenizer or Tokenizer.from_file(str(Path(model_dir) / "tokenizer.json"))
        self.embedding_id = self.tok.token_to_id("<embedding>")
        self.audio_pad_id = self.tok.token_to_id("<|audio_pad|>")

    # ------------------------------------------------------------------------------------------- one-modality helpers
    def _ids(self, s: str) -> np.ndarray:
        ids = self.tok.encode(s, add_special_tokens=False).ids + [self.embedding_id]
        return np.array([ids], dtype=np.int64)

    def text(self, text: str, instruction: str | None = None, max_chars: int | None = 8000) -> dict:
        """A text query or document. ``max_chars`` is this port's guard (upstream has no text limit below its
        32768-token sequence cap); pass None to keep the whole text."""
        body = text[:max_chars] if max_chars else text
        return self(body, instruction=instruction)

    def image(self, image, max_tokens: int = IMAGE_MAX_TOKENS, text: str = "", instruction: str | None = None) -> dict:
        """One image (path or PIL), optionally with a caption ``text``. ``max_tokens`` caps the merged visual tokens
        (upstream: 64..8192)."""
        return self._run([{"type": "image", "image": image, "max_pixels": max_tokens * FACTOR ** 2}], text, instruction)

    def audio(self, audio, text: str = "", instruction: str | None = None, start: float | None = None,
              end: float | None = None) -> dict:
        """One audio file (or a (wave, rate) tuple, or a 16 kHz float array), optionally with text. ``start``/``end``
        (seconds) read only part of a file, as upstream's ``decode_audio(start=, end=)`` does."""
        return self._run([{"type": "audio", "audio": audio, "start": start, "end": end}], text, instruction)

    def video(self, video, text: str = "", instruction: str | None = None, with_audio: bool = False, audio=None,
              max_frames: int = MAX_FRAMES, start: float | None = None, end: float | None = None) -> dict:
        """A video file: frames at 1 fps (<= ``max_frames``), plus its own soundtrack (``with_audio``) or a separate
        one (``audio``). ``start``/``end`` cut a window from a long file (an extension: upstream reads whole files);
        timestamps then count from the window's start."""
        if audio is not None or with_audio:
            item = {"type": "video_audio", "video": video, "audio": audio, "max_frames": max_frames,
                    "start": start, "end": end}
        else:
            if start is not None or end is not None:
                raise ValueError("start/end apply to video with audio; for visual-only windows pass frames()")
            item = {"type": "video", "video": video, "max_frames": max_frames}
        return self._run([item], text, instruction)

    def frames(self, frames: list, text: str = "", instruction: str | None = None, fps: float = 1.0,
               frame_timestamps: list | None = None, max_pixels: int | None = None, frame_tokens: int | None = None,
               start: float = 0.0) -> dict:
        """Frames you already have (PIL images, arrays or paths), as a video: up to 64, timestamps ``start + i/fps``
        unless ``frame_timestamps`` is given. Per-frame size as upstream (4..256 merged tokens per two frames);
        ``frame_tokens`` / ``max_pixels`` lower the cap (the search index uses 200 tokens)."""
        if not 1 <= len(frames) <= MAX_FRAMES:
            raise ValueError(f"frames must contain 1..{MAX_FRAMES} images")
        cap = max_pixels or (frame_tokens * FACTOR ** 2 if frame_tokens else VIDEO_MAX_PIXELS)
        ts = frame_timestamps if frame_timestamps is not None else [start + i / fps for i in range(len(frames))]
        item = {"type": "video", "frames": list(frames), "frame_timestamps": [float(t) for t in ts],
                "sample_fps": float(fps), "max_pixels": cap}
        return self._run([item], text, instruction)

    # ------------------------------------------------------------------------------------------- upstream entry points
    def __call__(self, text: str = "", *, image=None, video=None, audio=None, use_audio_in_video: bool = False,
                 instruction: str | None = None) -> dict:
        """Upstream's ``processor(text=, image=, video=, audio=, use_audio_in_video=, instruction=)``: text plus at most
        one image, or one video (with its own soundtrack, or with ``audio`` as a separate soundtrack), or one audio."""
        if use_audio_in_video and (video is None or audio is not None):
            raise ValueError("use_audio_in_video requires video and no separate audio")
        if image is not None and (video is not None or audio is not None):
            raise ValueError("Use one image or one video/audio input")
        media = []
        if image is not None:
            media.append({"type": "image", "image": image})
        if video is not None:
            if isinstance(video, list):
                if use_audio_in_video or audio is not None:
                    raise ValueError("Joint AV requires original container media to preserve PTS")
                media.append({"type": "video", "frames": video, "sample_fps": 1.0})
            elif use_audio_in_video or audio is not None:
                media.append({"type": "video_audio", "video": video, "audio": audio})
            else:
                media.append({"type": "video", "video": video})
        elif audio is not None:
            media.append({"type": "audio", "audio": audio})
        return self._run(media, text or "", instruction)

    def message(self, messages) -> dict:
        """Interleaved input, as upstream's structured messages: a list of parts for one user turn, or a list of
        turns ``{"role": "user" | "system" | "assistant", "content": str | [parts]}``. A part is a string,
        {"text": ...}, {"image": path|PIL}, {"video": path|[frames]}, {"audio": path|(wave, rate)} or
        {"video_audio": path, "audio": optional separate soundtrack}. Assistant turns are skipped, as upstream does."""
        if messages and not (isinstance(messages[0], dict) and "role" in messages[0]):
            messages = [{"role": "user", "content": messages}]
        turns, media = [], []
        for msg in messages:
            content = msg["content"]
            parts = []
            for part in ([content] if isinstance(content, str) else content):
                if isinstance(part, str):
                    parts.append(part)
                    continue
                kind = part.get("type") or next((k for k in ("video_audio", "image", "video", "audio", "text")
                                                 if k in part), None)
                if kind == "text":
                    parts.append(part["text"])
                    continue
                if kind not in ("image", "video", "audio", "video_audio"):
                    raise ValueError(f"Unsupported content type: {kind}")
                value = part.get(kind, part.get("path", part.get("url")))
                if kind == "video_audio":
                    media.append({"type": "video_audio", "video": value if value is not None else part.get("video"),
                                  "audio": part.get("audio")})
                elif kind == "video" and isinstance(value, list):
                    media.append({"type": "video", "frames": value, "sample_fps": float(part.get("sample_fps", 1.0)),
                                  **({"frame_timestamps": part["frame_timestamps"]} if "frame_timestamps" in part else {})})
                else:
                    media.append({"type": kind, kind: value})
                parts.append("<" + kind + ">")
            turns.append({"role": msg["role"], "value": "".join(parts)})
        return self._encode(turns, media)

    # ------------------------------------------------------------------------------------------- the pipeline
    def _run(self, media: list, text: str, instruction: str | None) -> dict:
        """EmbeddingInputProcessor.prepare for the encode() path (export format): instruction, markers and text joined
        by newlines, the instruction kept as a protected prefix."""
        if instruction is not None and not isinstance(instruction, str):
            raise ValueError("instruction must be text")
        markers = ["<" + m["type"] + ">" for m in media]
        parts = [instruction or "", *markers, text or ""]
        value = "\n".join(p for p in parts if p)
        prefix = (instruction + "\n") if instruction else None
        return self._encode([{"role": "user", "value": value, "prefix": prefix}], media)

    def _load(self, spec: dict) -> dict:
        kind = spec["type"]
        if kind == "image":
            img = _rgb(spec["image"])
            h, w = smart_resize(img.height, img.width, FACTOR, IMAGE_MIN_TOKENS * FACTOR ** 2,
                                spec.get("max_pixels", IMAGE_MAX_TOKENS * FACTOR ** 2))
            if (img.width, img.height) != (w, h):
                img = img.resize((w, h), Image.BICUBIC)
            pv, grid = _patchify(np.asarray(img)[None].repeat(TEMPORAL, 0))
            return {"type": "image", "pixel_values": pv, "grid": grid}
        if kind == "audio":
            a = spec["audio"]
            if isinstance(a, tuple) and len(a) == 2:
                wave = M.resample(np.asarray(a[0], np.float32).reshape(-1) if np.asarray(a[0]).ndim == 1
                                  else np.asarray(a[0], np.float32).mean(axis=int(np.argmin(np.asarray(a[0]).shape))),
                                  int(a[1]), M.SAMPLE_RATE)
            elif isinstance(a, np.ndarray):
                wave = a.astype(np.float32).reshape(-1)
            else:
                wave, _ = M.read_audio(a, max_seconds=M.MAX_AUDIO_SECONDS, start=spec.get("start"), end=spec.get("end"))
            wave = wave[:int(M.MAX_AUDIO_SECONDS * M.SAMPLE_RATE)]
            feats, length = M.whisper_features(wave)
            return {"type": "audio", "features": feats, "length": length, "seconds": wave.shape[0] / M.SAMPLE_RATE}
        if kind == "video":
            if "frames" in spec:
                frames = [_rgb(f) for f in spec["frames"]]
                if not 1 <= len(frames) <= MAX_FRAMES:
                    raise ValueError("Explicit frames must contain 1..max_frames images")
                fps = float(spec.get("sample_fps", 1.0))
                ts = spec.get("frame_timestamps") or [i / fps for i in range(len(frames))]
            else:
                frames, meta = M.decode_video(spec["video"], max_frames=spec.get("max_frames", MAX_FRAMES), fps=1)
                ts, fps = meta["frame_timestamps"], 1.0
            ts = [float(t) for t in ts]
            if len(ts) != len(frames) or any(not math.isfinite(t) or t < 0 for t in ts) or any(
                    b < a for a, b in zip(ts, ts[1:])):
                raise ValueError("frame_timestamps must be finite, ordered, and match the video frames")
            return self._video_item(frames, ts, fps, VIDEO_MIN_PIXELS, spec.get("max_pixels", VIDEO_MAX_PIXELS),
                                    VIDEO_TOTAL_PIXELS, start=None, wave=None)
        if kind == "video_audio":
            d = M.decode_av(spec["video"], audio_path=spec.get("audio"), max_frames=spec.get("max_frames", MAX_FRAMES),
                            start=spec.get("start"), end=spec.get("end"))
            frames = [Image.fromarray(f) for f in d["frames"]]
            start = d["start_seconds"] if spec.get("start") is None else 0.0
            return self._video_item(frames, d["frame_timestamps"], d["fps"], d["min_pixels"], d["max_pixels"],
                                    d["total_pixels"], start=start, wave=d["audio"])
        raise ValueError("Unknown media type: " + kind)

    def _video_item(self, frames, ts, fps, min_pixels, max_pixels, total_pixels, start, wave) -> dict:
        # qwen_vl_utils.fetch_video for a list of frames: each frame resized like an image, the count padded to even,
        # then a second smart_resize against the total budget (a no-op for <= 64 frames, checked below).
        sized = []
        for f in frames:
            h, w = smart_resize(f.height, f.width, FACTOR, min_pixels, max_pixels)
            sized.append(f if (f.width, f.height) == (w, h) else f.resize((w, h), Image.BICUBIC))
        if len({s.size for s in sized}) != 1:
            raise ValueError("video frames must share one size")
        n = len(sized) + len(sized) % 2
        sized += [sized[-1]] * (n - len(sized))
        cap = min(max_pixels, max(min(768 * FACTOR ** 2, total_pixels / n * 2), int(min_pixels * 1.05)))
        h, w = sized[0].height, sized[0].width
        if smart_resize(h, w, FACTOR, min_pixels, cap) != (h, w):
            raise ValueError("video exceeds the total pixel budget")
        pv, grid = _patchify(np.stack([np.asarray(s) for s in sized]))
        item = {"type": "video", "pixel_values": pv, "grid": grid, "timestamps": _pair_means(ts),
                "fps": float(fps), "start": start}
        if wave is not None:
            item["features"], item["length"] = M.whisper_features(wave)
        return item

    def _content(self, value: str, media: list, cursor: int) -> tuple[list, int]:
        """Qwen3VLOmniConversationsProcessor._build_message_content: split at media markers; when markers are present
        every text piece is stripped and empty ones dropped."""
        pieces = [p for p in _MARKER_RE.split(value) if p]
        has_marker = any(p in MARKERS for p in pieces)
        out = []
        for p in pieces:
            if p in MARKERS:
                if cursor < len(media):
                    out.append(media[cursor])
                    cursor += 1
            else:
                t = p.strip() if has_marker else p
                if t:
                    out.append({"type": "text", "text": t})
        return out, cursor

    def _truncate(self, items: list, limit: int) -> list:
        """_truncate_text_items: a running token budget over the text items (media items pass through)."""
        remaining, out = int(limit), []
        for it in items:
            if it.get("type") != "text":
                out.append(it)
                continue
            if remaining <= 0:
                continue
            ids = self.tok.encode(it["text"], add_special_tokens=False).ids
            text = it["text"]
            if len(ids) > remaining:
                text = self.tok.decode(ids[:remaining], skip_special_tokens=True)
                ids = ids[:remaining]
            if text:
                out.append({**it, "text": text})
            remaining -= len(ids)
        return out

    def _render(self, role: str, items: list, standalone_audio: bool, groups_only: bool = False) -> str:
        """Chat template + _finalize_decoded_text: one turn's text with every media placeholder expanded."""
        out = []
        for it in items:
            t = it["type"]
            if t == "text":
                out.append(it["text"])
            elif t == "image":
                g = it["grid"]
                out.append("<|vision_start|>" + "<|image_pad|>" * (g[0] * g[1] * g[2] // MERGE ** 2) + "<|vision_end|>")
            elif t == "video":
                gt, gh, gw = it["grid"]
                per = gh * gw // MERGE ** 2
                ts = (it["timestamps"] + [it["timestamps"][-1]] * gt)[:gt]
                base = it["start"] or 0.0
                audio = (_split_audio(it["length"], gt, (TEMPORAL / it["fps"]) / M.SECOND_PER_WINDOW)
                         if "length" in it else [0] * gt)
                s = "<|vision_start|>"
                for g in range(gt):
                    s += f"<{base + ts[g]:.1f} seconds><|vision_start|>" + "<|video_pad|>" * per
                    s += "<|audio_pad|>" * audio[g] + "<|vision_end|>"
                out.append(s + "<|vision_end|>")
            elif t == "audio":
                length = it["length"]
                if standalone_audio:
                    sizes, stamps = self._audio_groups(length, it["seconds"])
                    s = "<|audio_start|>"
                    for st, n in zip(stamps, sizes):
                        s += f"<{st:.1f} seconds>" + "<|audio_pad|>" * (1 if groups_only else n)
                    out.append(s + "<|audio_end|>")
                else:
                    out.append("<|audio_start|>" + "<|audio_pad|>" * length + "<|audio_end|>")
        return "<|im_start|>" + role + "\n" + "".join(out).strip() + "<|im_end|>\n"

    @staticmethod
    def _audio_groups(length: int, seconds: float) -> tuple[list, list]:
        """_build_audio_segment_groups for standalone audio: 5 s groups (0.2 fps) over the real duration, one
        timestamp each; the padding tokens of the last 30 s chunk join the last group."""
        padded = length * M.SECOND_PER_WINDOW
        effective = max(1, min(length, int(math.ceil(seconds / M.SECOND_PER_WINDOW - 1e-9))))
        duration = min(padded, max(0.0, seconds))
        if duration <= 0:
            duration = min(padded, effective * M.SECOND_PER_WINDOW)
        count = max(1, int(math.ceil(duration * STANDALONE_AUDIO_FPS - 1e-9)))
        per = 1.0 / (STANDALONE_AUDIO_FPS * M.SECOND_PER_WINDOW)
        sizes, stamps, offset = [], [], 0
        for g in range(count):
            end = min(effective, int(math.ceil((g + 1) * per - 1e-9)))
            if end > offset:
                stamps.append(offset * M.SECOND_PER_WINDOW)
                sizes.append(end - offset)
                offset = end
        if length - effective > 0 and sizes:
            sizes[-1] += length - effective
        return sizes, stamps

    def _encode(self, turns: list, specs: list) -> dict:
        media = [self._load(s) for s in specs]
        standalone = bool(media) and all(m["type"] == "audio" for m in media)
        limit = STANDALONE_AUDIO_TEXT_LIMIT if standalone else None
        cursor, rendered = 0, []
        for turn in turns:
            role = {"human": "user", "gpt": "assistant"}.get(turn["role"], turn["role"])
            if role == "assistant":
                continue
            prefix = turn.get("prefix")
            if prefix:
                if not turn["value"].startswith(prefix):
                    raise ValueError("Injected instruction was changed before omni preprocessing")
                if limit is not None and len(self.tok.encode(prefix, add_special_tokens=False).ids) > limit:
                    raise ValueError("Injected instruction exceeds max_text_length")
                rest, cursor = self._content(turn["value"][len(prefix):], media, cursor)
                items = [{"type": "text", "text": prefix, "protected": True}] + rest
            else:
                items, cursor = self._content(turn["value"], media, cursor)
            if limit is not None:
                items = self._truncate(items, limit)
            rendered.append((role, items))
        if cursor != len(media):
            raise ValueError(f"Number of consumed media items ({cursor}) does not match the media given ({len(media)})")
        if standalone:
            self._budget_audio_text(rendered, limit)
        ids = []
        for role, items in rendered:
            ids += self.tok.encode(self._render(role, items, standalone), add_special_tokens=False).ids
            ids.append(self.embedding_id)
        if len(ids) > MAX_TOKENS:
            raise ValueError(f"Token Length {len(ids)} > MAX: {MAX_TOKENS}")
        out = {"input_ids": np.array([ids], dtype=np.int64)}
        imgs = [m for m in media if m["type"] == "image"]
        vids = [m for m in media if m["type"] == "video"]
        auds = [m for m in media if "features" in m]          # audio items and videos with a soundtrack, in order
        if imgs:
            out["pixel_values"] = np.concatenate([m["pixel_values"] for m in imgs])
            out["image_grid_thw"] = np.array([m["grid"] for m in imgs], dtype=np.int64)
        if vids:
            out["pixel_values_videos"] = np.concatenate([m["pixel_values"] for m in vids])
            out["video_grid_thw"] = np.array([m["grid"] for m in vids], dtype=np.int64)
        if auds:
            out["audio_feature"] = np.concatenate([m["features"] for m in auds])
            out["audio_lengths"] = np.array([m["length"] for m in auds], dtype=np.int64)
        return out

    def _budget_audio_text(self, rendered: list, limit: int) -> None:
        """_budget_standalone_audio_text: text + timestamps of standalone audio must fit 1024 tokens; unprotected
        text is cut from the end."""
        def excess():
            n = 0
            for role, items in rendered:
                ids = self.tok.encode(self._render(role, items, True, groups_only=True), add_special_tokens=False).ids
                n += sum(1 for i in ids + [self.embedding_id] if i != self.audio_pad_id)
            return n - limit
        over = excess()
        texts = [it for _, items in rendered for it in items if it.get("type") == "text" and not it.get("protected")]
        for it in reversed(texts):
            if over <= 0:
                break
            ids = self.tok.encode(it["text"], add_special_tokens=False).ids
            while over > 0 and it["text"]:
                ids = ids[:max(0, len(ids) - over)]
                it["text"] = self.tok.decode(ids, skip_special_tokens=False)
                over = excess()
        if over > 0:
            raise ValueError("Audio timestamps and instruction exceed max_text_length")

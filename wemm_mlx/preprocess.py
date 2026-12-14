"""Torch-free inputs for WeMM-Embedding-Omni: text, one image, or a list of video frames (1 fps).

Text and image inputs reproduce the upstream processor token for token and pixel for pixel (see parity.py).
Video frames use the same patching and the upstream timestamp template; the per-frame size budget is ours
(`frame_tokens`), since the upstream video policy is tied to its audio-video decoder.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image

PATCH, MERGE, TEMPORAL = 16, 2, 2
FACTOR = PATCH * MERGE  # 32
IMAGE_MIN_TOKENS, IMAGE_MAX_TOKENS = 4, 16384


def smart_resize(height, width, factor=FACTOR, min_pixels=None, max_pixels=None):
    max_pixels = max_pixels if max_pixels is not None else 16384 * factor ** 2
    min_pixels = min_pixels if min_pixels is not None else 4 * factor ** 2
    if max(height, width) / min(height, width) > 200:
        raise ValueError("aspect ratio must be below 200")
    h = max(factor, round(height / factor) * factor)
    w = max(factor, round(width / factor) * factor)
    if h * w > max_pixels:
        beta = math.sqrt(height * width / max_pixels)
        h, w = math.floor(height / beta / factor) * factor, math.floor(width / beta / factor) * factor
    elif h * w < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h, w = math.ceil(height * beta / factor) * factor, math.ceil(width * beta / factor) * factor
    return h, w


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


class Preprocessor:
    def __init__(self, model_dir: str | Path, tokenizer=None):
        from tokenizers import Tokenizer
        self.tok = tokenizer or Tokenizer.from_file(str(Path(model_dir) / "tokenizer.json"))
        self.embedding_id = self.tok.token_to_id("<embedding>")

    def _ids(self, s: str) -> np.ndarray:
        ids = self.tok.encode(s, add_special_tokens=False).ids + [self.embedding_id]
        return np.array([ids], dtype=np.int64)

    def text(self, text: str, instruction: str | None = None, max_chars: int = 8000) -> dict:
        body = ((instruction + "\n" if instruction else "") + text[:max_chars]).strip()
        return {"input_ids": self._ids(f"<|im_start|>user\n{body}<|im_end|>")}

    def image(self, image, max_tokens: int = IMAGE_MAX_TOKENS) -> dict:
        img = image if isinstance(image, Image.Image) else Image.open(image)
        img = img.convert("RGB")
        h, w = smart_resize(img.height, img.width, min_pixels=IMAGE_MIN_TOKENS * FACTOR ** 2, max_pixels=max_tokens * FACTOR ** 2)
        if (img.width, img.height) != (w, h):
            img = img.resize((w, h), Image.BICUBIC)
        arr = np.asarray(img)[None].repeat(TEMPORAL, 0)
        pv, grid = _patchify(arr)
        n = grid[0] * grid[1] * grid[2] // MERGE ** 2
        return {"input_ids": self._ids("<|im_start|>user<|vision_start|>" + "<|image_pad|>" * n + "<|vision_end|><|im_end|>"),
                "pixel_values": pv, "image_grid_thw": np.array([grid], dtype=np.int64)}

    def frames(self, frames: list, frame_tokens: int = 200, fps: float = 1.0, start: float = 0.0) -> dict:
        """Frames sampled at `fps` (PIL images or arrays), even count up to 16; `frame_tokens` merged tokens per
        2-frame group. Timestamps label each group by its midpoint, as upstream does."""
        imgs = [f if isinstance(f, Image.Image) else Image.fromarray(np.asarray(f)) for f in frames]
        imgs = [i.convert("RGB") for i in imgs][:16]
        if len(imgs) % 2:
            imgs.append(imgs[-1])
        h, w = smart_resize(imgs[0].height, imgs[0].width, min_pixels=4 * FACTOR ** 2, max_pixels=frame_tokens * FACTOR ** 2)
        arr = np.stack([np.asarray(i.resize((w, h), Image.BICUBIC)) for i in imgs])
        pv, grid = _patchify(arr)
        per = grid[1] * grid[2] // MERGE ** 2
        parts = []
        for g in range(grid[0]):
            t = start + (2 * g + 0.5) / fps
            parts.append(f"<{t:.1f} seconds><|vision_start|>" + "<|video_pad|>" * per + "<|vision_end|>")
        s = "<|im_start|>user<|vision_start|>" + "".join(parts) + "<|vision_end|><|im_end|>"
        return {"input_ids": self._ids(s), "pixel_values_videos": pv, "video_grid_thw": np.array([grid], dtype=np.int64)}


def video_frames(path: str | Path, start: float, end: float, fps: float = 1.0, height: int = 480) -> list:
    """Decode frames at `fps` from [start, end) with ffmpeg (no Python video stack needed)."""
    import subprocess
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{end - start:.3f}", "-i", str(path),
                        "-vf", f"fps={fps},scale=-2:{height}", f"{d}/%04d.png"], check=True, timeout=120)
        return [Image.open(p).copy() for p in sorted(Path(d).glob("*.png"))]

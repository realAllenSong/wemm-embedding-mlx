"""Find images, video moments and sounds in a folder by describing them.

Pictures are embedded as they look (a screenshot is found by what it shows, not only by its OCR text); videos are cut
into 10-second windows of 1 fps frames; audio files (wav, mp3, m4a, flac, ...) into 10-second windows of sound. The index for a folder lives in ``$WEMM_MLX_HOME/index/<hash>.npz``
(default ``~/.cache/wemm-mlx``) and is updated incrementally: only new or changed files are embedded again. Your
files are only read.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Callable, Iterable, Optional

import numpy as np

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff", ".heic"}
VIDEO_EXT = {".mp4", ".mov", ".m4v", ".webm", ".mkv"}
AUDIO_EXT = {".wav", ".mp3", ".m4a", ".flac", ".aac", ".ogg", ".oga", ".opus", ".aif", ".aiff", ".caf"}
WINDOW_S = 10.0
IMAGE_SIDE = 1280          # longest side an image is shrunk to before embedding (the README's evals used this)
QUERY_INSTRUCTION = {"image": "Find the screenshot or image that matches this description",
                     "video": "Find the video moment that matches this description",
                     "audio": "Find the sound or recording that matches this description"}
KINDS = ("image", "video", "audio")
INDEX_FORMAT = 2           # 2: upstream image size policy (64..8192 tokens) and audio rows; 1 (0.1.x) is rebuilt


class SearchError(RuntimeError):
    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code, self.detail = code, detail


def home() -> Path:
    return Path(os.environ.get("WEMM_MLX_HOME", "~/.cache/wemm-mlx")).expanduser()


class Embedder:
    """Text / image / video-window embeddings, L2-normalised float32 (1024 dims). Thread-safe."""

    def __init__(self, model: Optional[str] = None):
        from .hub import resolve
        from .model import WeMMEmbedding
        from .preprocess import Preprocessor
        path = resolve(model)
        self.path = path
        self.pre = Preprocessor(path)
        self.model = WeMMEmbedding.load(path)
        self._lock = threading.Lock()

    def _run(self, inputs: dict) -> np.ndarray:
        with self._lock:
            return self.model.embed(**inputs)

    def text(self, text: str, instruction: Optional[str] = None) -> np.ndarray:
        return self._run(self.pre.text(text, instruction))

    def query(self, text: str, kind: str) -> np.ndarray:
        return self.text(text, QUERY_INSTRUCTION[kind])

    def image(self, path) -> np.ndarray:
        from PIL import Image
        img = Image.open(path)
        img.load()
        if max(img.size) > IMAGE_SIDE:
            img = img.convert("RGB")
            img.thumbnail((IMAGE_SIDE, IMAGE_SIDE), Image.LANCZOS)
        return self._run(self.pre.image(img))

    def window(self, path, start: float, end: float) -> np.ndarray:
        from .preprocess import video_frames
        frames = video_frames(path, start, end)
        if not frames:
            raise SearchError("decode_failed", f"no frames in {path} at {start:.0f}-{end:.0f} s")
        return self._run(self.pre.frames(frames, frame_tokens=200))

    def audio_window(self, path, start: float, end: float) -> np.ndarray:
        return self._run(self.pre.audio(path, start=start, end=end))

    def audio(self, path, start: Optional[float] = None, end: Optional[float] = None) -> np.ndarray:
        """A whole audio file (up to 360 s, as upstream) or a span of it."""
        return self._run(self.pre.audio(path, start=start, end=end))

    def clip(self, path, with_audio: bool = False) -> np.ndarray:
        """A whole video file as upstream reads it: 1 fps, at most 64 frames, optionally with its soundtrack."""
        return self._run(self.pre.video(path, with_audio=with_audio))

    def message(self, parts) -> np.ndarray:
        """Mixed input: a list of strings and {"image"|"video"|"audio"|"video_audio": path} parts, or chat turns."""
        return self._run(self.pre.message(parts))


def audio_duration(path: Path) -> float:
    from .media import audio_duration as probe
    try:
        return probe(path)
    except Exception as exc:  # noqa: BLE001
        raise SearchError("decode_failed", f"cannot read the length of {path}: {exc}") from None


def duration(path: Path) -> float:
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                             capture_output=True, text=True, timeout=60)
    except FileNotFoundError:
        raise SearchError("no_ffmpeg", "videos need ffmpeg/ffprobe on PATH (brew install ffmpeg)") from None
    try:
        return float(out.stdout.strip())
    except ValueError:
        raise SearchError("decode_failed", f"cannot read the length of {path}") from None


def scan(root: Path, kinds: Iterable[str] = KINDS) -> list[Path]:
    exts = ((IMAGE_EXT if "image" in kinds else set()) | (VIDEO_EXT if "video" in kinds else set())
            | (AUDIO_EXT if "audio" in kinds else set()))
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if not d.startswith(".") and d not in ("node_modules", "__pycache__")]
        out += [Path(dirpath) / f for f in filenames if Path(f).suffix.lower() in exts and not f.startswith(".")]
    return sorted(out)


def kind_of(path: Path) -> str:
    ext = path.suffix.lower()
    return "video" if ext in VIDEO_EXT else "audio" if ext in AUDIO_EXT else "image"


def windows(dur: float) -> list[tuple[float, float]]:
    """10 s windows; the last one may be short, a tail under 1 s is dropped (a file under 1 s keeps one window)."""
    out, s = [], 0.0
    while s == 0.0 or s < dur - 1.0:
        out.append((round(s, 2), round(min(dur, s + WINDOW_S), 2)))
        s += WINDOW_S
    return out


class Index:
    """Vectors for one folder. ``items`` rows: {path, kind, start, end, mtime, size}; ``vecs`` aligned with them."""

    def __init__(self, root: Path, model_tag: str = "default"):
        self.root = Path(root).expanduser().resolve()
        key = hashlib.sha1(f"{self.root}\0{model_tag}".encode()).hexdigest()[:16]
        # format 2 lives next to 0.1's file (<key>.npz), which is left as it was and no longer read
        self.file = home() / "index" / f"{key}.v{INDEX_FORMAT}.npz"
        self.items: list[dict] = []
        self.vecs = np.zeros((0, 1024), np.float32)
        if self.file.exists():
            z = np.load(self.file, allow_pickle=False)
            self.items, self.vecs = json.loads(str(z["items"])), z["vecs"]

    def save(self) -> None:
        self.file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.file.with_name(self.file.stem + ".tmp.npz")
        np.savez(tmp, items=json.dumps(self.items, ensure_ascii=False), vecs=self.vecs, root=str(self.root),
                 format=INDEX_FORMAT)
        os.replace(tmp, self.file)

    def update(self, emb_factory: Callable[[], Embedder], kinds: Iterable[str] = KINDS,
               progress: Callable[[int, int, str], None] = lambda n, total, path: None,
               cancel: Optional[threading.Event] = None) -> dict:
        """Embed new or changed files; drop rows of files that are gone or changed. Saves every 25 files."""
        kinds = tuple(kinds)
        files = scan(self.root, kinds)
        stat = {}
        for p in files:
            st = p.stat()
            stat[str(p)] = (st.st_mtime, st.st_size)
        known: dict = {}
        for r in self.items:
            known.setdefault(r["path"], (r["mtime"], r["size"]))
        keep = [i for i, r in enumerate(self.items)
                if stat.get(r["path"]) == (r["mtime"], r["size"]) or (r["kind"] not in kinds and Path(r["path"]).exists())]
        self.items, self.vecs = [self.items[i] for i in keep], self.vecs[keep]
        todo = [p for p in files if known.get(str(p)) != stat[str(p)]]
        emb, added, failed, t0 = None, 0, [], time.time()
        for n, p in enumerate(todo, 1):
            if cancel is not None and cancel.is_set():
                break
            emb = emb or emb_factory()
            mtime, size = stat[str(p)]
            try:
                kind = kind_of(p)
                if kind == "image":
                    rows = [({"path": str(p), "kind": "image", "start": 0.0, "end": 0.0}, emb.image(p))]
                else:
                    dur = duration(p) if kind == "video" else audio_duration(p)
                    run = emb.window if kind == "video" else emb.audio_window
                    rows = [({"path": str(p), "kind": kind, "start": s, "end": e}, run(p, s, e)) for s, e in windows(dur)]
            except Exception as exc:                   # noqa: BLE001 — one bad file must not stop the rest
                failed.append({"path": str(p), "error": str(exc)[:200]})
                continue
            for meta, v in rows:
                self.items.append({**meta, "mtime": mtime, "size": size})
                self.vecs = np.concatenate([self.vecs, v[None].astype(np.float32)])
            added += 1
            progress(n, len(todo), str(p))
            if n % 25 == 0:
                self.save()
        self.save()
        return {"files": len(files), "embedded": added, "failed": failed, "rows": len(self.items),
                "seconds": round(time.time() - t0, 1)}

    def search(self, qvec_by_kind: dict, kinds: Iterable[str] = KINDS, top: int = 10) -> list[dict]:
        if not self.items:
            return []
        hits = []
        for kind in kinds:
            idx = [i for i, r in enumerate(self.items) if r["kind"] == kind]
            if not idx or kind not in qvec_by_kind:
                continue
            s = self.vecs[idx] @ qvec_by_kind[kind]
            hits += [(float(s[j]), idx[j]) for j in np.argsort(-s)[: top * 3]]
        hits.sort(key=lambda h: -h[0])
        out, seen = [], set()
        for score, i in hits:
            r = self.items[i]
            key = (r["path"], r["start"])
            if key in seen:
                continue
            seen.add(key)
            row = {"path": r["path"], "kind": r["kind"], "score": round(score, 4)}
            if r["kind"] in ("video", "audio"):
                row.update(start=r["start"], end=r["end"])
            out.append(row)
            if len(out) == top:
                break
        return out


_EMB: dict = {}
_EMB_LOCK = threading.Lock()


def embedder(model: Optional[str] = None) -> Embedder:
    """One loaded model per process (per model spec)."""
    with _EMB_LOCK:
        if model not in _EMB:
            _EMB[model] = Embedder(model)
        return _EMB[model]


def _tag(model: Optional[str]) -> str:
    return model or os.environ.get("WEMM_MODEL") or "default"


def index(root, *, kinds: Iterable[str] = KINDS, model: Optional[str] = None,
          progress: Callable[[int, int, str], None] = lambda n, total, path: None,
          cancel: Optional[threading.Event] = None) -> dict:
    root = Path(root).expanduser()
    if not root.is_dir():
        raise SearchError("not_found", f"folder not found: {root}")
    return Index(root, _tag(model)).update(lambda: embedder(model), kinds, progress, cancel)


def find(query: str, root, *, kinds: Iterable[str] = KINDS, top: int = 10, update: bool = True,
         model: Optional[str] = None, progress: Callable[[int, int, str], None] = lambda n, total, path: None,
         cancel: Optional[threading.Event] = None) -> dict:
    """Update the folder's index (unless ``update=False``), then rank its images, video and audio windows for
    ``query``."""
    root = Path(root).expanduser()
    if not root.is_dir():
        raise SearchError("not_found", f"folder not found: {root}")
    kinds = tuple(kinds)
    ix = Index(root, _tag(model))
    info = ix.update(lambda: embedder(model), kinds, progress, cancel) if update else {"rows": len(ix.items)}
    if not query:
        return {"index": info, "results": []}
    emb = embedder(model)
    q = {k: emb.query(query, k) for k in kinds}
    return {"index": info, "results": ix.search(q, kinds, top)}

"""MCP server: find images, video moments and sounds in a local folder by description, and compare texts, media
and mixed inputs.

    wemm-mlx mcp            # stdio; register it in your client, e.g.
    claude mcp add wemm-mlx -- wemm-mlx mcp

The model loads on the first call (about 2 s) and stays in memory; indexes are shared with the CLI.
"""
from __future__ import annotations

import os
from typing import Literal, Optional

_MODEL: Optional[str] = None


def _kinds(kind: str) -> tuple:
    from .search import KINDS
    return KINDS if kind == "all" else (kind,)


def find_media(folder: str, query: str, kind: Literal["all", "image", "video", "audio"] = "all", top: int = 10,
               update: bool = True) -> dict:
    """Find pictures, video moments and sounds in a local folder that match a description in any language
    ("the slide with the revenue chart", "where the cat jumps on the table", "a doorbell ringing"). Files are only
    read. The first call on a folder indexes it (images, 10 s video windows, 10 s audio windows); later calls only embed
    new or changed files. Returns ranked {path, kind, score, start?, end?}; video and audio hits carry their window in
    seconds."""
    from .search import SearchError, find
    top = max(1, min(int(top), 100))
    try:
        return {"ok": True, **find(query, os.path.expanduser(folder), kinds=_kinds(kind), top=top, update=update,
                                   model=_MODEL)}
    except SearchError as e:
        return {"ok": False, "error": e.code, "detail": e.detail}


def index_folder(folder: str, kind: Literal["all", "image", "video", "audio"] = "all") -> dict:
    """Build or refresh the search index of a local folder ahead of time (same index find_media uses)."""
    from .search import SearchError, index
    try:
        return {"ok": True, **index(os.path.expanduser(folder), kinds=_kinds(kind), model=_MODEL)}
    except SearchError as e:
        return {"ok": False, "error": e.code, "detail": e.detail}


def rank_media(query: str, paths: list[str]) -> dict:
    """Score given image, video (first 10 s) or audio files (first 10 s) against a description and return them best
    first. Use it to pick the best match among a few candidates without indexing a folder."""
    from .search import SearchError, embedder, kind_of
    from pathlib import Path
    emb = embedder(_MODEL)
    out = []
    for p in paths:
        path = Path(os.path.expanduser(p))
        if not path.is_file():
            out.append({"path": p, "error": "not_found"})
            continue
        k = kind_of(path)
        try:
            v = (emb.image(path) if k == "image" else emb.window(path, 0.0, 10.0) if k == "video"
                 else emb.audio_window(path, 0.0, 10.0))
        except (SearchError, OSError, ValueError) as e:
            out.append({"path": p, "error": str(e)[:200]})
            continue
        out.append({"path": p, "kind": k, "score": round(float(v @ emb.query(query, k)), 4)})
    out.sort(key=lambda r: -r.get("score", -9))
    return {"ok": True, "results": out}


def compare(items: list, dimension: Optional[int] = None) -> dict:
    """Embed several inputs and return their cosine similarity matrix. Each item is one input:
    a string (text); an object with any of text, image, video, audio (file paths), use_audio_in_video (bool) and
    instruction, combined as Tencent's processor allows (text + one image, or text + one video with its own or a
    separate soundtrack, or text + one audio); or a list mixing strings and {"image"|"video"|"audio": path} parts
    for interleaved input ("Compare", {"image": "a.png"}, "with", {"audio": "b.wav"}). dimension: 64..1024."""
    import numpy as np
    from .search import SearchError, embedder
    emb = embedder(_MODEL)
    rows, errors = [], []
    for n, it in enumerate(items):
        try:
            if isinstance(it, str):
                inp = emb.pre(text=it)
            elif isinstance(it, list):
                inp = emb.pre.message(it)
            else:
                kw = {k: (os.path.expanduser(v) if k in ("image", "video", "audio") else v) for k, v in it.items()}
                inp = emb.pre(**kw)
            rows.append(emb._run(inp))
        except (SearchError, OSError, ValueError, TypeError) as e:
            errors.append({"item": n, "error": str(e)[:200]})
    if errors:
        return {"ok": False, "error": "embed_failed", "detail": errors}
    m = np.stack(rows)
    if dimension:
        m = m[:, :dimension] / np.linalg.norm(m[:, :dimension], axis=1, keepdims=True)
    return {"ok": True, "similarity": np.round(m.astype(np.float64) @ m.T.astype(np.float64), 4).tolist()}


def build(model: Optional[str] = None):
    global _MODEL
    _MODEL = model
    try:
        from mcp.server.mcpserver import MCPServer as Server          # mcp 2.x
    except ImportError:
        try:
            from mcp.server.fastmcp import FastMCP as Server          # mcp 1.x
        except ImportError as e:
            raise SystemExit("the MCP server needs the extra: pip install 'wemm-embedding-mlx[mcp]'") from e
    server = Server("wemm-mlx")
    for fn in (find_media, index_folder, rank_media, compare):
        server.tool()(fn)
    return server


def main(model: Optional[str] = None) -> None:
    build(model).run()


if __name__ == "__main__":
    main()

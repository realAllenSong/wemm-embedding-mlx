"""MCP server: find images and video moments in a local folder by description, and compare texts with media.

    wemm-mlx mcp            # stdio; register it in your client, e.g.
    claude mcp add wemm-mlx -- wemm-mlx mcp

The model loads on the first call (about 2 s) and stays in memory; indexes are shared with the CLI.
"""
from __future__ import annotations

import os
from typing import Literal, Optional

_MODEL: Optional[str] = None


def _kinds(kind: str) -> tuple:
    return ("image", "video") if kind == "all" else (kind,)


def find_media(folder: str, query: str, kind: Literal["all", "image", "video"] = "all", top: int = 10,
               update: bool = True) -> dict:
    """Find pictures and video moments in a local folder that match a description in any language
    ("the slide with the revenue chart", "where the cat jumps on the table"). Files are only read. The first call on a
    folder indexes it (~0.5 s per image, ~0.3 s per 10 s of video); later calls only embed new or changed files.
    Returns ranked {path, kind, score, start?, end?}; video hits carry the 10-second window in seconds."""
    from .search import SearchError, find
    top = max(1, min(int(top), 100))
    try:
        return {"ok": True, **find(query, os.path.expanduser(folder), kinds=_kinds(kind), top=top, update=update,
                                   model=_MODEL)}
    except SearchError as e:
        return {"ok": False, "error": e.code, "detail": e.detail}


def index_folder(folder: str, kind: Literal["all", "image", "video"] = "all") -> dict:
    """Build or refresh the search index of a local folder ahead of time (same index find_media uses)."""
    from .search import SearchError, index
    try:
        return {"ok": True, **index(os.path.expanduser(folder), kinds=_kinds(kind), model=_MODEL)}
    except SearchError as e:
        return {"ok": False, "error": e.code, "detail": e.detail}


def rank_media(query: str, paths: list[str]) -> dict:
    """Score given image files (or video files, first 10 s) against a description and return them best first.
    Use it to pick the best match among a few candidates without indexing a folder."""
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
            v = emb.image(path) if k == "image" else emb.window(path, 0.0, 10.0)
        except (SearchError, OSError) as e:
            out.append({"path": p, "error": str(e)[:200]})
            continue
        out.append({"path": p, "kind": k, "score": round(float(v @ emb.query(query, k)), 4)})
    out.sort(key=lambda r: -r.get("score", -9))
    return {"ok": True, "results": out}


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
    for fn in (find_media, index_folder, rank_media):
        server.tool()(fn)
    return server


def main(model: Optional[str] = None) -> None:
    build(model).run()


if __name__ == "__main__":
    main()

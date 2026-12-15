"""wemm-mlx: find pictures, video moments and sounds by describing them; embed text, images, video, audio and mixes
of them; convert weights.

    wemm-mlx find "the chart of monthly spending" --in ~/Pictures/Screenshots
    wemm-mlx find "where the octopus logo shows" --in ~/Movies --kind video --json
    wemm-mlx find "a dog barking" --in ~/Recordings --kind audio
    wemm-mlx index ~/Pictures/Screenshots           # build or refresh the index ahead of time
    wemm-mlx embed --text "a red bicycle" --image bike.jpg --audio bell.m4a --out vecs.npy
    wemm-mlx embed --clip talk.mp4 --with-audio --mixed '["my bike", {"image": "bike.jpg"}]'
    wemm-mlx download [bf16|8bit|4bit|REPO|FOLDER]
    wemm-mlx convert tencent/WeMM-Embedding-Omni-0.9B out/ [--bits 8]
    wemm-mlx mcp                                    # MCP server on stdio (needs the [mcp] extra)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__


def _err(code: str, detail: str, as_json: bool) -> int:
    if as_json:
        print(json.dumps({"ok": False, "error": code, "detail": detail}, ensure_ascii=False))
    else:
        print(f"error: {detail or code}", file=sys.stderr)
    return 2 if code in ("bad_args", "not_found") else 1


def _kinds(k: str) -> tuple:
    from .search import KINDS
    return KINDS if k == "all" else (k,)


def _progress(quiet: bool):
    def show(n, total, path):
        if not quiet:
            print(f"\r  indexing {n}/{total}  {Path(path).name[:60]:<60}", end="", file=sys.stderr, flush=True)
            if n == total:
                print(file=sys.stderr)
    return show


def _show(path: str) -> str:
    """A path relative to the current folder when it is inside it, else as stored."""
    try:
        return str(Path(path).relative_to(Path.cwd().resolve()))
    except ValueError:
        return path


def _ts(s: float) -> str:
    return f"{int(s // 60)}:{int(s % 60):02d}"


def cmd_find(a) -> int:
    from .search import SearchError, find
    if not 1 <= a.top <= 100:
        return _err("bad_args", "--top must be between 1 and 100", a.json)
    parts = []
    try:  # several --in folders: one model load, results merged by score
        for folder in a.folder:
            parts.append(find(a.query or "", folder, kinds=_kinds(a.kind), top=a.top, update=not a.no_update,
                              model=a.model, progress=_progress(a.json or a.quiet)))
    except SearchError as e:
        return _err(e.code, e.detail, a.json)
    results = sorted((r for p in parts for r in p["results"]), key=lambda r: -r["score"])[:a.top]
    res = {"index": parts[0]["index"] if len(parts) == 1 else [p["index"] for p in parts], "results": results}
    if a.json:
        print(json.dumps({"ok": True, **res}, ensure_ascii=False))
        return 0
    for info in (p["index"] for p in parts):
        if "embedded" in info and not a.quiet:
            print(f"index: {info['rows']} items ({info['embedded']} new, {len(info['failed'])} failed, "
                  f"{info['seconds']} s)", file=sys.stderr)
    for r in res["results"]:
        where = f"  {_ts(r['start'])}-{_ts(r['end'])}" if r["kind"] in ("video", "audio") else ""
        print(f"{r['score']:.3f}  {_show(r['path'])}{where}")
    return 0


def cmd_index(a) -> int:
    from .search import SearchError, index
    try:
        info = index(a.folder, kinds=_kinds(a.kind), model=a.model, progress=_progress(a.json))
    except SearchError as e:
        return _err(e.code, e.detail, a.json)
    print(json.dumps({"ok": True, **info}, ensure_ascii=False) if a.json else
          f"{info['rows']} items, {info['embedded']} files embedded, {len(info['failed'])} failed, {info['seconds']} s")
    return 0


def cmd_embed(a) -> int:
    import numpy as np
    from .search import Embedder, SearchError
    if not (a.text or a.image or a.video or a.audio or a.clip or a.mixed):
        return _err("bad_args", "give --text, --image, --video, --audio, --clip or --mixed", a.json)
    mixed = []
    for m in a.mixed or []:
        try:
            mixed.append(json.loads(m))
        except json.JSONDecodeError as e:
            return _err("bad_args", f"--mixed must be JSON: {e}", a.json)
    emb = Embedder(a.model)
    rows, labels = [], []
    try:
        for t in a.text or []:
            rows.append(emb.text(t, a.instruction)); labels.append({"text": t})
        for p in a.image or []:
            rows.append(emb.image(p)); labels.append({"image": p})
        for v in a.video or []:
            path, _, span = v.partition("@")
            s, _, e = (span or "0-10").partition("-")
            rows.append(emb.window(path, float(s), float(e))); labels.append({"video": path, "start": float(s), "end": float(e)})
        for v in a.audio or []:
            path, _, span = v.partition("@")
            s, _, e = span.partition("-")
            s, e = (float(s), float(e)) if span else (None, None)
            rows.append(emb.audio(path, s, e)); labels.append({"audio": path, **({"start": s, "end": e} if span else {})})
        for v in a.clip or []:
            rows.append(emb.clip(v, a.with_audio)); labels.append({"clip": v, "with_audio": a.with_audio})
        for parts in mixed:
            rows.append(emb.message(parts)); labels.append({"mixed": parts})
    except (SearchError, OSError, ValueError) as e:
        return _err("embed_failed", str(e), a.json)
    m = np.stack(rows)
    if a.dim:
        m = m[:, : a.dim] / np.linalg.norm(m[:, : a.dim], axis=1, keepdims=True)
    if a.out:
        np.save(a.out, m.astype(np.float32))
    out = {"ok": True, "shape": list(m.shape), "inputs": labels, "out": a.out,
           "similarity": np.round(m.astype(np.float64) @ m.T.astype(np.float64), 4).tolist()}
    if not a.out:
        out["vectors"] = np.round(m.astype(np.float64), 6).tolist()
    print(json.dumps(out, ensure_ascii=False))
    return 0


def cmd_download(a) -> int:
    from .hub import resolve
    path = resolve(a.model or a.variant)
    print(json.dumps({"ok": True, "path": str(path)}) if a.json else path)
    return 0


def cmd_convert(a) -> int:
    from .convert import convert
    out = convert(a.src, a.out, bits=a.bits, group_size=a.group_size)
    print(out)
    return 0


def cmd_mcp(a) -> int:
    from .mcp_server import main
    main(model=a.model)
    return 0


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="wemm-mlx", description="WeMM-Embedding-Omni on Apple silicon (MLX).",
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--version", action="version",
                   version=f"wemm-mlx {__version__}\nBased on wemm-embedding-mlx by Zhiyuan Song "
                           "(https://github.com/realAllenSong/wemm-embedding-mlx). AGPL-3.0; see NOTICE.\n"
                           "Model: Tencent WeMM-Embedding-Omni (Apache-2.0).")
    p.add_argument("--model", help="model folder, Hugging Face repo, or bf16 / 8bit / 4bit (default: $WEMM_MODEL or bf16)")
    sub = p.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("find", help="find images, video moments and sounds in a folder by description")
    f.add_argument("query", nargs="?", default="", help="what you are looking for, in any language")
    f.add_argument("--in", dest="folder", required=True, action="append",
                   help="folder to search (read only; indexed on first use); repeat for several folders")
    f.add_argument("--kind", choices=("all", "image", "video", "audio"), default="all")
    f.add_argument("--top", type=int, default=10)
    f.add_argument("--no-update", action="store_true", help="search the existing index without looking for new files")
    f.add_argument("--json", action="store_true")
    f.add_argument("-q", "--quiet", action="store_true")
    f.set_defaults(fn=cmd_find)

    i = sub.add_parser("index", help="build or refresh a folder's index")
    i.add_argument("folder")
    i.add_argument("--kind", choices=("all", "image", "video", "audio"), default="all")
    i.add_argument("--json", action="store_true")
    i.set_defaults(fn=cmd_index)

    e = sub.add_parser("embed", help="embed texts, images, video, audio or mixed inputs; prints JSON (vectors or a .npy path)")
    e.add_argument("--text", action="append")
    e.add_argument("--instruction", help="task instruction prepended to every --text (as upstream)")
    e.add_argument("--image", action="append")
    e.add_argument("--video", action="append", metavar="PATH[@START-END]",
                   help="a search window: 1 fps frames, no sound; seconds, default 0-10")
    e.add_argument("--audio", action="append", metavar="PATH[@START-END]",
                   help="an audio file (wav, mp3, m4a, flac, ...); whole file up to 360 s unless a span is given")
    e.add_argument("--clip", action="append", metavar="PATH", help="a whole video as upstream reads it (1 fps, <= 64 frames)")
    e.add_argument("--with-audio", action="store_true", help="include each --clip's own soundtrack")
    e.add_argument("--mixed", action="append", metavar="JSON",
                   help='one input mixing text and media, e.g. \'["caption", {"image": "a.png"}, {"audio": "b.wav"}]\'')
    e.add_argument("--dim", type=int, help="truncate to this many dimensions (Matryoshka) and re-normalise")
    e.add_argument("--out", help="write an (n, d) float32 .npy instead of printing vectors")
    e.add_argument("--json", action="store_true", help=argparse.SUPPRESS)
    e.set_defaults(fn=cmd_embed, json=True)

    d = sub.add_parser("download", help="download weights and print the local folder")
    d.add_argument("variant", nargs="?", choices=("bf16", "8bit", "4bit"))
    d.add_argument("--json", action="store_true")
    d.set_defaults(fn=cmd_download)

    c = sub.add_parser("convert", help="convert Tencent's checkpoint to an MLX folder (optionally quantized)")
    c.add_argument("src", nargs="?", default="tencent/WeMM-Embedding-Omni-0.9B")
    c.add_argument("out")
    c.add_argument("--bits", type=int, choices=(4, 8))
    c.add_argument("--group-size", type=int, default=64)
    c.set_defaults(fn=cmd_convert)

    m = sub.add_parser("mcp", help="run the MCP server on stdio")
    m.set_defaults(fn=cmd_mcp)
    return p


def main(argv=None) -> int:
    a = parser().parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())

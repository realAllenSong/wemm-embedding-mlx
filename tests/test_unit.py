"""No model needed: position layout, preprocessing, the incremental index, the CLI and the MCP surface."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from wemm_mlx import search as ms
from wemm_mlx.model import rope_index
from wemm_mlx.preprocess import _patchify, smart_resize


def test_rope_index_text_only_advances_all_axes_together():
    pos = rope_index(np.array([1, 2, 3, 4]), [], {9})
    assert pos.tolist() == [[0, 1, 2, 3]] * 3


def test_rope_index_image_block_then_text_resumes_after_max():
    ids = np.array([1, 2] + [9] * 6 + [3, 4])                 # a (1, 4, 6) grid -> 1*2*3 = 6 pad tokens
    pos = rope_index(ids, [(1, 4, 6)], {9})
    assert pos[:, :2].tolist() == [[0, 1]] * 3
    block = pos[:, 2:8]
    assert block[0].tolist() == [2] * 6
    assert block[1].tolist() == [2, 2, 2, 3, 3, 3]
    assert block[2].tolist() == [2, 3, 4, 2, 3, 4]
    assert pos[:, 8].tolist() == [5, 5, 5] and pos[:, 9].tolist() == [6, 6, 6]


@pytest.mark.parametrize("h,w", [(100, 100), (1080, 1920), (32, 4000), (3000, 20)])
def test_smart_resize_keeps_factor_and_bounds(h, w):
    rh, rw = smart_resize(h, w)
    assert rh % 32 == 0 and rw % 32 == 0
    assert 4 * 32 * 32 <= rh * rw <= 16384 * 32 * 32


@pytest.mark.parametrize("t", [1, 2])
def test_patches_match_grid(t):
    patches, grid = _patchify(np.zeros((t, 64, 96, 3), np.uint8))
    assert grid == (1, 4, 6)
    assert patches.shape == (24, 3 * 2 * 16 * 16) and patches.dtype == np.float32
    assert np.allclose(patches, -1.0)


class FakeEmbedder:
    def __init__(self):
        self.calls = []

    def _vec(self, seed):
        v = np.random.default_rng(seed).standard_normal(1024).astype(np.float32)
        return v / np.linalg.norm(v)

    def image(self, path):
        self.calls.append(Path(path).name)
        return self._vec(len(Path(path).name))

    def window(self, path, s, e):
        self.calls.append((Path(path).name, s))
        return self._vec(int(s) + 1)

    def query(self, text, kind):
        return self._vec(len(text))


@pytest.fixture
def media(tmp_path, monkeypatch):
    monkeypatch.setenv("WEMM_MLX_HOME", str(tmp_path / "home"))
    root = tmp_path / "shots"
    root.mkdir()
    for name in ("a.png", "bb.jpg", ".hidden.png"):
        Image.new("RGB", (40, 30), "white").save(root / name)
    (root / "notes.txt").write_text("not media")
    return root


def test_index_is_incremental_and_follows_changes(media):
    emb = FakeEmbedder()
    info = ms.Index(media).update(lambda: emb)
    assert info["embedded"] == 2 and info["rows"] == 2 and sorted(emb.calls) == ["a.png", "bb.jpg"]
    emb.calls.clear()
    assert ms.Index(media).update(lambda: emb)["embedded"] == 0 and emb.calls == []
    Image.new("RGB", (50, 30), "black").save(media / "a.png")
    os.utime(media / "a.png", (1, 1))
    (media / "bb.jpg").unlink()
    ix = ms.Index(media)
    info = ix.update(lambda: emb)
    assert emb.calls == ["a.png"] and info["rows"] == 1 and ix.items[0]["path"].endswith("a.png")


def test_index_never_writes_into_the_searched_folder(media):
    before = sorted(p.name for p in media.iterdir())
    ms.Index(media).update(lambda: FakeEmbedder())
    assert sorted(p.name for p in media.iterdir()) == before


def test_video_is_cut_into_ten_second_windows(media, monkeypatch):
    (media / "clip.mp4").write_bytes(b"\0")
    monkeypatch.setattr(ms, "duration", lambda p: 25.0)
    emb = FakeEmbedder()
    ix = ms.Index(media)
    ix.update(lambda: emb, kinds=("video",))
    assert [(r["start"], r["end"]) for r in ix.items] == [(0.0, 10.0), (10.0, 20.0), (20.0, 25.0)]


def test_search_ranks_by_query_and_skips_failures(media):
    class Broken(FakeEmbedder):
        def image(self, path):
            if Path(path).name == "bb.jpg":
                raise OSError("bad file")
            return super().image(path)
    ix = ms.Index(media)
    info = ix.update(lambda: Broken())
    assert info["embedded"] == 1 and info["failed"][0]["path"].endswith("bb.jpg")
    hits = ix.search({"image": FakeEmbedder()._vec(len("a.png"))}, ("image",), top=5)
    assert hits[0]["path"].endswith("a.png") and hits[0]["score"] == pytest.approx(1.0, abs=1e-4)


def test_cli_find_json_and_errors(media, monkeypatch, capsys):
    from wemm_mlx import cli
    fake = FakeEmbedder()
    monkeypatch.setattr(ms, "embedder", lambda model=None: fake)
    assert cli.main(["find", "a.png", "--in", str(media), "--kind", "image", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] and out["results"][0]["path"].endswith("a.png") and out["index"]["embedded"] == 2
    assert cli.main(["find", "x", "--in", str(media / "nope"), "--json"]) == 2
    assert json.loads(capsys.readouterr().out)["error"] == "not_found"
    assert cli.main(["find", "x", "--in", str(media), "--top", "0", "--json"]) == 2


def test_mcp_tools_registered(media, monkeypatch):
    pytest.importorskip("mcp")
    import asyncio
    from wemm_mlx import mcp_server
    server = mcp_server.build()
    names = {t.name for t in asyncio.run(server.list_tools())}
    assert names == {"find_media", "index_folder", "rank_media"}
    monkeypatch.setattr(ms, "embedder", lambda model=None: FakeEmbedder())
    res = mcp_server.find_media(str(media), "a.png", kind="image", top=3)
    assert res["ok"] and res["results"][0]["path"].endswith("a.png")
    assert mcp_server.find_media(str(media / "nope"), "x")["error"] == "not_found"


def test_hub_prefers_mlx_repo_then_falls_back_to_tencent(monkeypatch, tmp_path):
    from wemm_mlx import hub
    calls = []

    def fake(repo, original):
        calls.append((repo, original))
        if repo == hub.MLX_REPO:
            raise OSError("404")
        return tmp_path
    monkeypatch.delenv("WEMM_MODEL", raising=False)
    monkeypatch.setattr(hub, "_download", fake)
    assert hub.resolve() == tmp_path
    assert calls == [(hub.MLX_REPO, False), (hub.ORIGINAL_REPO, True)]
    calls.clear()
    hub.resolve("8bit")
    assert calls == [(hub.MLX_REPO + "-8bit", False)]
    assert hub.resolve(str(tmp_path)) == tmp_path                # a local folder is used as is
    monkeypatch.setenv("WEMM_MODEL", str(tmp_path))
    assert hub.resolve() == tmp_path

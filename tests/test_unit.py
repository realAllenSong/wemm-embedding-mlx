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
    rh, rw = smart_resize(h, w, 32, 64 * 32 * 32, 8192 * 32 * 32)       # upstream's image policy
    assert rh % 32 == 0 and rw % 32 == 0
    assert 64 * 32 * 32 <= rh * rw <= 8192 * 32 * 32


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

    def audio_window(self, path, s, e):
        self.calls.append((Path(path).name, s))
        return self._vec(int(s) + 7)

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
    assert names == {"find_media", "index_folder", "rank_media", "compare"}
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


# ------------------------------------------------------------------------------------------------ audio and mixed input
from wemm_mlx import media as M  # noqa: E402
from wemm_mlx.preprocess import Preprocessor, _pair_means, _split_audio  # noqa: E402


def test_rope_index_image_then_video_groups_in_order():
    ids = np.array([1] + [9] * 2 + [2] + [8] * 2 + [3] + [8] * 2 + [4])
    pos = rope_index(ids, [(1, 2, 4), (1, 2, 4), (1, 2, 4)], {8, 9})
    assert pos[:, 0].tolist() == [0, 0, 0]
    assert pos[:, 1:3].tolist() == [[1, 1], [1, 1], [1, 2]]
    assert pos[:, 3].tolist() == [3, 3, 3]                     # text resumes after the block's max
    assert pos[:, 4:6].tolist() == [[4, 4], [4, 4], [4, 5]]
    assert pos[:, -1].tolist() == [9, 9, 9]


def test_resample_keeps_a_tone_and_length():
    t = np.arange(44100) / 44100
    y = M.resample(np.sin(2 * np.pi * 440 * t).astype(np.float32), 44100, 16000)
    assert y.shape == (16000,)
    spec = np.abs(np.fft.rfft(y))
    assert abs(int(np.argmax(spec)) - 440) <= 1
    assert M.resample(y, 16000, 16000) is y


@pytest.mark.parametrize("seconds,chunks", [(0.3, 1), (3, 1), (30, 1), (30.01, 2), (65, 3)])
def test_whisper_features_chunk_by_30_seconds(seconds, chunks):
    feats, n = M.whisper_features(np.zeros(int(seconds * 16000), np.float32))
    assert feats.shape == (chunks, 80, 3000) and feats.dtype == np.float32 and n == 150 * chunks


def test_standalone_audio_groups_of_five_seconds():
    sizes, stamps = Preprocessor._audio_groups(150, 7.0)       # 7 s: 25 + 10 real tokens, 115 padding tokens
    assert stamps == [0.0, 5.0] and sizes == [25, 125]
    sizes, stamps = Preprocessor._audio_groups(150, 3.0)
    assert stamps == [0.0] and sizes == [150]


def test_video_timestamps_and_audio_split_follow_upstream():
    assert _pair_means([0.0, 1.0, 2.0, 3.0, 4.0]) == [0.5, 2.5, 4.0]
    assert _split_audio(150, 3, 10.0) == [10, 10, 130]          # 2 frames at 1 fps = 2 s = 10 audio tokens


def test_audio_encoder_shapes():
    import mlx.core as mx
    from wemm_mlx.whisper import AudioEncoder
    cfg = {"d_model": 32, "num_mel_bins": 80, "max_source_positions": 1500, "encoder_layers": 1,
           "encoder_attention_heads": 4, "encoder_ffn_dim": 64, "second_per_window": 0.2, "second_stride": 0.2,
           "qformer_config": {"hidden_size": 32, "num_attention_heads": 4, "intermediate_size": 64,
                              "num_hidden_layers": 2, "encoder_width": 32, "out_hidden_size": 48, "query_length": 1}}
    enc = AudioEncoder(cfg)
    out = enc(mx.zeros((2, 80, 3000)))
    assert out.shape == (300, 48)


def test_audio_files_are_cut_into_ten_second_windows(media, monkeypatch):
    (media / "talk.m4a").write_bytes(b"\0")
    (media / "beep.wav").write_bytes(b"\0")
    monkeypatch.setattr(ms, "audio_duration", lambda p: 21.5 if p.name == "talk.m4a" else 0.4)
    emb = FakeEmbedder()
    ix = ms.Index(media)
    ix.update(lambda: emb, kinds=("audio",))
    rows = sorted((Path(r["path"]).name, r["start"], r["end"]) for r in ix.items)
    assert rows == [("beep.wav", 0.0, 0.4), ("talk.m4a", 0.0, 10.0), ("talk.m4a", 10.0, 20.0),
                    ("talk.m4a", 20.0, 21.5)]
    assert all(r["kind"] == "audio" for r in ix.items) and ix.file.name.endswith(".v2.npz")
    hits = ix.search({"audio": FakeEmbedder()._vec(17)}, ("audio",), top=1)
    assert hits[0]["start"] == 10.0 and hits[0]["path"].endswith("talk.m4a")


def test_cli_embed_needs_an_input(capsys):
    from wemm_mlx import cli
    assert cli.main(["embed"]) == 2
    assert json.loads(capsys.readouterr().out)["error"] == "bad_args"
    assert cli.main(["embed", "--mixed", "[not json"]) == 2

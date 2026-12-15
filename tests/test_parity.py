"""Parity with Tencent's Transformers implementation on the public fixture (tests/ref.npz, from tools/make_ref.py).

For every sample in tests/fixture_samples.py: identical token ids and grids, pixels and audio features within float
tolerance, and the embedding's cosine with upstream fp32.

    WEMM_MODEL=/path/to/WeMM-Embedding-Omni-0.9B python -m pytest tests
"""
import os
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from fixture_samples import SAMPLES, resolve
from wemm_mlx import Preprocessor, WeMMEmbedding

HERE = Path(__file__).parent
MODEL = os.environ.get("WEMM_MODEL")
REF = np.load(HERE / "ref.npz")
STRIDE = 97
IDS = range(len(SAMPLES))


def ref(i):
    return {k.split(":", 1)[1]: REF[k] for k in REF.files if k.startswith(f"{i}:")}


def cos(a, b):
    return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))


def prepare(pre, spec):
    return pre.message(spec["message"]) if "message" in spec else pre(**resolve(spec["call"]))


@pytest.fixture(scope="module")
def pre():
    if not MODEL:
        pytest.skip("set WEMM_MODEL to the checkpoint folder")
    return Preprocessor(MODEL)


@pytest.fixture(scope="module")
def inputs(pre):
    return [prepare(pre, spec) for _, spec in SAMPLES]


@pytest.mark.parametrize("i", IDS, ids=[n for n, _ in SAMPLES])
def test_inputs_match_upstream(inputs, i):
    r, got = ref(i), inputs[i]
    assert np.array_equal(np.asarray(got["input_ids"]), r["input_ids"])
    for k in ("image_grid_thw", "video_grid_thw"):
        assert (k in r) == (k in got) and (k not in r or np.array_equal(got[k], r[k]))
    if "pixel_values" in r:
        assert np.abs(got["pixel_values"] - r["pixel_values"]).max() < 1e-5
    for k in ("pixel_values_videos", "audio_feature"):
        assert (k + ":sub" in r) == (k in got)
        if k in got:
            assert list(got[k].shape) == r[k + ":shape"].tolist()
            assert np.abs(got[k].reshape(-1)[::STRIDE] - r[k + ":sub"]).max() < 2e-4
            assert abs(got[k].astype(np.float64).sum() - r[k + ":sum"][0]) < 1e-5 * r[k + ":sum"][1] + 1e-3


@pytest.fixture(scope="module", params=[("bf16", mx.bfloat16), ("fp32", mx.float32)], ids=lambda p: p[0])
def model(request, pre):
    return request.param[0], WeMMEmbedding.load(MODEL, dtype=request.param[1])


@pytest.mark.parametrize("i", IDS, ids=[n for n, _ in SAMPLES])
def test_embedding_matches_upstream(model, inputs, i):
    """fp32 must reach 0.999 against upstream fp32 (it lands near 0.99999); bf16 must be about as close to upstream
    fp32 as upstream's own bf16 run is (within 1e-3) and never below 0.99."""
    name, m = model
    r = ref(i)
    got = cos(m.embed(**inputs[i]), r["emb_fp32"])
    floor = 0.999 if name == "fp32" else max(0.99, min(0.999, cos(r["emb_bf16"], r["emb_fp32"]) - 1e-3))
    assert got >= floor, (got, floor)

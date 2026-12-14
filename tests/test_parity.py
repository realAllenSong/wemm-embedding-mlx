"""Parity with the upstream Transformers implementation (fixture from tools/make_ref.py).

    WEMM_MODEL=/path/to/WeMM-Embedding-Omni-0.9B python -m pytest tests
"""
import os
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
from PIL import Image

from wemm_mlx import Preprocessor, WeMMEmbedding

HERE = Path(__file__).parent
MODEL = os.environ.get("WEMM_MODEL")
pytestmark = pytest.mark.skipif(not MODEL, reason="set WEMM_MODEL to the checkpoint folder")
REF = np.load(HERE / "ref.npz")
TEXTS = [("A dog runs on the grass.", None),
         ("谷歌发布了新的 Gemini 模型，主打长上下文", "Find the video moment that matches this description"),
         ("The meeting moved to Thursday because the venue was double-booked. " * 8, None)]


def sample(i):
    return {k.split(":", 1)[1]: REF[k] for k in REF.files if k.startswith(f"{i}:")}


def cos(a, b):
    return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))


def check(v, ref, floor):
    """fp32 must match upstream fp32; bf16 must be as close to it as upstream's own bf16 run (within 5e-4)."""
    if floor is None:
        floor = min(0.999, cos(ref["emb_bf16"], ref["emb_fp32"]) - 5e-4)
    got = cos(v, ref["emb_fp32"])
    assert got >= floor, (got, floor)


@pytest.fixture(scope="module", params=[("bf16", mx.bfloat16, None), ("fp32", mx.float32, 0.9999)], ids=lambda p: p[0])
def model(request):
    name, dtype, floor = request.param
    return WeMMEmbedding.load(MODEL, dtype=dtype), Preprocessor(MODEL), floor


@pytest.mark.parametrize("i", range(3))
def test_text_tokens_and_embedding(model, i):
    m, pre, floor = model
    ref = sample(i)
    inp = pre.text(*TEXTS[i])
    assert np.array_equal(np.asarray(inp["input_ids"]), ref["input_ids"])
    check(m.embed(**inp), ref, floor)


@pytest.mark.parametrize("i", [3, 4])
def test_image_pixels_and_embedding(model, i):
    m, pre, floor = model
    ref = sample(i)
    inp = pre.image(Image.open(HERE / str(ref["image_path"])))
    assert np.array_equal(np.asarray(inp["image_grid_thw"]), ref["image_grid_thw"])
    assert np.abs(np.asarray(inp["pixel_values"]) - ref["pixel_values"]).max() < 1e-5
    assert np.array_equal(np.asarray(inp["input_ids"]), ref["input_ids"])
    check(m.embed(**inp), ref, floor)


def test_video_embedding_from_upstream_inputs(model):
    m, _, floor = model
    ref = sample(5)
    inp = {k: v for k, v in ref.items() if not k.startswith("emb")}
    check(m.embed(**inp), ref, floor)

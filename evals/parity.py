"""Cosine with Tencent's Transformers code (fp32) on the public fixture tests/ref.npz, per weight folder and dtype.
Writes evals/results/parity.json.

    python evals/parity.py bf16=DIR 8bit=DIR 4bit=DIR [fp32=DIR]      # fp32= loads DIR in float32
"""
import json, sys
from pathlib import Path

import mlx.core as mx
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from wemm_mlx import Preprocessor, WeMMEmbedding  # noqa: E402

REF = np.load(HERE.parent / "tests" / "ref.npz")
TEXTS = [("A dog runs on the grass.", None),
         ("谷歌发布了新的 Gemini 模型，主打长上下文", "Find the video moment that matches this description"),
         ("The meeting moved to Thursday because the venue was double-booked. " * 8, None)]
NAMES = ["text: short en", "text: zh + instruction", "text: long en", "image: shapes", "image: flat green", "video: test pattern"]


def sample(i):
    return {k.split(":", 1)[1]: REF[k] for k in REF.files if k.startswith(f"{i}:")}


def cos(a, b):
    return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))


out = {"reference": "upstream Transformers, CPU, fp32", "samples": NAMES,
       "upstream_bf16": {"cos": [round(cos(sample(i)["emb_bf16"], sample(i)["emb_fp32"]), 5) for i in range(6)]}}
for arg in sys.argv[1:]:
    name, path = arg.split("=", 1)
    m = WeMMEmbedding.load(path, dtype=mx.float32 if name == "fp32" else mx.bfloat16)
    pre = Preprocessor(path)
    cs = []
    for i in range(6):
        r = sample(i)
        if i < 3:
            inp = pre.text(*TEXTS[i])
        elif i < 5:
            inp = pre.image(Image.open(HERE.parent / "tests" / str(r["image_path"])))
        else:
            inp = {k: v for k, v in r.items() if not k.startswith("emb")}
        cs.append(round(cos(m.embed(**inp), r["emb_fp32"]), 5))
    out[name] = {"cos": cs}
    print(name, cs, flush=True)
    del m
    mx.clear_cache()
(HERE / "results" / "parity.json").write_text(json.dumps(out, indent=1) + "\n")

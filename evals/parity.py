"""Cosine with Tencent's Transformers code (fp32) on the public fixture tests/ref.npz, per weight folder and dtype.
Writes evals/results/parity.json.

    python evals/parity.py fp32=DIR bf16=DIR 8bit=DIR 4bit=DIR      # fp32= loads DIR in float32

Every sample of tests/fixture_samples.py is prepared by this port's Preprocessor (token ids checked against upstream
in tests/test_parity.py) and embedded by each variant.
"""
import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "tests")]
from fixture_samples import SAMPLES, resolve  # noqa: E402
from wemm_mlx import Preprocessor, WeMMEmbedding  # noqa: E402

REF = np.load(HERE.parent / "tests" / "ref.npz")


def ref(i):
    return {k.split(":", 1)[1]: REF[k] for k in REF.files if k.startswith(f"{i}:")}


def cos(a, b):
    return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))


out = {"reference": "upstream Transformers, CPU, fp32", "samples": [n for n, _ in SAMPLES],
       "upstream_bf16": {"cos": [round(cos(ref(i)["emb_bf16"], ref(i)["emb_fp32"]), 5) for i in range(len(SAMPLES))]}}
for arg in sys.argv[1:]:
    name, path = arg.split("=", 1)
    m = WeMMEmbedding.load(path, dtype=mx.float32 if name == "fp32" else mx.bfloat16)
    pre = Preprocessor(path)
    cs = []
    for i, (_, spec) in enumerate(SAMPLES):
        inp = pre.message(spec["message"]) if "message" in spec else pre(**resolve(spec["call"]))
        cs.append(round(cos(m.embed(**inp), ref(i)["emb_fp32"]), 5))
    out[name] = {"cos": cs, "min": min(cs)}
    print(name, cs, flush=True)
    del m
    mx.clear_cache()
(HERE / "results" / "parity.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")

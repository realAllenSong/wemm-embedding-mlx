"""Convert the original checkpoint into an MLX folder: audio tower dropped, weights stored under their MLX names
(conv kernels already transposed), optionally the language model quantized to 8 or 4 bits.

    wemm-mlx convert tencent/WeMM-Embedding-Omni-0.9B out/WeMM-Embedding-Omni-0.9B-MLX            # bf16
    wemm-mlx convert tencent/WeMM-Embedding-Omni-0.9B out/WeMM-Embedding-Omni-0.9B-MLX-8bit --bits 8

The vision tower and the embedding table stay bf16 in every variant (quantizing them moved embeddings more than it
saved space; see evals/quantization.json).
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

from .model import WeMMEmbedding

COPY = ("tokenizer.json", "tokenizer_config.json", "LICENSE")
DROP_CONFIG = ("audio_config", "auto_map")


def convert(src: str | Path, out: str | Path, bits: int | None = None, group_size: int = 64) -> Path:
    from .hub import resolve
    src, out = resolve(str(src), original=True), Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty")
    out.mkdir(parents=True, exist_ok=True)
    m = WeMMEmbedding.load(src, dtype=mx.bfloat16)
    if bits:
        # Linear layers of the language model only; embed_tokens stays bf16 (it is also the input of every query).
        nn.quantize(m.text, group_size=group_size, bits=bits,
                    class_predicate=lambda p, mod: isinstance(mod, nn.Linear) and mod.weight.shape[-1] % group_size == 0)
    weights = {f"text.{k}": v for k, v in nn.utils.tree_flatten(m.text.parameters()) if "lm_head" not in k}
    weights.update({f"vision.{k}": v for k, v in nn.utils.tree_flatten(m.vision.parameters())})
    mx.save_safetensors(str(out / "model.safetensors"), weights, metadata={"format": "mlx"})
    cfg = {k: v for k, v in json.loads((src / "config.json").read_text()).items() if k not in DROP_CONFIG}
    cfg["mlx"] = {"format": 1, "source": "tencent/WeMM-Embedding-Omni-0.9B", "modalities": ["text", "image", "video"],
                  "quantization": {"bits": bits, "group_size": group_size} if bits else None}
    (out / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n")
    for name in COPY:
        if (src / name).exists():
            shutil.copy2(src / name, out / name)
    return out

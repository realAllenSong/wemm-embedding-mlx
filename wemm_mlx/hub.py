"""Where the weights come from.

``resolve(None)`` picks, in order: ``$WEMM_MODEL`` (a folder or a Hugging Face repo id), the converted MLX weights
(``Oulasong/WeMM-Embedding-Omni-0.9B-MLX``, 1.8 GB in bf16; 8-bit 1.35 GB, 4-bit 1.12 GB), and finally Tencent's original repo
(three files, 1.9 GB; the loader reads it directly). Downloads go through ``huggingface_hub`` and its cache, so
``HF_ENDPOINT``, ``HF_HOME`` and proxy settings apply as usual. ``$WEMM_MLX_MODELS`` puts the downloads in a folder of
their own instead (an app that bundles this package can then remove them with the rest of its data).
"""
from __future__ import annotations

import os
from pathlib import Path

MLX_REPO = "Oulasong/WeMM-Embedding-Omni-0.9B-MLX"
ORIGINAL_REPO = "tencent/WeMM-Embedding-Omni-0.9B"
ORIGINAL_REVISION = "027287f57de3d701f73361bfd35a141c997ebd81"
ORIGINAL_FILES = ["config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors", "LICENSE"]
VARIANTS = {"bf16": MLX_REPO, "8bit": MLX_REPO + "-8bit", "4bit": MLX_REPO + "-4bit"}


def _download(repo: str, original: bool) -> Path:
    from huggingface_hub import snapshot_download
    cache = os.environ.get("WEMM_MLX_MODELS") or None
    if original or repo == ORIGINAL_REPO:
        return Path(snapshot_download(repo, revision=ORIGINAL_REVISION if repo == ORIGINAL_REPO else None,
                                      allow_patterns=ORIGINAL_FILES, cache_dir=cache))
    return Path(snapshot_download(repo, allow_patterns=["*.json", "*.safetensors", "LICENSE", "NOTICE", "README.md"],
                                  cache_dir=cache))


def resolve(spec: str | None = None, original: bool = False) -> Path:
    """A local folder holding config.json + tokenizer.json + *.safetensors for ``spec`` (folder, repo id, or a
    variant name: bf16 / 8bit / 4bit). ``original=True`` asks for Tencent's checkpoint (for ``convert``)."""
    spec = spec or os.environ.get("WEMM_MODEL")
    if spec and Path(spec).expanduser().is_dir():
        return Path(spec).expanduser()
    if original and not spec:
        spec = ORIGINAL_REPO
    if spec in VARIANTS:
        spec = VARIANTS[spec]
    if spec:
        return _download(spec, original)
    try:
        return _download(MLX_REPO, False)
    except Exception:                                  # noqa: BLE001 — MLX repo missing or unreachable: use the original
        return _download(ORIGINAL_REPO, True)

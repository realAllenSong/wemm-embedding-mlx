"""WeMM-Embedding-Omni (dense) on MLX without mlx-vlm: mlx-lm's Qwen3.5 text layers + the vendored Qwen3-VL vision
tower + the Whisper/Q-Former audio tower (whisper.py) + interleaved M-RoPE for vision tokens. Text, image, video,
audio, video with its soundtrack, and any mix of them in one input.

    m = WeMMEmbedding.load(model_dir)
    v = m.embed(**inputs)        # inputs from preprocess.Preprocessor; returns an L2-normalised float32 vector
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .vision import VisionConfig, VisionModel
from .whisper import AudioEncoder


def rope_index(input_ids: np.ndarray, grids: list[tuple[int, int, int]], vision_ids: set[int], merge: int = 2) -> np.ndarray:
    """(3, L) M-RoPE positions for one sequence. Text advances all three axes together; each contiguous run of vision
    pad tokens is one block laid out over (t, h/merge, w/merge), after which text resumes at max + 1. `grids` lists the
    blocks in order (a video contributes one (1, h, w) block per 2-frame group)."""
    ids = input_ids.tolist()
    out = np.zeros((3, len(ids)), dtype=np.int32)
    pos, i, b = 0, 0, 0
    while i < len(ids):
        if ids[i] in vision_ids:
            t, h, w = grids[b]
            b += 1
            gh, gw = h // merge, w // merge
            n = t * gh * gw
            tt, hh, ww = np.meshgrid(np.arange(t), np.arange(gh), np.arange(gw), indexing="ij")
            out[:, i:i + n] = np.stack([tt.ravel(), hh.ravel(), ww.ravel()]) + pos
            pos = int(out[:, i:i + n].max()) + 1
            i += n
        else:
            out[:, i] = pos
            pos += 1
            i += 1
    return out


class MRoPE:
    """Drop-in for an mlx-lm attention layer's `rope`: interleaved multimodal RoPE (Qwen3-VL layout) on the first
    `dims` channels, non-traditional rotation, using positions set with `set_positions` before the forward pass."""

    def __init__(self, dims: int, base: float, sections: list[int]):
        self.dims, self.sections = dims, sections
        self.inv_freq = 1.0 / (base ** (np.arange(0, dims, 2, dtype=np.float64) / dims))
        self.cos = self.sin = None

    def set_positions(self, pos: np.ndarray) -> None:  # pos: (3, L)
        half = self.dims // 2
        axis = np.zeros(half, dtype=np.int64)
        for a in (1, 2):
            idx = np.arange(a, self.sections[a] * 3, 3)
            axis[idx] = a
        ang = pos[axis, :].T.astype(np.float64) * self.inv_freq[None, :]  # (L, half)
        self.cos, self.sin = mx.array(np.cos(ang).astype(np.float32)), mx.array(np.sin(ang).astype(np.float32))

    def __call__(self, x, offset: int = 0):
        d, half = self.dims, self.dims // 2
        r, rest = x[..., :d], x[..., d:]
        x1, x2 = r[..., :half].astype(mx.float32), r[..., half:].astype(mx.float32)
        L = x.shape[-2]
        c, s = self.cos[offset:offset + L], self.sin[offset:offset + L]
        y = mx.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], axis=-1).astype(x.dtype)
        return mx.concatenate([y, rest], axis=-1) if rest.shape[-1] else y


class WeMMEmbedding:
    def __init__(self, text, vision, config: dict, rope: MRoPE, audio=None):
        self.text, self.vision, self.config, self.rope, self.audio = text, vision, config, rope, audio
        self.image_id, self.video_id = config["image_token_id"], config["video_token_id"]
        self.audio_id = config.get("audio_token_id")
        self.embedding_id = config.get("embedding_token_id")
        inf = config.get("embedding_inference", {})
        self.output_dim = int(inf.get("embedding_dimension", config["text_config"]["hidden_size"]))

    @classmethod
    def load(cls, path: str | Path, dtype=mx.bfloat16, memory_gb: float | None = None) -> "WeMMEmbedding":
        """Load either the original Tencent checkpoint (``model.*`` keys) or a folder written by ``wemm_mlx.convert``
        (``text.*`` / ``vision.*`` / ``audio.*`` keys, optionally quantized; see ``config["mlx"]``). Folders converted
        by 0.1 have no audio tower: they still load, and audio inputs raise a clear error."""
        from mlx_lm.models import qwen3_5 as lm
        if memory_gb:
            mx.set_memory_limit(int(memory_gb * 1024 ** 3))
        mx.set_cache_limit(512 * 1024 ** 2)
        path = Path(path)
        cfg = json.loads((path / "config.json").read_text())
        text = lm.Model(lm.ModelArgs.from_dict({"model_type": "qwen3_5", "text_config": dict(cfg["text_config"])}))
        vision = VisionModel(VisionConfig.from_dict(cfg["vision_config"]))
        w = {}
        for f in sorted(glob.glob(str(path / "*.safetensors"))):
            w.update(mx.load(f))

        def cast(d):
            return [(k, v.astype(dtype) if mx.issubdtype(v.dtype, mx.floating) else v) for k, v in d.items()]

        mlx_meta = cfg.get("mlx")
        if mlx_meta:                                    # converted folder: names are already MLX parameter paths
            q = mlx_meta.get("quantization")
            if q:
                nn.quantize(text, group_size=q["group_size"], bits=q["bits"],
                            class_predicate=lambda p, m: isinstance(m, nn.Linear) and f"text.{p}.scales" in w)
            tw = {k[5:]: v for k, v in w.items() if k.startswith("text.")}
            vw = {k[7:]: v for k, v in w.items() if k.startswith("vision.")}
            aw = {k[6:]: v for k, v in w.items() if k.startswith("audio.")}
            tw = dict(cast(tw))
        else:                                           # original checkpoint: HF names, conv weights in torch layout
            vw = vision.sanitize({k[len("model.visual."):]: v for k, v in w.items() if k.startswith("model.visual.")})
            tw = dict(cast(text.sanitize({k: v for k, v in w.items() if k.startswith("model.language_model.")})))
            aw = AudioEncoder.sanitize({k[len("model.audio."):]: v for k, v in w.items() if k.startswith("model.audio.")})
        text.load_weights(list(tw.items()), strict=False)
        vision.load_weights(cast(vw), strict=True)
        audio = None
        if aw and "audio_config" in cfg:
            # The audio tower always computes in float32 (its 108 M bf16 weights are upcast, +0.2 GB). In bf16 its
            # 12 Whisper layers build up activation outliers (|x| > 400 from layer 6 on) and the tower's output drifts
            # to cos 0.999 of float32, which costs the final embedding up to 0.004 cosine; in float32 a bf16 model's
            # audio embeddings land as close to upstream fp32 as its text and image embeddings do.
            audio = AudioEncoder(cfg["audio_config"])
            audio.load_weights([(k, v.astype(mx.float32)) for k, v in aw.items()], strict=True)
            mx.eval(audio.parameters())
            audio.eval()
        have = {k for k, _ in nn.utils.tree_flatten(text.parameters())}
        miss = {k for k in have if k not in tw and "lm_head" not in k}
        if miss:
            raise ValueError(f"text weights missing: {sorted(miss)[:6]}")
        tc = cfg["text_config"]
        rp = tc.get("rope_parameters", {})
        rope = MRoPE(int(tc["head_dim"] * rp.get("partial_rotary_factor", tc.get("partial_rotary_factor", 0.25))),
                     float(rp.get("rope_theta", tc.get("rope_theta", 1e7))), list(rp.get("mrope_section", [11, 11, 10])))
        for layer in text.language_model.model.layers if hasattr(text, "language_model") else text.model.layers:
            if hasattr(layer, "self_attn"):
                layer.self_attn.rope = rope
        mx.eval(text.parameters(), vision.parameters())
        # Inference mode: mlx-lm's GatedDeltaNet uses its fused Metal kernel only when not training;
        # in training mode it falls back to a per-token loop (~5x slower on long image/video inputs).
        text.eval()
        vision.eval()
        return cls(text, vision, cfg, rope, audio)

    @property
    def _lm(self):
        return self.text.language_model.model if hasattr(self.text, "language_model") else self.text.model

    def embed(self, dimension: int | None = None, input_ids=None, pixel_values=None, image_grid_thw=None,
              pixel_values_videos=None, video_grid_thw=None, audio_feature=None, **_) -> np.ndarray:
        """One input (from ``Preprocessor``) -> L2-normalised float32 vector (``dimension`` keeps a Matryoshka prefix:
        64, 128, 256, 512 or 1024)."""
        ids = np.asarray(input_ids, dtype=np.int64)[0]
        if self.embedding_id is not None and int(ids[-1]) != self.embedding_id:
            raise ValueError("the sequence must end with the <embedding> token")
        lm = self._lm
        h = lm.embed_tokens(mx.array(ids[None].astype(np.int32)))

        def scatter(h, token, feats, what):
            mask = ids == token
            if int(mask.sum()) != feats.shape[0]:
                raise ValueError(f"{int(mask.sum())} {what} tokens but {feats.shape[0]} features")
            idx = mx.array(np.nonzero(mask)[0].astype(np.int32))
            return h.at[0, idx].add(feats.astype(h.dtype) - h[0, idx])

        images, videos = [], []
        if pixel_values is not None:
            g = np.asarray(image_grid_thw, dtype=np.int64).reshape(-1, 3)
            feats, _ = self.vision(mx.array(np.asarray(pixel_values, np.float32)).astype(h.dtype), mx.array(g.astype(np.int32)))
            h = scatter(h, self.image_id, feats, "image")
            images = [tuple(r) for r in g.tolist()]
        if pixel_values_videos is not None:
            g = np.asarray(video_grid_thw, dtype=np.int64).reshape(-1, 3)
            feats, _ = self.vision(mx.array(np.asarray(pixel_values_videos, np.float32)).astype(h.dtype),
                                   mx.array(g.astype(np.int32)))
            h = scatter(h, self.video_id, feats, "video")
            videos = [(1, gh, gw) for t, gh, gw in g.tolist() for _ in range(t)]
        if audio_feature is not None:
            if self.audio is None:
                raise ValueError("these weights have no audio tower (converted by wemm-mlx 0.1); download the current "
                                 "weights or convert again")
            a = self.audio(mx.array(np.asarray(audio_feature, np.float32)))
            h = scatter(h, self.audio_id, a.astype(h.dtype), "audio")
        # M-RoPE blocks in the order they appear (images and video groups may be interleaved)
        blocks, i = [], 0
        while i < len(ids):
            tok = int(ids[i])
            if tok == self.image_id or tok == self.video_id:
                t, gh, gw = (images if tok == self.image_id else videos).pop(0)
                blocks.append((t, gh, gw))
                i += t * gh * gw // 4
            else:
                i += 1
        self.rope.set_positions(rope_index(ids, blocks, {self.image_id, self.video_id}))
        out = lm(mx.array(ids[None].astype(np.int32)), cache=None, input_embeddings=h)
        v = out[0, -1, : self.output_dim].astype(mx.bfloat16).astype(mx.float32)
        v = v / mx.linalg.norm(v)
        if dimension is not None:
            v = v[:dimension] / mx.linalg.norm(v[:dimension])
        mx.eval(v)
        res = np.array(v)
        mx.clear_cache()
        return res

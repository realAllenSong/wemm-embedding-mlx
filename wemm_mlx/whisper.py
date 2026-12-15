"""WeMM-Embedding-Omni's audio tower in MLX: a Whisper-small encoder, a 2-layer Q-Former that reads each 0.2 s
window (10 encoder frames) with one learned query, and a projection into the language model's 1024-d space.

Mirrors Tencent's h5_modeling_whisper.py ``WhisperEncoder.forward`` and h5_modeling_bert.py (query-only BERT path):
one 30 s chunk of 80x3000 log-mel features -> 150 vectors of 1024.
"""
from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn


class WhisperAttention(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads, self.head_dim = heads, dim // heads
        self.scaling = self.head_dim ** -0.5
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

    def __call__(self, x):
        B, L, _ = x.shape
        q = (self.q_proj(x) * self.scaling).reshape(B, L, self.heads, -1).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(B, L, self.heads, -1).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(B, L, self.heads, -1).transpose(0, 2, 1, 3)
        o = mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0)   # upstream scales q first, then scale=1
        return self.out_proj(o.transpose(0, 2, 1, 3).reshape(B, L, -1))


class WhisperLayer(nn.Module):
    def __init__(self, dim: int, heads: int, ffn: int):
        super().__init__()
        self.self_attn = WhisperAttention(dim, heads)
        self.self_attn_layer_norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, ffn)
        self.fc2 = nn.Linear(ffn, dim)
        self.final_layer_norm = nn.LayerNorm(dim)

    def __call__(self, x):
        x = x + self.self_attn(self.self_attn_layer_norm(x))
        return x + self.fc2(nn.gelu(self.fc1(self.final_layer_norm(x))))


class BertSelfAttention(nn.Module):
    def __init__(self, dim: int, heads: int, kv_dim: int):
        super().__init__()
        self.heads, self.head_dim = heads, dim // heads
        self.query = nn.Linear(dim, dim)
        self.key = nn.Linear(kv_dim, dim)
        self.value = nn.Linear(kv_dim, dim)

    def __call__(self, x, kv):
        B, L, _ = x.shape
        S = kv.shape[1]
        q = self.query(x).reshape(B, L, self.heads, -1).transpose(0, 2, 1, 3)
        k = self.key(kv).reshape(B, S, self.heads, -1).transpose(0, 2, 1, 3)
        v = self.value(kv).reshape(B, S, self.heads, -1).transpose(0, 2, 1, 3)
        o = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.head_dim ** -0.5)
        return o.transpose(0, 2, 1, 3).reshape(B, L, -1)


class BertOutput(nn.Module):
    def __init__(self, din: int, dim: int, eps: float):
        super().__init__()
        self.dense = nn.Linear(din, dim)
        self.LayerNorm = nn.LayerNorm(dim, eps=eps)

    def __call__(self, h, residual):
        return self.LayerNorm(self.dense(h) + residual)


class BertAttention(nn.Module):
    def __init__(self, dim: int, heads: int, kv_dim: int, eps: float):
        super().__init__()
        setattr(self, "self", BertSelfAttention(dim, heads, kv_dim))   # checkpoint name: attention.self.query
        self.output = BertOutput(dim, dim, eps)

    def __call__(self, x, kv=None):
        return self.output(getattr(self, "self")(x, x if kv is None else kv), x)


class BertIntermediate(nn.Module):
    def __init__(self, dim: int, ffn: int):
        super().__init__()
        self.dense = nn.Linear(dim, ffn)

    def __call__(self, x):
        return nn.gelu(self.dense(x))


class QFormerLayer(nn.Module):
    def __init__(self, dim, heads, ffn, kv_dim, eps, cross: bool):
        super().__init__()
        self.attention = BertAttention(dim, heads, dim, eps)
        if cross:
            self.crossattention = BertAttention(dim, heads, kv_dim, eps)
        self.intermediate_query = BertIntermediate(dim, ffn)
        self.output_query = BertOutput(ffn, dim, eps)

    def __call__(self, q, enc):
        q = self.attention(q)
        if "crossattention" in self:
            q = self.crossattention(q, enc)
        return self.output_query(self.intermediate_query(q), q)


class _Embeddings(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.LayerNorm = nn.LayerNorm(dim, eps=eps)


class _Encoder(nn.Module):
    def __init__(self, layers):
        super().__init__()
        self.layer = layers


class _Bert(nn.Module):
    def __init__(self, cfg: dict, kv_dim: int):
        super().__init__()
        dim, eps = cfg["hidden_size"], cfg.get("layer_norm_eps", 1e-12)
        freq = cfg.get("cross_attention_freq", 1)
        self.embeddings = _Embeddings(dim, eps)
        self.encoder = _Encoder([QFormerLayer(dim, cfg["num_attention_heads"], cfg["intermediate_size"], kv_dim, eps,
                                              cfg.get("add_cross_attention", True) and i % freq == 0)
                                 for i in range(cfg["num_hidden_layers"])])


class _QFormer(nn.Module):
    def __init__(self, cfg: dict, kv_dim: int):
        super().__init__()
        self.bert = _Bert(cfg, kv_dim)


class AudioEncoder(nn.Module):
    """``audio_config`` of the checkpoint -> module whose parameter names match ``model.audio.*``."""

    def __init__(self, cfg: dict):
        super().__init__()
        dim = cfg["d_model"]
        q = cfg["qformer_config"]
        self.window = round(1500 * cfg.get("second_per_window", 0.2) / 30.0)
        self.stride = round(1500 * cfg.get("second_stride", 0.2) / 30.0)
        if self.window != self.stride:
            raise ValueError("overlapping audio windows are not supported")
        self.conv1 = nn.Conv1d(cfg["num_mel_bins"], dim, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(dim, dim, kernel_size=3, stride=2, padding=1)
        self.embed_positions = nn.Embedding(cfg["max_source_positions"], dim)
        self.layers = [WhisperLayer(dim, cfg["encoder_attention_heads"], cfg["encoder_ffn_dim"])
                       for _ in range(cfg["encoder_layers"])]
        self.layer_norm = nn.LayerNorm(dim)
        self.qformer = _QFormer(q, q.get("encoder_width", dim))
        self.q_tokens = mx.zeros((1, q.get("query_length", 1), q["hidden_size"]))
        self.audio_proj = nn.Linear(q["hidden_size"], q["out_hidden_size"])

    @staticmethod
    def sanitize(weights: dict) -> dict:
        """Tencent's ``model.audio.*`` tensors (prefix removed) -> MLX layout (conv kernels O,K,I)."""
        out = {}
        for k, v in weights.items():
            if k.endswith("position_ids"):
                continue
            if k in ("conv1.weight", "conv2.weight") and v.ndim == 3 and v.shape[2] == 3:
                v = v.transpose(0, 2, 1)
            out[k] = v
        return out

    def __call__(self, features: mx.array) -> mx.array:
        """features (B, 80, 3000) -> (B * 150, 1024)."""
        x = nn.gelu(self.conv1(features.transpose(0, 2, 1)))
        x = nn.gelu(self.conv2(x))
        x = x + self.embed_positions.weight.astype(x.dtype)
        for layer in self.layers:
            x = layer(x)
        x = self.layer_norm(x)
        B, T, C = x.shape
        enc = x.reshape(B * (T // self.window), self.window, C)         # F.unfold over time, non-overlapping
        q = mx.broadcast_to(self.q_tokens.astype(x.dtype), (enc.shape[0],) + self.q_tokens.shape[1:])
        q = self.qformer.bert.embeddings.LayerNorm(q)
        for layer in self.qformer.bert.encoder.layer:
            q = layer(q, enc)
        out = self.audio_proj(q)                                       # (B*150, query_length, 1024)
        return out.reshape(-1, out.shape[-1])

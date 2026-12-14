"""WeMM-Embedding-Omni through the upstream Transformers code, on MPS (or CPU as the fp32 reference).

    from wemm_embed import WeMM
    m = WeMM("hf/omni-0.9b", device="mps")
    m.text(["..."], instruction="...")  -> (n, d) float32, L2-normalised
    m.image([paths]); m.audio([paths]); m.video([paths], with_audio=True)
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F


class WeMM:
    def __init__(self, path: str, device: str = "mps", dtype=torch.bfloat16, dim: int | None = None):
        from transformers import AutoModel, AutoProcessor
        self.path, self.device, self.dim = os.path.abspath(path), torch.device(device), dim
        t0 = time.time()
        self.model = AutoModel.from_pretrained(self.path, trust_remote_code=True, local_files_only=True,
                                               dtype=dtype, attn_implementation="sdpa").eval().to(self.device)
        self.proc = AutoProcessor.from_pretrained(self.path, trust_remote_code=True, local_files_only=True)
        self.load_s = time.time() - t0
        self.pad_id = self.proc.tokenizer.pad_token_id or 0

    @torch.inference_mode()
    def _run(self, inputs: dict) -> np.ndarray:
        moved = {k: v.to(self.device) for k, v in inputs.items() if v is not None}
        out = self.model(**moved, dimension=self.dim).embeddings.float().cpu().numpy()
        return out

    def _batch(self, rows: list[dict]) -> dict:
        width = max(r["input_ids"].shape[-1] for r in rows)
        b = {}
        for key, axis, pad in (("input_ids", 0, self.pad_id), ("attention_mask", 0, 0), ("position_ids", 1, 0)):
            if key in rows[0]:
                b[key] = torch.cat([F.pad(r[key], (0, width - r[key].shape[-1]), value=pad) for r in rows], dim=axis)
        return b

    def text(self, texts: list[str], instruction: str | None = None, batch: int = 8, max_chars: int = 4000) -> np.ndarray:
        rows = [self.proc(text=t[:max_chars], instruction=instruction) for t in texts]
        order = sorted(range(len(rows)), key=lambda i: rows[i]["input_ids"].shape[-1])
        out = [None] * len(rows)
        for s in range(0, len(order), batch):
            idx = order[s:s + batch]
            v = self._run(self._batch([rows[i] for i in idx]))
            for j, i in enumerate(idx):
                out[i] = v[j]
        return np.stack(out)

    def one(self, **kw) -> np.ndarray:
        return self._run(self.proc(**kw))[0]

    def image(self, paths, instruction=None):
        return np.stack([self.one(image=p, instruction=instruction) for p in paths])

    def audio(self, paths, instruction=None):
        return np.stack([self.one(audio=p, instruction=instruction) for p in paths])

    def video(self, paths, with_audio=True, instruction=None):
        return np.stack([self.one(video=p, use_audio_in_video=with_audio, instruction=instruction) for p in paths])


def peak_rss_gb() -> float:
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 3  # bytes on macOS


if __name__ == "__main__":
    m = WeMM(sys.argv[1] if len(sys.argv) > 1 else "hf/omni-0.9b")
    q = m.text(["Which recording contains people talking?", "How do you cook mapo tofu?"])
    d = m.text(["Mapo tofu is a Sichuan dish made with tofu and chili bean paste.", "A man and a woman chat in a cafe."])
    print(q @ d.T, m.load_s, peak_rss_gb())

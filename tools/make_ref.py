"""Write tests/ref.npz: Tencent's code (Transformers, CPU) on the public synthetic samples of tests/fixture_samples.py.

Stores, per sample: upstream token ids and grids, image pixels (full), video pixels and audio features (every 97th
value plus sums, which keeps the file small), and the fp32 and bf16 embeddings.

Needs torch + transformers 5.11 + qwen-vl-utils + av + soundfile (tools/upstream.py runs the upstream remote code).
torchaudio is only needed for non-16 kHz audio; without it the copy in tools/ref_shim is used.
The fp32 pass upcasts the audio tower's Q-Former and projection (stored in bf16) to fp32; see main().
Run:  python tools/make_ref.py MODEL_DIR
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
try:
    import torchaudio  # noqa: F401
except ImportError:
    sys.path.insert(0, str(HERE / "ref_shim"))
sys.path[:0] = [str(HERE), str(HERE.parent / "tests")]

import numpy as np  # noqa: E402
import torch  # noqa: E402
from fixture_samples import SAMPLES, resolve  # noqa: E402
from upstream import WeMM  # noqa: E402

STRIDE = 97
ROLES = {"user": "human", "assistant": "gpt", "system": "system"}


def message_inputs(proc, messages):
    """modeling_st_wemm.WeMMTransformer._chat: parts joined with <kind> markers, media by path, then prepare()."""
    turns, media = [], []
    for msg in messages:
        content = msg["content"]
        parts = []
        for it in ([content] if isinstance(content, str) else content):
            if isinstance(it, str):
                parts.append(it)
                continue
            kind = it["type"]
            media.append({"type": kind, "path": it[kind]})
            parts.append("<" + kind + ">")
        turns.append({"from": ROLES[msg["role"]], "value": "".join(parts)})
    return proc.prepare({"conversations": turns, "media": media})


def inputs(m, spec):
    return message_inputs(m.proc, spec["message"]) if "message" in spec else m.proc(**resolve(spec["call"]))


def summary(a: np.ndarray) -> np.ndarray:
    a = a.astype(np.float64)
    return np.array([a.sum(), np.abs(a).sum(), a.min(), a.max()])


def main(model_dir):
    out = {"names": np.array([n for n, _ in SAMPLES])}
    for dt, name in ((torch.float32, "fp32"), (torch.bfloat16, "bf16")):
        m = WeMM(model_dir, device="cpu", dtype=dt)
        if dt == torch.float32:
            # Tencent's WhisperEncoder builds its Q-Former and audio_proj with dtype=torch.bfloat16 hard-coded
            # (h5_modeling_whisper.py), so a float32 load leaves them in bf16 and audio fails on CPU with
            # "mixed dtype". Upcasting those bf16 weights is lossless and gives a true fp32 reference.
            m.model.model.audio.float()
        for i, (label, spec) in enumerate(SAMPLES):
            inp = inputs(m, spec)
            if name == "fp32":
                for k, v in inp.items():
                    if k in ("attention_mask", "position_ids"):
                        continue
                    a = v.float().numpy() if v.is_floating_point() else v.numpy()
                    if k == "pixel_values":
                        out[f"{i}:{k}"] = a
                    elif a.dtype.kind == "f":
                        out[f"{i}:{k}:sub"] = a.reshape(-1)[::STRIDE].copy()
                        out[f"{i}:{k}:sum"] = summary(a)
                        out[f"{i}:{k}:shape"] = np.array(a.shape)
                    else:
                        out[f"{i}:{k}"] = a
            out[f"{i}:emb_{name}"] = m._run(inp)[0]
            print(name, i, label, inp["input_ids"].shape[-1], flush=True)
        del m
    dest = HERE.parent / "tests" / "ref.npz"
    np.savez_compressed(dest, **out)
    print(dest, dest.stat().st_size)


if __name__ == "__main__":
    main(sys.argv[1])

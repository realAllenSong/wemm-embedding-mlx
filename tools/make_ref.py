"""Write tests/ref.npz: upstream (Transformers, CPU) embeddings for public synthetic inputs.

Needs torch + transformers (tools/upstream.py runs the upstream remote code).
Run:  python tools/make_ref.py MODEL_DIR tools
"""
import subprocess, sys, tempfile
from pathlib import Path
import numpy as np, torch
from PIL import Image, ImageDraw

model_dir, wrapper_dir = sys.argv[1], sys.argv[2]
sys.path.insert(0, wrapper_dir)
from upstream import WeMM  # noqa: E402

tmp = Path(tempfile.mkdtemp())
img = Image.new("RGB", (900, 600), (240, 236, 228)); d = ImageDraw.Draw(img)
d.rectangle((60, 80, 420, 300), fill=(30, 90, 160)); d.ellipse((520, 120, 820, 420), fill=(220, 120, 40))
d.text((80, 360), "Quarterly report: revenue up 12%", fill=(0, 0, 0)); img.save(tmp / "shapes.png")
Image.new("RGB", (512, 512), (20, 120, 60)).save(tmp / "green.png")
subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=320x240:rate=8:duration=4",
                "-pix_fmt", "yuv420p", str(tmp / "testsrc.mp4")], check=True)
SAMPLES = [dict(text="A dog runs on the grass."),
           dict(text="谷歌发布了新的 Gemini 模型，主打长上下文", instruction="Find the video moment that matches this description"),
           dict(text="The meeting moved to Thursday because the venue was double-booked. " * 8),
           dict(image=str(tmp / "shapes.png")), dict(image=str(tmp / "green.png")),
           dict(video=str(tmp / "testsrc.mp4"))]
out = {}
for dt, name in ((torch.float32, "fp32"), (torch.bfloat16, "bf16")):
    m = WeMM(model_dir, device="cpu", dtype=dt)
    for i, s in enumerate(SAMPLES):
        inp = m.proc(**s)
        if name == "fp32":
            for k, v in inp.items():
                if k in ("attention_mask", "position_ids") or (k == "pixel_values" and "image" in s):
                    continue        # image pixels are stored below; positions are recomputed by the port
                out[f"{i}:{k}"] = v.float().numpy() if v.is_floating_point() else v.numpy()
            if "image" in s:
                out[f"{i}:image_path"] = np.array(Path(s["image"]).name)
                out[f"{i}:pixel_values"] = inp["pixel_values"].float().numpy()
        out[f"{i}:emb_{name}"] = m._run(inp)[0]
dest = Path(__file__).resolve().parents[1] / "tests"
for f in ("shapes.png", "green.png"):
    (dest / f).write_bytes((tmp / f).read_bytes())
np.savez_compressed(dest / "ref.npz", **out)
print({k.split(":")[1] for k in out}, (dest / "ref.npz").stat().st_size)

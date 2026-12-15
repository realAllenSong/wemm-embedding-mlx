"""Speed and memory on public synthetic inputs, per model variant. Writes evals/results/speed.json.

    python evals/bench.py MODEL_DIR_OR_VARIANT [...]       # e.g. bf16 8bit 4bit, or local folders

Inputs: a 12-word query; a 1280x800 rendered page (~1000 vision tokens, like a laptop screenshot shrunk to 1280 px);
a 10 s 1280x720 ffmpeg test pattern cut into 10 frames at 480p (one search window); a 10 s 44.1 kHz AAC sweep (one
audio search window, decoding included); the page with a caption (image + text); and a 10 s 640x360 clip with its own
soundtrack read as upstream does (10 frames + 10 s of audio, decoding included). Each timing is the median of 5 runs
after 2 warm-ups. Peak memory is MLX's peak allocation for that variant.
"""
import json, platform, statistics, subprocess, sys, tempfile, time
from pathlib import Path

import mlx.core as mx
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wemm_mlx import Preprocessor, WeMMEmbedding, video_frames  # noqa: E402
from wemm_mlx.hub import resolve  # noqa: E402

tmp = Path(tempfile.mkdtemp())
page = Image.new("RGB", (1280, 800), (250, 250, 248)); d = ImageDraw.Draw(page)
for i in range(30):
    d.text((40 + (i % 2) * 620, 30 + (i // 2) * 50), f"Row {i}: quarterly revenue by region, units sold {i * 137}", fill=(20, 20, 20))
d.rectangle((700, 420, 1200, 760), fill=(40, 110, 190))
subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=1280x720:rate=30:duration=10",
                "-pix_fmt", "yuv420p", str(tmp / "t.mp4")], check=True)
frames = video_frames(tmp / "t.mp4", 0, 10)
subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "aevalsrc=0.4*sin(2*PI*(200+80*t)*t):s=44100:d=10",
                "-c:a", "aac", "-b:a", "96k", str(tmp / "sweep.m4a")], check=True)
subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=25:duration=10", "-f", "lavfi",
                "-i", "sine=frequency=500:sample_rate=44100:duration=10", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest",
                str(tmp / "av.mp4")], check=True)


def median_s(fn, n=5, warm=2):
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(n):
        t = time.perf_counter(); fn(); ts.append(time.perf_counter() - t)
    return statistics.median(ts)


out = {"machine": platform.machine(), "chip": subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
       capture_output=True, text=True).stdout.strip(), "mlx": mx.__version__, "date": time.strftime("%Y-%m-%d"), "runs": {}}
for spec in sys.argv[1:]:
    path = resolve(spec)
    mx.reset_peak_memory()
    t = time.perf_counter(); m = WeMMEmbedding.load(path); pre = Preprocessor(path); load = time.perf_counter() - t
    q, im = pre.text("the slide with the revenue chart split by region and quarter"), pre.image(page)
    vid = pre.frames(frames, frame_tokens=200)                       # what the search index embeds per window
    cap = pre.image(page, text="Quarterly revenue by region, with a blue summary box")
    aud = pre.audio(tmp / "sweep.m4a")
    r = {"load_s": round(load, 2),
         "query_ms": round(median_s(lambda: m.embed(**q)) * 1000, 1),
         "image_1280_s": round(median_s(lambda: m.embed(**im)), 3), "image_tokens": int(np.asarray(im["input_ids"]).shape[1]),
         "window_10s_s": round(median_s(lambda: m.embed(**vid)), 3), "window_tokens": int(np.asarray(vid["input_ids"]).shape[1]),
         "audio_10s_s": round(median_s(lambda: m.embed(**pre.audio(tmp / "sweep.m4a"))), 3),
         "audio_tokens": int(np.asarray(aud["input_ids"]).shape[1]),
         "image_caption_s": round(median_s(lambda: m.embed(**cap)), 3),
         "clip_with_audio_10s_s": round(median_s(lambda: m.embed(**pre.video(tmp / "av.mp4", with_audio=True))), 3),
         "clip_tokens": int(np.asarray(pre.video(tmp / "av.mp4", with_audio=True)["input_ids"]).shape[1]),
         "peak_gb": round(mx.get_peak_memory() / 1024 ** 3, 2),
         "weights_gb": round(sum(f.stat().st_size for f in Path(path).glob("*.safetensors")) / 1024 ** 3, 2)}
    out["runs"][Path(spec).name] = r
    print(spec, json.dumps(r), flush=True)
    del m; mx.clear_cache()
dst = Path(__file__).parent / "results" / "speed.json"
dst.write_text(json.dumps(out, indent=2) + "\n")

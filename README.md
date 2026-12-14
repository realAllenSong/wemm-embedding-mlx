<h1 align="center">WeMM-Embedding MLX</h1>

<p align="center">
  Find screenshots, photos and moments in videos by describing them, on your Mac.<br/>
  Tencent's <b>WeMM-Embedding-Omni-0.9B</b> ported to Apple's <a href="https://github.com/ml-explore/mlx">MLX</a>: text, images and video in one vector space, no PyTorch, nothing leaves the machine.
</p>

<p align="center">
  <b>The right screenshot in the top 5 for 98.5% of described searches, against 70.8% for OCR + a text embedding</b>
  (325 real screenshots, 130 queries; <a href="#how-well-it-finds-things">how it was measured</a>).
</p>

<p align="center">
  <a href="README.zh.md">中文文档</a> · <a href="https://huggingface.co/Oulasong/WeMM-Embedding-Omni-0.9B-MLX">Weights</a> · <a href="#install">Install</a> · <a href="#agents-mcp">MCP server</a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue" alt="License: Apache-2.0" /></a>
  <img src="https://img.shields.io/badge/platform-Apple%20silicon-black" alt="Platform: Apple silicon" />
  <img src="https://img.shields.io/badge/MLX-native-orange" alt="MLX native" />
  <img src="https://img.shields.io/badge/python-3.10%2B-3776ab" alt="Python 3.10+" />
  <a href="https://huggingface.co/Oulasong/WeMM-Embedding-Omni-0.9B-MLX"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20weights-Oulasong-yellow" alt="Weights on Hugging Face" /></a>
</p>

<p align="center">
  <img src="assets/hero.gif" width="760" alt="wemm-mlx find in a terminal: a description finds the matching screenshot and the matching 10-second window of a video" />
  <br/><sub>Real model output on an M3 Max (bf16 weights): scores, ranks and timings are what the command printed. The demo folder is staged: eight app screenshots and a 40 s slide video drawn from HTML by <code>promo/make_demo.py</code>, so you can rerun it.</sub>
</p>

---

[WeMM-Embedding-Omni](https://huggingface.co/tencent/WeMM-Embedding-Omni-0.9B) (WeChat Vision team, Tencent)
puts text, pictures and video into one vector space, so a sentence can be compared directly with an image or a
stretch of video. This repository runs the 0.9B model natively on Apple silicon: the language model through
`mlx-lm`, the vision tower from `mlx-vlm`, and a NumPy preprocessor that reproduces the upstream one token for
token and pixel for pixel. On top of it sits a small search tool: point it at a folder, describe what you are
looking for, get the file (and for videos, the 10-second window). An alternative to OCR-based screenshot search
and to CLIP-style image search, for anyone who wants it local and multilingual.

## What it does

- **Search by what things look like.** Describe what a screenshot shows, and it is found even when it holds
  none of your words: "the pricing page with three plans", "a chart going up", "the map with the route to the
  airport".
- **Finds moments in videos.** Videos are cut into 10-second windows of 1 fps frames; a hit tells you the file and
  the time, e.g. `quarterly-review.mp4 0:10-0:20`.
- **Any language.** Queries in English and Chinese are measured below; the model is multilingual.
- **Local and incremental.** The index for a folder is built on first use and refreshed on every search: only
  new or changed files are embedded again. Your files are only read; the index lives in `~/.cache/wemm-mlx`.
- **Three ways in.** A CLI (`wemm-mlx`), an MCP server for Claude, Codex and other agents, and a Python API that
  returns plain NumPy vectors.
- **Faithful port.** Checked against Tencent's own code: cosine ≥ 0.99997 in fp32, and in bf16 as close as
  upstream's own bf16 run.

## Install

Requirements: a Mac with Apple silicon, Python 3.10+, `ffmpeg` for video (`brew install ffmpeg`).

```bash
pip install "wemm-embedding-mlx[mcp] @ git+https://github.com/realAllenSong/wemm-embedding-mlx"
wemm-mlx download            # 1.6 GB, once
```

For the smaller weights, `export WEMM_MODEL=8bit` (1.2 GB) or `4bit` (0.9 GB) before the first run; see
[Which weights](#which-weights).

`uv tool install "wemm-embedding-mlx[mcp] @ git+https://github.com/realAllenSong/wemm-embedding-mlx"` works too
and keeps it in its own environment.

## Use

```bash
wemm-mlx find "the pricing page with three plans" --in ~/Pictures/Screenshots --in ~/Desktop
wemm-mlx find "where the revenue chart appears" --in ~/Movies --kind video --top 5
wemm-mlx find "收据上的总金额" --in ~/Downloads --json          # JSON for scripts and agents
wemm-mlx index ~/Pictures/Screenshots                         # build the index ahead of time
wemm-mlx embed --text "a red bicycle" --image bike.jpg        # vectors and their cosine similarities
```

The first search of a folder indexes it: about 0.4 s a screenshot and 0.6 s per 10 s of video on an M3 Max,
file decoding included (model-only numbers below). Later searches only look at new or changed files and, once
the model is loaded, answer in well under a second.

### Python

```python
from wemm_mlx import WeMMEmbedding, Preprocessor, video_frames
from wemm_mlx.hub import resolve

path = resolve()                      # downloads the weights once; or a local folder
model, pre = WeMMEmbedding.load(path), Preprocessor(path)

q = model.embed(**pre.text("a pricing page with three plans",
                           "Find the screenshot or image that matches this description"))
img = model.embed(**pre.image("shot.png"))
clip = model.embed(**pre.frames(video_frames("talk.mp4", 30, 40)))   # 1 fps frames of 30–40 s
print(q @ img, q @ clip)              # unit vectors, 1024 dims; model.embed(..., dimension=256) for Matryoshka
```

Queries carry a task instruction, as upstream does; documents (images, frames, passages) do not.

## Agents (MCP)

```bash
claude mcp add wemm-mlx -- wemm-mlx mcp           # Claude Code
codex mcp add wemm-mlx -- wemm-mlx mcp            # Codex
```

For Claude Desktop and other clients, the server is the command `wemm-mlx mcp` on stdio. Tools:

| Tool | What it does |
| --- | --- |
| `find_media(folder, query, kind, top, update)` | ranked images and video windows in a folder for a description |
| `index_folder(folder, kind)` | build or refresh a folder's index ahead of time |
| `rank_media(query, paths)` | score a few given files against a description, best first |

The model loads on the first call (1–2 s) and stays in memory; the CLI and the server share indexes.

## How well it finds things

Measured on the author's own files, which stay private: the scripts and the per-query results are in
[`evals/`](evals/), the pictures are not. 95% bootstrap confidence intervals in brackets. M3 Max, December 2026.

**Screenshots.** 325 real images from the author's Mac, mostly app screenshots and document pages, plus charts,
photos and memes. 65 of them were described in English and in Chinese by what they show, 130 queries in all, and
each query must find its one picture among the 325.

| Method | Found in top 5 | Top 1 | English / Chinese (top 5) |
| --- | ---: | ---: | --- |
| **This port, bf16** | **98.5%** [96.2, 100] | **85.4%** | 100 / 97 |
| This port, 8-bit | 97.7% [94.6, 100] | 84.6% | 98 / 97 |
| This port, 4-bit | 97.7% [94.6, 100] | 85.4% | 98 / 97 |
| Local OCR + Qwen3-Embedding-0.6B | 70.8% [63.1, 78.5] | 52.3% | 69 / 72 |

The OCR column is the fair alternative: what you get by reading the text out of each screenshot and searching that
text with a strong text embedding. It holds up on text-heavy screenshots (89% top 5 against this port's 98%) and
falls apart on visual ones (58% against 99%).

**Moments in videos.** 99 ten-second windows from the author's narrated explainer and product videos, 48 queries
(20 about what was said, 16 about what was shown, 12 about both); the right window must be in the top 3.

| Method | Right window in top 3 | Top 1 | said / shown / both |
| --- | ---: | ---: | --- |
| **This port, bf16 (frames only)** | **87.5%** [77.1, 95.8] | **75.0%** | 90 / 81 / 92 |
| This port, 8-bit | 87.5% [77.1, 95.8] | 77.1% | 90 / 81 / 92 |
| This port, 4-bit | 87.5% [77.1, 95.8] | 70.8% | 95 / 75 / 92 |
| Transcript (local ASR) + Qwen3-Embedding-0.6B | 68.8% [56.2, 81.2] | 54.2% | 100 / 12 / 92 |

Where it loses: queries about something only *said* in a video. The transcript wins those (100% against 90%),
because this port looks at frames only; the audio tower is not ported. If your videos are talks, search their
transcripts as well.

**Text memory (LongMemEval-S).** 60 questions, 10 of each type, each searched over its own chat history (about
480 chunks): the evidence session ranked first for 93.3% of questions against 85.0% for Qwen3-Embedding-0.6B,
both 98.3% in the top 5. Computed with Tencent's reference code on the same weights; per-question results in
[`evals/results/longmemeval.json`](evals/results/longmemeval.json). It works for text too; a dedicated text
embedding is smaller and just as good past the first hit.

## Checked against upstream

[`tests/test_parity.py`](tests/test_parity.py) compares the port with Tencent's Transformers code (CPU, fp32) on
public synthetic inputs ([`tools/make_ref.py`](tools/make_ref.py) writes the fixture): three texts, two images and
one video. Token ids, image grids and pixel values must match exactly; the table shows the cosine between
embeddings.

| | Port fp32 | Port bf16 | Upstream's own bf16 | 8-bit | 4-bit |
| --- | ---: | ---: | ---: | ---: | ---: |
| Text (3) | 0.99999 | 0.99990–0.99992 | 0.99993–0.99995 | 0.99968–0.99978 | 0.9653–0.9762 |
| Image (2) | 0.99999 | 0.99888, 0.99951 | 0.99900, 0.99956 | 0.99867, 0.99930 | 0.9666, 0.9700 |
| Video (1) | 0.99999 | 0.99954 | 0.99975 | 0.99927 | 0.9694 |

bf16 lands where upstream's own bf16 run lands; the test asks fp32 ≥ 0.9999 and bf16 within 5·10⁻⁴ of upstream
bf16. The converted bf16 weights give bit-identical results to Tencent's checkpoint. On eight private samples
(real screenshots and video clips) bf16 was ≥ 0.9993 and fp32 ≥ 0.99997.

## How fast

[`evals/bench.py`](evals/bench.py) on public synthetic inputs, median of 5 runs, M3 Max (36 GB), MLX 0.32.5:

| Weights | Download | A query | A 1280 px screenshot | A 10 s video window | Peak memory |
| --- | ---: | ---: | ---: | ---: | ---: |
| bf16 | 1.59 GB | 15 ms | 0.34 s | 0.27 s | 2.45 GB |
| 8-bit | 1.15 GB | 10 ms | 0.33 s | 0.27 s | 2.12 GB |
| 4-bit | 0.92 GB | 10 ms | 0.34 s | 0.26 s | 1.95 GB |

A video window includes nothing but the model; decoding 10 frames with ffmpeg adds about 0.3 s.
`.eval()` matters if you load the layers yourself: in training mode mlx-lm's gated-delta layers fall back to a
per-token loop, about 5× slower on long inputs.

## Which weights

| Variant | Hugging Face | Use it when |
| --- | --- | --- |
| bf16 (default) | `Oulasong/WeMM-Embedding-Omni-0.9B-MLX` | you want the reference quality |
| 8-bit | `Oulasong/WeMM-Embedding-Omni-0.9B-MLX-8bit` | you want a smaller download (−28%) and memory (−0.3 GB) at the same retrieval |
| 4-bit | `Oulasong/WeMM-Embedding-Omni-0.9B-MLX-4bit` | space matters most; retrieval held up in our tests, but vectors differ from bf16 (cos ≈ 0.97), so never mix it with another variant in one index |

All three drop the audio tower (Whisper + Q-Former, 108 M parameters) that this port does not run, and store
tensors under their MLX names. `wemm-mlx convert` rebuilds any of them from Tencent's checkpoint; the loader also
reads Tencent's checkpoint directly (`--model tencent/WeMM-Embedding-Omni-0.9B`). Quantization covers the language
model's linear layers; the vision tower and the token embedding table stay bf16. Pick one variant per index: the
index remembers which model built it.

## What you give up

- **No audio.** Speech, music and sound in a video are not used; video search is by frames only (see the "said"
  column above). The upstream audio tower is not ported.
- **Long videos take a while to index.** About 0.6 s per 10 s window, decoding included: an hour of video takes
  about 4 minutes, once.
- **Only the 0.9B model.** The larger WeMM-Embedding-Omni models (3B to 35B) score higher on MMEB-v3
  (58.1 for 0.9B up to 65.4) but are not ported.
- **Apple silicon only.** MLX does not run on Intel Macs, Linux or Windows; use Tencent's code there.
- **Video frames use a fixed budget** of 200 merged tokens per two frames at 1 fps. Upstream's own video sampling
  is tied to its audio-video decoder; for whole clips the port matches upstream given the same frames (see the
  parity table).

## FAQ

**Is it free?** Yes, Apache-2.0, like the model. No account, no key.

**Does anything leave my Mac?** Only the one-time weight download from Hugging Face. Indexing and search run
locally; files are read, never moved or changed.

**How is it different from Spotlight or Photos search?** Those match words in text and pre-set labels. This
compares your sentence with what each picture looks like, so "the dashboard where the line goes up" works on a
screenshot that contains neither word.

**How is it different from CLIP-style image search?** WeMM-Embedding-Omni is trained on visual documents and video
as well as photos (78.5 on MMEB-v3's visual-document tasks and 66.5 on its video tasks, per Tencent's model card),
and one model covers text, images and video. This repository has not benchmarked it against CLIP models.

**Can I use the vectors in my own database?** Yes: `wemm-mlx embed --out vecs.npy`, or `model.embed(...)` in
Python. 1024 dimensions, unit length; `dimension=64…512` gives shorter Matryoshka vectors.

**Uninstall?** `pip uninstall wemm-embedding-mlx`, then delete `~/.cache/wemm-mlx` (indexes) and the model in
`~/.cache/huggingface`. To keep everything in one folder, set `WEMM_MLX_HOME` (indexes) and `WEMM_MLX_MODELS`
(downloaded weights) before the first run.

## Build from source

```bash
git clone https://github.com/realAllenSong/wemm-embedding-mlx && cd wemm-embedding-mlx
uv venv && uv pip install -e ".[dev]"
.venv/bin/python -m pytest -q tests/test_unit.py
WEMM_MODEL=$(wemm-mlx download) .venv/bin/python -m pytest -q tests    # parity with upstream (needs the weights)
```

## License

Apache-2.0, the same as the model: use it, change it, ship it, commercially too. Keep the [LICENSE](LICENSE) and
[NOTICE](NOTICE) files when you redistribute the code or converted weights, and say what you changed.

## Acknowledgments

- [WeMM-Embedding-Omni](https://github.com/Tencent/WeMM-Embedding) by the WeChat Vision team at Tencent
  (Apache-2.0), built on Qwen3.5-0.8B (Alibaba Cloud, Apache-2.0).
- The Qwen3-VL vision tower from [mlx-vlm](https://github.com/Blaizzy/mlx-vlm) by Prince Canuma (MIT), and the
  Qwen3.5 layers from [mlx-lm](https://github.com/ml-explore/mlx-lm) (MIT, Apple).

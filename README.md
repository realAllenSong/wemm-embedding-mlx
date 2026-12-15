<h1 align="center">WeMM-Embedding MLX</h1>

<p align="center">
  Find screenshots, photos, moments in videos and sounds by describing them, on your Mac.<br/>
  Tencent's <b>WeMM-Embedding-Omni-0.9B</b> ported to Apple's <a href="https://github.com/ml-explore/mlx">MLX</a>: text, images, video, audio and mixes of them in one vector space, no PyTorch, nothing leaves the machine.
</p>

<p align="center">
  <b>The right screenshot in the top 5 for 98.5% of described searches, against 70.8% for OCR + a text embedding</b>
  (325 real screenshots, 130 queries; <a href="#how-well-it-finds-things">how it was measured</a>).
</p>

<p align="center">
  <a href="README.zh.md">中文文档</a> · <a href="https://huggingface.co/Oulasong/WeMM-Embedding-Omni-0.9B-MLX">Weights</a> · <a href="#install">Install</a> · <a href="#agents-mcp">MCP server</a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-AGPL--3.0-blue" alt="License: AGPL-3.0" /></a>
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
puts text, pictures, video and sound into one vector space, so a sentence can be compared directly with an image,
a stretch of video or a recording. This repository runs the 0.9B model natively on Apple silicon: the language model
through `mlx-lm`, the vision tower from `mlx-vlm`, the Whisper + Q-Former audio tower ported to MLX, and a NumPy
preprocessor that reproduces the upstream one token for token, pixel for pixel and spectrogram for spectrogram. On
top of it sits a small search tool: point it at a folder, describe what you are looking for, get the file (and for
videos and audio, the 10-second window). An alternative to OCR-based screenshot search
and to CLIP-style image search, for anyone who wants it local and multilingual.

## What it does

- **Search by what things look like.** Describe what a screenshot shows, and it is found even when it holds
  none of your words: "the pricing page with three plans", "a chart going up", "the map with the route to the
  airport".
- **Finds moments in videos.** Videos are cut into 10-second windows of 1 fps frames; a hit tells you the file and
  the time, e.g. `quarterly-review.mp4 0:10-0:20`.
- **Finds sounds.** Audio files (wav, mp3, m4a, flac, ...) are cut into 10-second windows: "a doorbell", "the part
  where someone laughs".
- **Mixed inputs.** Everything Tencent's processor accepts: an image with a caption, a video with its own soundtrack
  or a separate one, an audio clip with text, or text interleaved with several images, videos and recordings in one
  input.
- **Any language.** Queries in English and Chinese are measured below; the model is multilingual.
- **Local and incremental.** The index for a folder is built on first use and refreshed on every search: only
  new or changed files are embedded again. Your files are only read; the index lives in `~/.cache/wemm-mlx`.
- **Three ways in.** A CLI (`wemm-mlx`), an MCP server for Claude, Codex and other agents, and a Python API that
  returns plain NumPy vectors.
- **Faithful port.** Checked against Tencent's own code on 16 inputs covering every modality and mix: identical
  token ids, cosine ≥ 0.99996 in fp32, and in bf16 about as close as upstream's own bf16 run.

## Install

Requirements: a Mac with Apple silicon, Python 3.10+, `ffmpeg` for video search windows (`brew install ffmpeg`).
Audio files and whole videos are read with PyAV and SoundFile, which bring their own libraries.

```bash
pip install "wemm-embedding-mlx[mcp] @ git+https://github.com/realAllenSong/wemm-embedding-mlx"
wemm-mlx download            # 1.8 GB, once
```

For the smaller weights, `export WEMM_MODEL=8bit` (1.35 GB) or `4bit` (1.1 GB) before the first run; see
[Which weights](#which-weights).

`uv tool install "wemm-embedding-mlx[mcp] @ git+https://github.com/realAllenSong/wemm-embedding-mlx"` works too
and keeps it in its own environment.

## Use

```bash
wemm-mlx find "the pricing page with three plans" --in ~/Pictures/Screenshots --in ~/Desktop
wemm-mlx find "where the revenue chart appears" --in ~/Movies --kind video --top 5
wemm-mlx find "a dog barking" --in ~/Recordings --kind audio
wemm-mlx find "收据上的总金额" --in ~/Downloads --json          # JSON for scripts and agents
wemm-mlx index ~/Pictures/Screenshots                         # build the index ahead of time
wemm-mlx embed --text "a red bicycle" --image bike.jpg        # vectors and their cosine similarities
wemm-mlx embed --audio bell.m4a --clip talk.mp4 --with-audio \
               --mixed '["my bike", {"image": "bike.jpg"}]'     # audio, a video with its sound, a mixed input
```

The first search of a folder indexes it: about 0.4 s a screenshot, 0.6 s per 10 s of video and 0.13 s per 10 s
of audio on an M3 Max, file decoding included (model-only numbers below). Later searches only look at new or changed files and, once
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

sound = model.embed(**pre.audio("call.m4a"))                         # up to 360 s; start=, end= for a span
talk = model.embed(**pre.video("talk.mp4", with_audio=True))         # 1 fps, <= 64 frames, plus the soundtrack
dub = model.embed(**pre.video("talk.mp4", audio="voiceover.wav"))    # frames plus a separate soundtrack
card = model.embed(**pre.image("slide.png", text="Q3 revenue"))      # image + caption
mix = model.embed(**pre.message(["Compare", {"image": "a.png"}, "with", {"audio": "b.wav"}]))
same = pre(text="Q3 revenue", image="slide.png")                    # upstream's processor(...) call, as is
```

Queries carry a task instruction, as upstream does; documents (images, frames, recordings, passages) do not.
`Preprocessor.__call__` takes the same arguments as Tencent's processor (`text`, `image`, `video`, `audio`,
`use_audio_in_video`, `instruction`) and the same limits: one image, or one video (with its own or a separate
soundtrack), or one audio per call. `message()` is upstream's structured-message form: several media of any kind
interleaved with text, and system and user turns.

## Agents (MCP)

```bash
claude mcp add wemm-mlx -- wemm-mlx mcp           # Claude Code
codex mcp add wemm-mlx -- wemm-mlx mcp            # Codex
```

For Claude Desktop and other clients, the server is the command `wemm-mlx mcp` on stdio. Tools:

| Tool | What it does |
| --- | --- |
| `find_media(folder, query, kind, top, update)` | ranked images, video windows and audio windows in a folder for a description |
| `index_folder(folder, kind)` | build or refresh a folder's index ahead of time |
| `rank_media(query, paths)` | score a few given image, video or audio files against a description, best first |
| `compare(items, dimension)` | cosine similarity matrix for any inputs: text, files, image + caption, video with sound, interleaved lists |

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
because the search index looks at frames only. Since 0.2.0 the model can also hear a clip (`pre.video(path,
with_audio=True)`, `wemm-mlx embed --clip --with-audio`), but the index still embeds frames, and audio-aware video
search has not been measured yet. If your videos are talks, search their transcripts as well.

**Text memory (LongMemEval-S).** 60 questions, 10 of each type, each searched over its own chat history (about
480 chunks): the evidence session ranked first for 93.3% of questions against 85.0% for Qwen3-Embedding-0.6B,
both 98.3% in the top 5. Computed with Tencent's reference code on the same weights; per-question results in
[`evals/results/longmemeval.json`](evals/results/longmemeval.json). It works for text too; a dedicated text
embedding is smaller and just as good past the first hit.

## Measured fit

Which jobs it is worth using for, from paired tests on a Mac (bf16, 95% bootstrap CIs in brackets). Each row compares it with the way the job is usually done today.

| Job | WeMM | Usual way | Verdict |
|---|---|---|---|
| Find a screenshot by description (325 images, 130 queries, top 5) | 98.5 [96.2, 100] | OCR text + Qwen3-Embedding: 70.8 | Use it |
| Find a moment in a video from its frames (99 windows, 48 queries, top 3) | 87.5 [77.1, 95.8] | transcript + Qwen3-Embedding: 68.8 | Use it |
| Find the shot for a script line in the author's own footage (145 windows, 120 queries, top 3) | 96.7 [93.3, 99.2] | transcript: 50.0 | Use it |
| Video windows with their soundtrack instead of frames only | 81.2 (moments), 96.7 (shots) | frames only: 87.5, 96.7 | Frames only |
| Screenshot plus its OCR text as one input | 97.7 | image only: 98.5 | Image only |
| Find a sound effect by description (157 files, 50 queries, top 5) | 73.0 | file names + Qwen3-Embedding: 96.0 | Not for this |
| Rank sound effects the way the author picked them blind (16 picks) | 9/16 | CLAP: 10/16 | Not for this |
| Find a spoken recording by what is said (1,592 clips, top 1) | 96.6 | transcript + Qwen3-Embedding: 100 | Not for this |

In short: use it for anything you search by how it looks. For sound and speech, a transcript or file names did as well or better. Audio still embeds faithfully (see the parity table), and the sound numbers may change with other libraries and queries. The queries for these tests were written by the author after seeing the media, which flatters every arm a little.

## Checked against upstream

[`tests/test_parity.py`](tests/test_parity.py) compares the port with Tencent's Transformers code (CPU, fp32) on 16
public synthetic inputs ([`tests/fixture_samples.py`](tests/fixture_samples.py); tones, chirps, ffmpeg test patterns
and drawn shapes in [`tests/media`](tests/media); [`tools/make_ref.py`](tools/make_ref.py) writes the fixture).
Token ids and grids must match exactly, pixels and audio features to float tolerance; the table shows the cosine
between embeddings ([`evals/results/parity.json`](evals/results/parity.json)).

| Input | Port fp32 | Port bf16 | Upstream's own bf16 | 8-bit | 4-bit |
| --- | ---: | ---: | ---: | ---: | ---: |
| Text (3) | 0.99999 | 0.99990–0.99992 | 0.99993–0.99995 | 0.99968–0.99978 | 0.9653–0.9762 |
| Image (2) | 0.99999 | 0.99888, 0.99951 | 0.99886, 0.99963 | 0.99867, 0.99930 | 0.9666, 0.9700 |
| Video (1) | 0.99999 | 0.99974 | 0.99983 | 0.99959 | 0.9693 |
| Audio: wav, mp3, m4a + text, 40 s (4) | 0.99996–0.99999 | 0.99944–0.99994 | 0.99839–0.99993 | 0.99778–0.99973 | 0.8773–0.9707 |
| Image + text, video + text (2) | 0.99998, 0.99999 | 0.99894, 0.99977 | 0.99917, 0.99986 | 0.99847, 0.99951 | 0.9394, 0.9588 |
| Video + own / separate soundtrack (2) | 0.99998, 0.99997 | 0.99819, 0.99943 | 0.99884, 0.99892 | 0.99774, 0.99893 | 0.9292, 0.9163 |
| Interleaved messages (2) | 0.99997 | 0.99933, 0.99819 | 0.99919, 0.99863 | 0.99843, 0.99785 | 0.9233, 0.9308 |

The test asks fp32 ≥ 0.999 and bf16 within 10⁻³ of upstream's own bf16 run. The audio tower computes in float32 even
in a bf16 model: in bf16 its Whisper layers drift (the wav sample fell to 0.9950), in float32 audio lands as close as
text and images do. The converted bf16 weights give bit-identical results to Tencent's checkpoint. 4-bit weights
lose more on audio than on anything else; use bf16 or 8-bit for sound. On eight private samples (real screenshots
and video clips) 0.1.0 measured bf16 ≥ 0.9993 and fp32 ≥ 0.99997.

## How fast

[`evals/bench.py`](evals/bench.py) on public synthetic inputs, median of 5 runs, M3 Max (36 GB), MLX 0.32.5. Audio
and the video with sound include decoding and feature extraction; the other columns are the model only.

| Weights | Download | A query | A 1280 px screenshot | A 10 s video window | 10 s of audio | 10 s video with sound | Peak memory |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| bf16 | 1.79 GB | 26 ms | 0.36 s | 0.29 s | 0.13 s | 0.58 s | 2.93 GB |
| 8-bit | 1.35 GB | 15 ms | 0.37 s | 0.30 s | 0.13 s | 0.59 s | 2.65 GB |
| 4-bit | 1.12 GB | 12 ms | 0.38 s | 0.29 s | 0.12 s | 0.60 s | 2.42 GB |

Measured while another embedding job shared the GPU; on a quiet machine 0.1.0 measured 15 ms a bf16 query and
0.34 s a screenshot, and an A/B run of 0.1.0 against this version on the same weights gave the same times. The 10 s
video window is 946 tokens, 10 s of audio 175, the 10 s video with sound 1,296 (10 frames at upstream's size policy
plus 150 audio tokens: audio is encoded in 30 s chunks). A video window's frames take about 0.3 s more to decode with ffmpeg. `.eval()` matters if
you load the layers yourself: in training mode mlx-lm's gated-delta layers fall back to a per-token loop, about 5×
slower on long inputs.

## Which weights

| Variant | Hugging Face | Use it when |
| --- | --- | --- |
| bf16 (default) | `Oulasong/WeMM-Embedding-Omni-0.9B-MLX` | you want the reference quality |
| 8-bit | `Oulasong/WeMM-Embedding-Omni-0.9B-MLX-8bit` | you want a smaller download (−28%) and memory (−0.3 GB) at the same retrieval |
| 4-bit | `Oulasong/WeMM-Embedding-Omni-0.9B-MLX-4bit` | space matters most and you search images and video; retrieval held up in our tests, but vectors differ from bf16 (cos ≈ 0.97, 0.88 to 0.97 for audio), so never mix it with another variant in one index |

All three keep every tower, the audio tower (Whisper + Q-Former, 108 M parameters) included, and store tensors
under their MLX names. `wemm-mlx convert` rebuilds any of them from Tencent's checkpoint; the loader also
reads Tencent's checkpoint directly (`--model tencent/WeMM-Embedding-Omni-0.9B`). Quantization covers the language
model's linear layers; the vision tower, the audio tower and the token embedding table stay bf16 (the audio tower is
0.2 GB; 8-bit would save 0.1 GB, not worth the drift). Pick one variant per index: the index remembers which model
built it. Weights converted by 0.1.0 have no audio tower; they still load, and audio inputs ask for the new weights.

## What you give up

- **Video search windows are frames only.** The index embeds 10 frames per 10 s window without the soundtrack (see
  the "said" column above). Video with its sound works through `embed --clip --with-audio`, `pre.video(...,
  with_audio=True)` and the MCP `compare` tool, but is not part of `find` yet.
- **Audio is cut at 360 s per input**, as upstream does; `find` uses 10 s windows, so long recordings are covered
  window by window.
- **Upstream's limits apply.** One image, or one video, or one audio per `Preprocessor(...)` call (several only
  through `message()`); a soundtrack needs the original video file, not extracted frames; frames of one video must
  share one size.
- **Long videos take a while to index.** About 0.6 s per 10 s window, decoding included: an hour of video takes
  about 4 minutes, once.
- **Only the 0.9B model.** The larger WeMM-Embedding-Omni models (3B to 35B) score higher on MMEB-v3
  (58.1 for 0.9B up to 65.4) but are not ported.
- **Apple silicon only.** MLX does not run on Intel Macs, Linux or Windows; use Tencent's code there.
- **Search windows use a fixed frame budget** of 200 merged tokens per two frames at 1 fps, decoded with ffmpeg
  at 480p. Whole videos through `pre.video()` follow upstream's own sampling and size policy exactly.

## FAQ

**Is it free?** Yes, for individuals and at work: the code is AGPL-3.0, the model Apache-2.0. Companies that build
the code into a closed-source product or service can buy a commercial licence (song@entropinia.com). No account,
no key.

**Does anything leave my Mac?** Only the one-time weight download from Hugging Face. Indexing and search run
locally; files are read, never moved or changed.

**How is it different from Spotlight or Photos search?** Those match words in text and pre-set labels. This
compares your sentence with what each picture looks like, so "the dashboard where the line goes up" works on a
screenshot that contains neither word.

**How is it different from CLIP-style image search?** WeMM-Embedding-Omni is trained on visual documents and video
as well as photos (78.5 on MMEB-v3's visual-document tasks and 66.5 on its video tasks, per Tencent's model card),
and one model covers text, images, video and audio. This repository has not benchmarked it against CLIP models.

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

- **Code:** [GNU Affero General Public License v3.0](LICENSE). Use it, study it, change it and share it freely. If you
  distribute this code or a modified version, or offer it to others as a network service, you must publish your
  complete source under the AGPL-3.0 as well, keep the copyright and licence notices, and keep the attribution line
  given in [NOTICE](NOTICE) in your documentation or about page (section 7(b) of the licence).
- **Commercial licence:** to build it into a closed-source product or service, or to use it without the AGPL's
  conditions, write to song@entropinia.com.
- **Model weights:** WeMM-Embedding-Omni and the converted weights stay under Tencent's Apache-2.0 licence; the
  AGPL covers this code only.
- **Contributions:** pull requests need a one-time signature of the [CLA](CLA.md), so the code can stay available
  under both the AGPL and commercial licences.

## Acknowledgments

- [WeMM-Embedding-Omni](https://github.com/Tencent/WeMM-Embedding) by the WeChat Vision team at Tencent
  (Apache-2.0), built on Qwen3.5-0.8B (Alibaba Cloud, Apache-2.0) and whisper-small (OpenAI, Apache-2.0).
- The Qwen3-VL vision tower from [mlx-vlm](https://github.com/Blaizzy/mlx-vlm) by Prince Canuma (MIT), and the
  Qwen3.5 layers from [mlx-lm](https://github.com/ml-explore/mlx-lm) (MIT, Apple).
- torchaudio's resampler (BSD-2) and Transformers' Whisper features (Apache-2.0), ported to NumPy;
  [PyAV](https://github.com/PyAV-Org/PyAV) and [SoundFile](https://github.com/bastibe/python-soundfile) for decoding.

---
license: apache-2.0
library_name: mlx
pipeline_tag: feature-extraction
base_model: tencent/WeMM-Embedding-Omni-0.9B
{relation}tags:
- mlx
- apple-silicon
- embedding
- multimodal-embedding
- image-search
- video-search
- audio-search
- mrl
language:
- en
- zh
---

# WeMM-Embedding-Omni-0.9B MLX{title_suffix}

[Tencent WeMM-Embedding-Omni-0.9B](https://huggingface.co/tencent/WeMM-Embedding-Omni-0.9B) converted for
Apple silicon with [wemm-embedding-mlx](https://github.com/realAllenSong/wemm-embedding-mlx): text, images, video
(with or without its soundtrack), audio and mixes of them in one 1024-dimension space, no PyTorch. {variant_line}

```bash
pip install "wemm-embedding-mlx[mcp] @ git+https://github.com/realAllenSong/wemm-embedding-mlx"
wemm-mlx --model {repo} find "the pricing page with three plans" --in ~/Pictures/Screenshots
```

```python
from wemm_mlx import WeMMEmbedding, Preprocessor
from wemm_mlx.hub import resolve

path = resolve("{repo}")
model, pre = WeMMEmbedding.load(path), Preprocessor(path)
q = model.embed(**pre.text("a chart going up", "Find the screenshot or image that matches this description"))
v = model.embed(**pre.image("shot.png"))
print(q @ v)                        # cosine; unit vectors, 1024 dims (dimension=64...512 for Matryoshka)

a = model.embed(**pre.audio("doorbell.m4a"))                         # wav, mp3, m4a, flac, ...
c = model.embed(**pre.video("clip.mp4", with_audio=True))            # frames + the clip's soundtrack
m = model.embed(**pre.message(["my bike", {{"image": "bike.jpg"}}]))   # interleaved text and media
```

## What changed from Tencent's checkpoint

- All three towers are kept: language model, vision, and audio (Whisper encoder + Q-Former, 108 M parameters).
- Tensors are stored under their MLX parameter names and convolution kernels are transposed to MLX layout.
{quant_line}
- Made with `wemm-mlx convert{convert_args}` from revision `027287f5` of the original repo.

## Quality

Cosine similarity with Tencent's Transformers code in fp32, on the public synthetic fixture of the GitHub repo
({n_samples} inputs: texts, images, video, audio in four formats, image + text, video + text, video with its own and with a
separate soundtrack, interleaved messages); token ids match upstream exactly:

| | This variant | bf16 variant | Upstream's own bf16 |
| --- | ---: | ---: | ---: |
| Lowest of the {n_samples} | {parity_min} | {parity_bf16} | {parity_up} |
| Lowest with audio (7) | {parity_audio} | {parity_audio_bf16} | {parity_audio_up} |

Retrieval on the author's own files (325 screenshots / 130 en+zh queries; 99 video windows / 48 queries),
95% bootstrap CIs, measured with version 0.1.0 (no audio retrieval set yet):

| | Screenshot in top 5 | Video window in top 3 |
| --- | ---: | ---: |
| This variant | {img_r5} | {vid_r3} |
| bf16 | 98.5% [96.2, 100] | 87.5% [77.1, 95.8] |
| Local OCR / transcript + Qwen3-Embedding-0.6B | 70.8% [63.1, 78.5] | 68.8% [56.2, 81.2] |

Speed on an M3 Max: {speed}. Details and scripts: the GitHub repo's README and `evals/`.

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

## License

The weights: Apache-2.0, as the original model. This is a Derivative Work of WeMM-Embedding-Omni (Copyright (C) 2026 Tencent);
the changes above are not endorsed by Tencent. See [NOTICE](NOTICE) and [LICENSE](LICENSE). WeMM-Embedding-Omni-0.9B
builds on Qwen/Qwen3.5-0.8B and openai/whisper-small (both Apache-2.0). The wemm-embedding-mlx code that runs them is
a separate work under the GNU AGPL v3 with a commercial option (see its repository).

Citation: the WeMM-Embedding technical report, [arXiv:2612.15097](https://arxiv.org/abs/2612.15097).

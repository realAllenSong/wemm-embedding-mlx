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
- mrl
language:
- en
- zh
---

# WeMM-Embedding-Omni-0.9B MLX{title_suffix}

[Tencent WeMM-Embedding-Omni-0.9B](https://huggingface.co/tencent/WeMM-Embedding-Omni-0.9B) converted for
Apple silicon with [wemm-embedding-mlx](https://github.com/realAllenSong/wemm-embedding-mlx): text, images and
video frames in one 1024-dimension space, no PyTorch. {variant_line}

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
```

## What changed from Tencent's checkpoint

- The audio tower (Whisper + Q-Former, 108 M parameters) is removed: the MLX port runs text, image and video frames.
- Tensors are stored under their MLX parameter names and convolution kernels are transposed to MLX layout.
{quant_line}
- Made with `wemm-mlx convert{convert_args}` from revision `027287f5` of the original repo.

## Quality

Cosine similarity with Tencent's Transformers code in fp32, on the public fixture of the GitHub repo (3 texts,
2 images, 1 video):

| | This variant | bf16 reference | Upstream's own bf16 |
| --- | ---: | ---: | ---: |
| Lowest of the 6 | {parity_min} | 0.99888 | 0.99900 |

Retrieval on the author's own files (325 screenshots / 130 en+zh queries; 99 video windows / 48 queries),
95% bootstrap CIs:

| | Screenshot in top 5 | Video window in top 3 |
| --- | ---: | ---: |
| This variant | {img_r5} | {vid_r3} |
| bf16 | 98.5% [96.2, 100] | 87.5% [77.1, 95.8] |
| Local OCR / transcript + Qwen3-Embedding-0.6B | 70.8% [63.1, 78.5] | 68.8% [56.2, 81.2] |

Speed on an M3 Max: {speed}. Details and scripts: the GitHub repo's README and `evals/`.

## License

Apache-2.0, as the original model. This is a Derivative Work of WeMM-Embedding-Omni (Copyright (C) 2026 Tencent);
the changes above are not endorsed by Tencent. See [NOTICE](NOTICE) and [LICENSE](LICENSE). WeMM-Embedding-Omni-0.9B
builds on Qwen/Qwen3.5-0.8B (Apache-2.0).

Citation: the WeMM-Embedding technical report, [arXiv:2612.15097](https://arxiv.org/abs/2612.15097).

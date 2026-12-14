# Launch plan (drafts; the owner decides and posts)

Order, after the owner says go:

1. Upload the three weight folders to Hugging Face (tools/hf/UPLOAD.md), look at the private pages, make them
   public. Then make the GitHub repo public, enable CI (`gh workflow enable tests.yml`) and check it passes.
2. Tag v0.1.0 and publish the release with the CHANGELOG text.
3. Tell Tencent's WeMM-Embedding team (an issue or discussion on Tencent/WeMM-Embedding, draft below) and offer the
   port to mlx-vlm (an issue first, asking whether they want a `wemm_embedding` model type; draft below).
4. Lists: awesome-mlx (merges in days; fork exists at realAllenSong/awesome-mlx). One line, their format.
5. X post (below). Optional: r/LocalLLaMA, V2EX, 即刻 (drafts below; the owner posts by hand).

## Note to Tencent/WeMM-Embedding

> Thanks for releasing WeMM-Embedding-Omni under Apache-2.0. I ported the 0.9B model to Apple's MLX (text, image
> and video frames; no audio yet): https://github.com/realAllenSong/wemm-embedding-mlx, converted weights at
> https://huggingface.co/Oulasong/WeMM-Embedding-Omni-0.9B-MLX. It matches your Transformers code at cosine
> ≥ 0.99999 in fp32 on a public fixture, and in bf16 sits where your own bf16 run does. Credited in README and
> NOTICE. If you'd like to list it next to the FP8 and GGUF builds, it's yours to link.

## Issue for Blaizzy/mlx-vlm

> Would you take WeMM-Embedding-Omni (Tencent, Apache-2.0) as an embedding model type? It is Qwen3.5 text layers
> plus the Qwen3-VL vision tower you already have, with interleaved M-RoPE and the last hidden state of an
> `<embedding>` token as the vector. I have a working port (https://github.com/realAllenSong/wemm-embedding-mlx,
> parity tests against the Transformers code included) that reuses your qwen3_vl vision.py. Happy to open a PR
> shaped however you prefer.

## awesome-mlx line

`- [wemm-embedding-mlx](https://github.com/realAllenSong/wemm-embedding-mlx) - Tencent WeMM-Embedding-Omni on MLX: search screenshots, photos and video moments by description, with CLI and MCP server.`

## X (English)

Search your screenshots and videos by describing them, locally on a Mac:
- Tencent's WeMM-Embedding-Omni ported to MLX: text, images, video in one space, no PyTorch
- right screenshot in the top 5 for 98.5% of 130 queries, vs 70.8% for OCR + a text embedding
- 0.34 s a screenshot, 2.5 GB memory; CLI + MCP server for agents

Apache-2.0. github.com/realAllenSong/wemm-embedding-mlx

## 即刻 / V2EX（中文）

用一句话找 Mac 上的截图和视频片段，全在本地：腾讯 WeMM-Embedding-Omni 移植到 MLX，文字、图片、视频在同一个向量空间，不需要
PyTorch。325 张真实截图、130 条中英文查询，98.5% 能排进前 5；先 OCR 再用文本向量搜只有 70.8%。一张截图 0.34 秒，内存 2.5 GB，
带命令行和给 agent 用的 MCP。Apache-2.0。
github.com/realAllenSong/wemm-embedding-mlx

Test conditions for every post: M3 Max 36 GB, MLX 0.32.5, bf16 weights, the author's own screenshots (evals/).

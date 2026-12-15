# Launch plan (drafts; the owner decides and posts)

Order, after the owner says go:

1. Upload the three weight folders to Hugging Face (tools/hf/UPLOAD.md), look at the private pages, make them
   public. Then make the GitHub repo public, enable CI (`gh workflow enable tests.yml`) and check it passes.
2. Tag v0.2.0 and publish the release with the CHANGELOG text.
3. Tell Tencent's WeMM-Embedding team (an issue or discussion on Tencent/WeMM-Embedding, draft below) and offer the
   port to mlx-vlm (an issue first, asking whether they want a `wemm_embedding` model type; draft below).
4. Lists: awesome-mlx (merges in days; fork exists at realAllenSong/awesome-mlx). One line, their format.
5. X post (below). Optional: r/LocalLLaMA, V2EX, 即刻 (drafts below; the owner posts by hand).

## Note to Tencent/WeMM-Embedding

> Thanks for releasing WeMM-Embedding-Omni under Apache-2.0. I ported the 0.9B model to Apple's MLX, audio tower
> and mixed inputs included: https://github.com/realAllenSong/wemm-embedding-mlx, converted weights at
> https://huggingface.co/Oulasong/WeMM-Embedding-Omni-0.9B-MLX. On a public fixture of 16 inputs (text, image, video,
> audio, video with its soundtrack, interleaved messages) it reproduces your processor's token ids exactly and
> matches your Transformers code at cosine ≥ 0.99996 in fp32. One thing I hit: h5_modeling_whisper.py builds the
> Q-Former and audio_proj with dtype=torch.bfloat16, so loading the model in float32 fails on audio with "mixed
> dtype" on CPU. Credited in README and
> NOTICE. If you'd like to list it next to the FP8 and GGUF builds, it's yours to link.

## Issue for Blaizzy/mlx-vlm

> Would you take WeMM-Embedding-Omni (Tencent, Apache-2.0) as an embedding model type? It is Qwen3.5 text layers
> plus the Qwen3-VL vision tower you already have, with interleaved M-RoPE and the last hidden state of an
> `<embedding>` token as the vector. I have a working port (https://github.com/realAllenSong/wemm-embedding-mlx,
> parity tests against the Transformers code included) that reuses your qwen3_vl vision.py. Happy to open a PR
> shaped however you prefer.

## awesome-mlx line

`- [wemm-embedding-mlx](https://github.com/realAllenSong/wemm-embedding-mlx) - Tencent WeMM-Embedding-Omni on MLX: text, image, video and audio embeddings; search screenshots, photos, video moments and sounds by description, with CLI and MCP server.`

## X (English)

Search your screenshots and videos by describing them, locally on a Mac:
- Tencent's WeMM-Embedding-Omni ported to MLX: text, images, video and audio in one space, no PyTorch
- right screenshot in the top 5 for 98.5% of 130 queries, vs 70.8% for OCR + a text embedding
- 0.34 s a screenshot, 0.13 s per 10 s of audio, 2.9 GB memory; CLI + MCP server for agents

AGPL-3.0 code, Apache-2.0 weights. github.com/realAllenSong/wemm-embedding-mlx

## 即刻 / V2EX（中文）

用一句话找 Mac 上的截图和视频片段，全在本地：腾讯 WeMM-Embedding-Omni 移植到 MLX，文字、图片、视频、音频在同一个向量空间，不需要
PyTorch。325 张真实截图、130 条中英文查询，98.5% 能排进前 5；先 OCR 再用文本向量搜只有 70.8%。一张截图 0.34 秒，10 秒音频 0.13 秒，内存 2.9 GB，
带命令行和给 agent 用的 MCP。代码 AGPL-3.0，权重 Apache-2.0。
github.com/realAllenSong/wemm-embedding-mlx

Test conditions for every post: M3 Max 36 GB, MLX 0.32.5, bf16 weights, the author's own screenshots (evals/).

# Changelog

## 0.1.0 (2026-12-15)

First release.

- **MLX port of WeMM-Embedding-Omni-0.9B** (text, image, video frames): mlx-lm's Qwen3.5 layers with interleaved
  multimodal RoPE, mlx-vlm's Qwen3-VL vision tower, a NumPy preprocessor that matches upstream token for token and
  pixel for pixel. Parity with Tencent's code: cosine ≥ 0.99997 in fp32; bf16 within 5·10⁻⁴ of upstream's own bf16
  run (lowest 0.99888 vs 0.99900).
- **Converted weights** without the audio tower: bf16 (1.6 GB, bit-identical output), 8-bit (1.2 GB) and 4-bit
  (0.96 GB) language-model quantization, with parity and retrieval measured for each.
- **`wemm-mlx find`**: search a folder's images and 10-second video windows by description, with an incremental
  index. On 325 real screenshots, 98.5% of 130 en+zh queries find their picture in the top 5 (local OCR +
  Qwen3-Embedding-0.6B: 70.8%); on 99 video windows, 87.5% of 48 queries find the right one in the top 3
  (transcript + Qwen3-Embedding-0.6B: 68.8%).
- `--in` can be repeated to search several folders with one model load; `WEMM_MLX_MODELS` keeps downloaded weights
  in a folder of their own.
- **MCP server** (`wemm-mlx mcp`) with `find_media`, `index_folder` and `rank_media`; works with MCP SDK 1.x and 2.x.
- **Found while porting:** mlx-lm's gated-delta layers run their fused Metal kernel only in eval mode; without
  `.eval()` a 1280 px screenshot took 2.5 s instead of 0.45 s.

# Changelog

## 0.2.0 (2026-12-15)

Everything Tencent's processor accepts, now in MLX: audio, video with its soundtrack, and mixed inputs.

- **Audio.** The Whisper encoder and Q-Former audio tower is ported (`wemm_mlx/whisper.py`), with torch-free audio
  reading, resampling and log-mel features (`wemm_mlx/media.py`): wav, flac and mp3 through SoundFile, m4a/aac and
  anything else through PyAV, mixed to mono and resampled to 16 kHz exactly as upstream (torchaudio's windowed-sinc
  resampler ported to NumPy). Up to 360 s per input, as upstream. The tower always computes in float32: in bf16 its
  activations drift enough to cost up to 0.004 cosine.
- **Video as upstream reads it.** `Preprocessor.video(path)` decodes with PyAV at 1 fps (up to 64 frames) on upstream's
  frame grid; `with_audio=True` adds the clip's own soundtrack, `audio=` a separate one, interleaved per two frames
  as upstream does.
- **Mixed and interleaved input.** `Preprocessor(text=, image=, video=, audio=, use_audio_in_video=, instruction=)`
  mirrors upstream's call; `Preprocessor.message([...])` takes text interleaved with several images, videos and audio
  clips, and multi-turn system/user messages, like upstream's structured messages.
- **Image size policy fixed to upstream's**: 64 to 8192 merged tokens (0.1 used 4 to 16384; images between 65,536 and
  8.4 million pixels in area are unaffected).
- `Preprocessor.frames()` now follows upstream's frame policy by default (up to 64 frames, 256 merged tokens per two
  frames; 0.1 kept 16 frames at 200 tokens); the search index still passes `frame_tokens=200`.
- **Parity**, on a fixture of 16 public synthetic inputs (texts, images, video, four audio formats, a 40 s two-chunk
  clip, image + text, video + text, video with its own and a separate soundtrack, interleaved messages): token ids
  identical to upstream; fp32 cosine ≥ 0.99996 for every input; bf16 ≥ 0.99819. 4-bit weights are weak on audio
  (0.877 to 0.971) and are not recommended for it.
- **Search and tools.** `wemm-mlx find --kind audio` indexes audio files in 10-second windows; `wemm-mlx embed`
  takes `--audio PATH[@S-E]`, `--clip PATH [--with-audio]` and `--mixed JSON`; the MCP server adds `compare` (any
  mix of inputs, similarity matrix) and audio in `find_media`, `index_folder` and `rank_media`.
- **Index format 2.** Indexes now live in `<key>.v2.npz`; 0.1 indexes are left in place and rebuilt once on the next
  search.
- **Converted weights keep the audio tower** in bf16 (+0.2 GB): bf16 1.79 GB, 8-bit 1.35 GB, 4-bit 1.12 GB.
- **Found while porting:** Tencent's Whisper encoder creates its Q-Former and projection with `dtype=torch.bfloat16`
  hard-coded, so loading the original model in float32 fails on audio with "mixed dtype" on CPU; the fixture
  builder upcasts those two modules.
- **Licence:** the code is now AGPL-3.0 with a commercial option and a contributor licence agreement (see NOTICE and
  CLA.md). The model and converted weights stay under Tencent's Apache-2.0.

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

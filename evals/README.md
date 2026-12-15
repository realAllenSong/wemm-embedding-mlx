# Evals

Every number in the README comes from a file here.

| File | What | Rerun |
| --- | --- | --- |
| `bench.py` → `results/speed.json` | speed and peak memory per weight variant, public synthetic inputs (query, screenshot, video window, 10 s audio, image + caption, 10 s video with its soundtrack) | `python evals/bench.py DIR_bf16 DIR_8bit DIR_4bit` |
| `parity.py` → `results/parity.json`, `../tests/test_parity.py` | cosine with Tencent's Transformers code (fp32) on the 16 public synthetic inputs of `tests/fixture_samples.py` (text, image, video, audio, image + text, video + text, video with its own or a separate soundtrack, interleaved messages); the test also checks token ids, pixels and audio features | `python evals/parity.py fp32=DIR bf16=DIR 8bit=DIR 4bit=DIR`; `WEMM_MODEL=DIR pytest tests` (fixture: `tools/make_ref.py`, needs torch) |
| `results/retrieval.json` | screenshot search (325 images, 130 en+zh queries) and video-moment search (99 windows, 48 queries): every query's rank for every method, plus bootstrap CIs | private data: only the ranks are published |
| `results/longmemeval.json` | LongMemEval-S, 60 questions (10 per type): per-question hits for WeMM-Embedding-Omni-0.9B and Qwen3-Embedding-0.6B | question ids listed; chat histories chunked by the author's memory tool |

Retrieval protocol: each image query must find its one picture among all 325; each video query its window(s)
among all 99. Images are shrunk to 1280 px on the long side; video windows are 10 frames (1 fps) at 480p with a
200-token budget per two frames. Queries carry the task instruction ("Find the screenshot or image that matches
this description" / "… video moment …"); documents carry none. Baselines: local OCR text (Wemute) or a local
transcript (ThunderTalk) embedded with Qwen3-Embedding-0.6B (MLX), queries with Qwen3's instruction format.
Confidence intervals: 10,000 bootstrap resamples over queries.

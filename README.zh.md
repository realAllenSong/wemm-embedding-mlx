<h1 align="center">WeMM-Embedding MLX</h1>

<p align="center">
  用一句话找到 Mac 上的截图、照片和视频里的某一段。<br/>
  腾讯 <b>WeMM-Embedding-Omni-0.9B</b> 移植到苹果 <a href="https://github.com/ml-explore/mlx">MLX</a>：文字、图片、视频在同一个向量空间里，不需要 PyTorch，文件不出本机。
</p>

<p align="center">
  <b>描述一张截图去找，98.5% 的情况下它在前 5 名里；先 OCR 再用文本向量检索只有 70.8%</b>
  （325 张真实截图、130 条查询；<a href="#找得准不准">怎么测的</a>）。
</p>

<p align="center">
  <a href="README.md">English</a> · <a href="https://huggingface.co/Oulasong/WeMM-Embedding-Omni-0.9B-MLX">模型权重</a> · <a href="#安装">安装</a> · <a href="#给-agent-用mcp">MCP</a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue" alt="许可证：Apache-2.0" /></a>
  <img src="https://img.shields.io/badge/platform-Apple%20silicon-black" alt="平台：Apple silicon" />
  <img src="https://img.shields.io/badge/MLX-native-orange" alt="MLX 原生" />
  <img src="https://img.shields.io/badge/python-3.10%2B-3776ab" alt="Python 3.10+" />
  <a href="https://huggingface.co/Oulasong/WeMM-Embedding-Omni-0.9B-MLX"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20weights-Oulasong-yellow" alt="Hugging Face 权重" /></a>
</p>

<p align="center">
  <img src="assets/hero.gif" width="760" alt="在终端里运行 wemm-mlx find：一句描述找到对应的截图，以及视频里对应的 10 秒片段" />
  <br/><sub>M3 Max 上的真实输出（bf16 权重），分数、排名和耗时都是命令原样打印的。演示文件夹是布置出来的：8 张应用截图和一段 40 秒的幻灯片视频，由 <code>promo/make_demo.py</code> 从 HTML 画出来，可以自己重跑。</sub>
</p>

---

[WeMM-Embedding-Omni](https://huggingface.co/tencent/WeMM-Embedding-Omni-0.9B) 是腾讯微信视觉团队的全模态向量模型，
把文字、图片和视频放进同一个向量空间，一句话可以直接和一张图或一段视频比相似度。这个仓库让 0.9B 版本原生跑在 Apple
silicon 上：语言模型用 `mlx-lm`，视觉塔来自 `mlx-vlm`，预处理用 NumPy 重写，逐 token、逐像素和官方一致。上面再搭了一个
小搜索工具：指定文件夹，描述你要找的东西，返回文件（视频还会给出是哪 10 秒）。可以替代基于 OCR 的截图搜索和 CLIP 类图片
搜索，适合想在本地、用中英文搜的人。

## 能做什么

- **按画面内容搜。** 描述截图上画的东西，图里没有这几个字也能找到："三档价格的定价页"、"一条往上走的曲线"、
  "去机场路线的地图"。
- **找到视频里的某一段。** 视频切成 10 秒一段、每秒一帧；命中结果告诉你是哪个文件、第几秒，比如
  `quarterly-review.mp4 0:10-0:20`。
- **中英文都行。** 下面测了中文和英文查询；模型本身是多语言的。
- **本地、增量。** 第一次搜索时给文件夹建索引，之后每次搜索只重新处理新增或改过的文件。只读你的文件，不改不挪；索引在
  `~/.cache/wemm-mlx`。
- **三种用法。** 命令行 `wemm-mlx`、给 Claude / Codex 等 agent 用的 MCP 服务，以及返回 NumPy 向量的 Python 接口。
- **忠实移植。** 和腾讯官方代码逐项对过：fp32 余弦 ≥ 0.99997；bf16 和官方自己的 bf16 一样接近。

## 安装

需要：Apple silicon 的 Mac，Python 3.10+；处理视频要 `ffmpeg`（`brew install ffmpeg`）。

```bash
pip install "wemm-embedding-mlx[mcp] @ git+https://github.com/realAllenSong/wemm-embedding-mlx"
wemm-mlx download            # 只下一次，1.6 GB
```

想用更小的权重，第一次运行前 `export WEMM_MODEL=8bit`（1.2 GB）或 `4bit`（0.9 GB），见[选哪份权重](#选哪份权重)。

也可以用 `uv tool install "wemm-embedding-mlx[mcp] @ git+https://github.com/realAllenSong/wemm-embedding-mlx"`，装在独立环境里。

## 用法

```bash
wemm-mlx find "三档价格的定价页" --in ~/Pictures/Screenshots --in ~/Desktop
wemm-mlx find "出现地区营收柱状图的地方" --in ~/Movies --kind video --top 5
wemm-mlx find "收据上的总金额" --in ~/Downloads --json            # 给脚本和 agent 用的 JSON
wemm-mlx index ~/Pictures/Screenshots                           # 提前建好索引
wemm-mlx embed --text "一辆红色自行车" --image bike.jpg          # 输出向量和两两余弦相似度
```

第一次搜某个文件夹会先建索引：M3 Max 上一张截图约 0.4 秒，视频每 10 秒约 0.6 秒，都含解码（只算模型的数字见下面的速度表）。之后只处理新增或
改过的文件，模型加载好以后一次搜索不到 1 秒。

### Python

```python
from wemm_mlx import WeMMEmbedding, Preprocessor, video_frames
from wemm_mlx.hub import resolve

path = resolve()                      # 第一次会下载权重；也可以传本地文件夹
model, pre = WeMMEmbedding.load(path), Preprocessor(path)

q = model.embed(**pre.text("三档价格的定价页",
                           "Find the screenshot or image that matches this description"))
img = model.embed(**pre.image("shot.png"))
clip = model.embed(**pre.frames(video_frames("talk.mp4", 30, 40)))   # 30–40 秒，每秒一帧
print(q @ img, q @ clip)              # 单位向量，1024 维；model.embed(..., dimension=256) 得到 Matryoshka 短向量
```

和官方一样，查询带任务指令，文档（图片、视频帧、段落）不带。

## 给 agent 用（MCP）

```bash
claude mcp add wemm-mlx -- wemm-mlx mcp           # Claude Code
codex mcp add wemm-mlx -- wemm-mlx mcp            # Codex
```

Claude Desktop 等其他客户端：服务命令就是 `wemm-mlx mcp`（stdio）。工具：

| 工具 | 作用 |
| --- | --- |
| `find_media(folder, query, kind, top, update)` | 按描述在文件夹里找图片和视频片段，按相似度排序 |
| `index_folder(folder, kind)` | 提前给文件夹建索引或更新索引 |
| `rank_media(query, paths)` | 给几个指定文件按描述打分，从高到低 |

模型在第一次调用时加载（1–2 秒），之后常驻内存；命令行和 MCP 共用索引。

## 找得准不准

在作者自己的文件上测的，文件不公开：脚本和每条查询的结果在 [`evals/`](evals/)，图片和视频不在。方括号里是 95% bootstrap
置信区间。M3 Max，2026 年 12 月。

**截图。** 作者 Mac 上的 325 张真实图片，大多是应用截图和文档页面，也有图表、照片和表情包。挑出 65 张，按画面内容各写一条
英文和一条中文描述，共 130 条查询；每条查询要在全部 325 张里找到它对应的那一张。

| 方法 | 前 5 名命中 | 第 1 名命中 | 英文 / 中文（前 5） |
| --- | ---: | ---: | --- |
| **本移植，bf16** | **98.5%** [96.2, 100] | **85.4%** | 100 / 97 |
| 本移植，8-bit | 97.7% [94.6, 100] | 84.6% | 98 / 97 |
| 本移植，4-bit | 97.7% [94.6, 100] | 85.4% | 98 / 97 |
| 本地 OCR + Qwen3-Embedding-0.6B | 70.8% [63.1, 78.5] | 52.3% | 69 / 72 |

OCR 这一行是公平的对照：把每张截图里的字读出来，再用一个很强的文本向量模型去搜这些字。字多的截图上它表现不错（前 5 命中
89%，本移植 98%），偏画面的截图上就不行了（58% 对 99%）。

**视频里的片段。** 作者带旁白的讲解视频和产品视频，切成 99 个 10 秒片段；48 条查询（20 条问说了什么，16 条问画面上有什么，
12 条两者都有），正确片段要排进前 3。

| 方法 | 前 3 名命中 | 第 1 名命中 | 说的 / 画面 / 两者 |
| --- | ---: | ---: | --- |
| **本移植，bf16（只看画面）** | **87.5%** [77.1, 95.8] | **75.0%** | 90 / 81 / 92 |
| 本移植，8-bit | 87.5% [77.1, 95.8] | 77.1% | 90 / 81 / 92 |
| 本移植，4-bit | 87.5% [77.1, 95.8] | 70.8% | 95 / 75 / 92 |
| 本地转写 + Qwen3-Embedding-0.6B | 68.8% [56.2, 81.2] | 54.2% | 100 / 12 / 92 |

输在哪：只在声音里出现的内容。这类查询转写稿更好（100% 对 90%），因为本移植只看画面，没有移植音频塔。讲座类视频建议同时
搜转写稿。

**文本记忆（LongMemEval-S）。** 60 道题，每类 10 道，每道题在它自己的聊天记录（约 480 个片段）里检索：证据所在的会话排第一
的比例 93.3%，Qwen3-Embedding-0.6B 是 85.0%；前 5 名两者都是 98.3%。用腾讯官方代码、同一份权重算的；逐题结果在
[`evals/results/longmemeval.json`](evals/results/longmemeval.json)。文本也能用；专门的文本向量模型更小，过了第一名效果一样。

## 和官方实现对过

[`tests/test_parity.py`](tests/test_parity.py) 在公开的合成输入上（[`tools/make_ref.py`](tools/make_ref.py) 生成）把本移植
和腾讯的 Transformers 代码（CPU、fp32）对比：3 段文字、2 张图、1 段视频。token、图片网格和像素值必须完全一致；表里是向量
之间的余弦相似度。

| | 本移植 fp32 | 本移植 bf16 | 官方自己的 bf16 | 8-bit | 4-bit |
| --- | ---: | ---: | ---: | ---: | ---: |
| 文字（3） | 0.99999 | 0.99990–0.99992 | 0.99993–0.99995 | 0.99968–0.99978 | 0.9653–0.9762 |
| 图片（2） | 0.99999 | 0.99888, 0.99951 | 0.99900, 0.99956 | 0.99867, 0.99930 | 0.9666, 0.9700 |
| 视频（1） | 0.99999 | 0.99954 | 0.99975 | 0.99927 | 0.9694 |

bf16 落在官方自己 bf16 的位置；测试要求 fp32 ≥ 0.9999，bf16 和官方 bf16 的差距不超过 5·10⁻⁴。转换后的 bf16 权重和腾讯原
始权重输出逐位相同。在 8 个私有样本（真实截图和视频片段）上，bf16 ≥ 0.9993，fp32 ≥ 0.99997。

## 多快

[`evals/bench.py`](evals/bench.py)，公开的合成输入，5 次取中位数，M3 Max（36 GB），MLX 0.32.5：

| 权重 | 下载大小 | 一条查询 | 一张 1280 px 截图 | 一个 10 秒视频片段 | 峰值内存 |
| --- | ---: | ---: | ---: | ---: | ---: |
| bf16 | 1.59 GB | 15 ms | 0.34 s | 0.27 s | 2.45 GB |
| 8-bit | 1.15 GB | 10 ms | 0.33 s | 0.27 s | 2.12 GB |
| 4-bit | 0.92 GB | 10 ms | 0.34 s | 0.26 s | 1.95 GB |

视频片段这一列只算模型；用 ffmpeg 解出 10 帧另外约 0.3 秒。自己加载层的话记得 `.eval()`：训练模式下 mlx-lm 的
gated-delta 层会退回逐 token 循环，长输入慢大约 5 倍。

## 选哪份权重

| 版本 | Hugging Face | 什么时候用 |
| --- | --- | --- |
| bf16（默认） | `Oulasong/WeMM-Embedding-Omni-0.9B-MLX` | 要和官方一样的质量 |
| 8-bit | `Oulasong/WeMM-Embedding-Omni-0.9B-MLX-8bit` | 想下载小一些（−28%）、内存少 0.3 GB，检索效果不变 |
| 4-bit | `Oulasong/WeMM-Embedding-Omni-0.9B-MLX-4bit` | 最在意空间；我们测下来检索没掉，但向量和 bf16 有差别（余弦约 0.97），同一个索引里不要和别的版本混用 |

三份都去掉了本移植不跑的音频塔（Whisper + Q-Former，1.08 亿参数），张量按 MLX 的名字存。`wemm-mlx convert` 可以从腾讯
原始权重重新生成任意一份；加载器也能直接读腾讯原始权重（`--model tencent/WeMM-Embedding-Omni-0.9B`）。量化只作用于语言
模型的线性层，视觉塔和词嵌入表保持 bf16。一个索引只用一份权重：索引会记住是哪个模型建的。

## 代价和限制

- **不处理声音。** 视频里的语音、音乐和声音都不用，视频只按画面搜（见上面"说的"那一列）。官方的音频塔没有移植。
- **长视频建索引要时间。** 每 10 秒约 0.6 秒（含解码），一小时视频大约 4 分钟，只建一次。
- **只有 0.9B。** 更大的 WeMM-Embedding-Omni（3B 到 35B）在 MMEB-v3 上分数更高（0.9B 是 58.1，最大的 65.4），没有移植。
- **只支持 Apple silicon。** MLX 不能在 Intel Mac、Linux、Windows 上跑；那些平台用腾讯的官方代码。
- **视频帧用固定预算**：每秒一帧，每两帧 200 个合并后的 token。官方的视频采样和它的音视频解码器绑在一起；同样的帧输入下，
  本移植和官方一致（见对齐表）。

## 常见问题

**收费吗？** 不收费，Apache-2.0，和模型一样。不需要账号和密钥。

**会上传什么吗？** 只有第一次从 Hugging Face 下载权重。建索引和搜索都在本地，文件只读，不移动不修改。

**和聚焦搜索、照片 app 的搜索有什么不同？** 它们匹配文字和预设的标签。这里是拿你的一句话和每张图的画面比，所以
"那条曲线往上走的仪表盘"能找到一张既没有"曲线"也没有"仪表盘"字样的截图。

**和 CLIP 类图片搜索有什么不同？** WeMM-Embedding-Omni 除了照片，也针对文档图片和视频训练（按腾讯模型卡，MMEB-v3 文档图片
任务 78.5、视频任务 66.5），一个模型同时管文字、图片和视频。本仓库没有和 CLIP 模型做过对比测试。

**向量能放进自己的数据库吗？** 能：`wemm-mlx embed --out vecs.npy`，或者在 Python 里 `model.embed(...)`。1024 维单位向量；
`dimension=64…512` 得到更短的 Matryoshka 向量。

**怎么卸载？** `pip uninstall wemm-embedding-mlx`，再删掉 `~/.cache/wemm-mlx`（索引）和 `~/.cache/huggingface` 里的模型。想把这些都放在一个文件夹里，第一次运行前设好 `WEMM_MLX_HOME`（索引）和 `WEMM_MLX_MODELS`（下载的权重）。

## 从源码构建

```bash
git clone https://github.com/realAllenSong/wemm-embedding-mlx && cd wemm-embedding-mlx
uv venv && uv pip install -e ".[dev]"
.venv/bin/python -m pytest -q tests/test_unit.py
WEMM_MODEL=$(wemm-mlx download) .venv/bin/python -m pytest -q tests    # 和官方对齐（需要权重）
```

## 许可证

Apache-2.0，和模型一样：可以用、可以改、可以商用。再分发代码或转换后的权重时，保留 [LICENSE](LICENSE) 和
[NOTICE](NOTICE)，并说明你改了什么。

## 致谢

- 腾讯微信视觉团队的 [WeMM-Embedding-Omni](https://github.com/Tencent/WeMM-Embedding)（Apache-2.0），基于
  Qwen3.5-0.8B（阿里云，Apache-2.0）。
- Qwen3-VL 视觉塔来自 Prince Canuma 的 [mlx-vlm](https://github.com/Blaizzy/mlx-vlm)（MIT），Qwen3.5 的层来自
  [mlx-lm](https://github.com/ml-explore/mlx-lm)（MIT，Apple）。

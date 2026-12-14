"""Make the three upload-ready Hugging Face folders from converted weights and the committed eval results.

    python tools/hf/build.py SRC_CHECKPOINT OUT_ROOT     # writes OUT_ROOT/{bf16,8bit,4bit}: weights, config, tokenizer,
                                                         # LICENSE (Tencent's), NOTICE, README.md (model card)
Nothing is uploaded; the upload commands are in tools/hf/UPLOAD.md.
"""
import json, shutil, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from wemm_mlx.convert import convert  # noqa: E402
from wemm_mlx.hub import VARIANTS  # noqa: E402

HERE = Path(__file__).parent
REPO = HERE.parents[1]
R = REPO / "evals" / "results"


def pct(m, lo, hi):
    return f"{m:.1f}% [{lo:.1f}, {hi:.1f}]"


def main(src, out_root):
    parity = json.loads((R / "parity.json").read_text())
    retr = json.loads((R / "retrieval.json").read_text())["summary"]
    speed = json.loads((R / "speed.json").read_text())["runs"]
    tpl = (HERE / "MODEL_CARD.md").read_text()
    for name, bits in (("bf16", None), ("8bit", 8), ("4bit", 4)):
        out = Path(out_root) / name
        if not (out / "model.safetensors").exists():
            convert(src, out, bits=bits)
        repo = VARIANTS[name]
        sp = speed[name]
        card = tpl.format(
            relation="base_model_relation: quantized\n" if bits else "",
            title_suffix=f" ({bits}-bit)" if bits else "",
            variant_line={None: "bf16, numerically identical to Tencent's checkpoint.",
                          8: "8-bit language model: 28% smaller download, 0.3 GB less memory, retrieval within noise of bf16.",
                          4: "4-bit language model: the smallest. Retrieval held up in the tests below, but its vectors differ from bf16 (cos ≈ 0.97): build an index with one variant only."}[bits],
            repo=repo,
            quant_line=f"- The language model's linear layers are quantized to {bits} bits (group size 64); the vision tower and the token embedding table stay bf16." if bits else "- Weights stay bf16; outputs are bit-identical to running the original checkpoint with this port.",
            convert_args=f" --bits {bits}" if bits else "",
            parity_min=f"{min(parity[name]['cos']):.5f}",
            img_r5=pct(*retr[name]["image_r5"]), vid_r3=pct(*retr[name]["video_r3"]),
            speed=f"{sp['query_ms']:.0f} ms a query, {sp['image_1280_s']:.2f} s a 1280 px screenshot, "
                  f"{sp['window_10s_s']:.2f} s a 10 s video window, {sp['peak_gb']:.2f} GB peak",
        )
        (out / "README.md").write_text(card)
        shutil.copy2(REPO / "NOTICE", out / "NOTICE")
        print(out, sorted(p.name for p in out.iterdir()))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

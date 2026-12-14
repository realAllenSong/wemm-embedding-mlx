# Upload plan (not run; the owner decides)

Three model repos under the `Oulasong` account, one folder each, built by
`python tools/hf/build.py <tencent checkpoint> <out>` (weights + config + tokenizer + Tencent's LICENSE + NOTICE +
model card). Check each folder's README.md first.

```bash
hf auth whoami                                                     # must print Oulasong
hf repos create Oulasong/WeMM-Embedding-Omni-0.9B-MLX       --type model --private
hf repos create Oulasong/WeMM-Embedding-Omni-0.9B-MLX-8bit  --type model --private
hf repos create Oulasong/WeMM-Embedding-Omni-0.9B-MLX-4bit  --type model --private
hf upload Oulasong/WeMM-Embedding-Omni-0.9B-MLX       <out>/bf16 . --commit-message "WeMM-Embedding-Omni-0.9B for MLX (bf16)"
hf upload Oulasong/WeMM-Embedding-Omni-0.9B-MLX-8bit  <out>/8bit . --commit-message "WeMM-Embedding-Omni-0.9B for MLX (8-bit)"
hf upload Oulasong/WeMM-Embedding-Omni-0.9B-MLX-4bit  <out>/4bit . --commit-message "WeMM-Embedding-Omni-0.9B for MLX (4-bit)"
# after a look at the private pages:
hf repos settings Oulasong/WeMM-Embedding-Omni-0.9B-MLX --public   # and the two others
```

Then from a clean shell: `WEMM_MLX_HOME=$(mktemp -d) HF_HOME=$(mktemp -d) wemm-mlx find "x" --in assets/demo`
must download the bf16 repo and work; `--model 8bit` and `--model 4bit` likewise.

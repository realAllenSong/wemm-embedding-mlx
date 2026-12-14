# Contributing

```bash
git clone https://github.com/realAllenSong/wemm-embedding-mlx && cd wemm-embedding-mlx
uv venv && uv pip install -e ".[dev]"
.venv/bin/python -m pytest -q tests/test_unit.py                       # no model needed
WEMM_MODEL=/path/to/WeMM-Embedding-Omni-0.9B .venv/bin/python -m pytest -q tests   # + parity with upstream
```

- Open an issue first for anything larger than a fix.
- Every change to `model.py`, `vision.py` or `preprocess.py` must keep `tests/test_parity.py` green, in bf16 and fp32.
- Speed or accuracy claims need the numbers: rerun `evals/bench.py` and commit the JSON it writes.
- Contributions are accepted under Apache-2.0 (see LICENSE and NOTICE).

Questions: open an issue or write to song@entropinia.com.

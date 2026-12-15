# Contributing

```bash
git clone https://github.com/realAllenSong/wemm-embedding-mlx && cd wemm-embedding-mlx
uv venv && uv pip install -e ".[dev]"
.venv/bin/python -m pytest -q tests/test_unit.py                       # no model needed
WEMM_MODEL=/path/to/WeMM-Embedding-Omni-0.9B .venv/bin/python -m pytest -q tests   # + parity with upstream
```

- Open an issue first for anything larger than a fix.
- Every change to `model.py`, `vision.py`, `whisper.py`, `media.py` or `preprocess.py` must keep `tests/test_parity.py`
  green, in bf16 and fp32.
- Speed or accuracy claims need the numbers: rerun `evals/bench.py` and commit the JSON it writes.
- Test media must be synthetic or your own, with no recordings of people who have not agreed to it.

## License and contributor agreement

wemm-embedding-mlx is offered under the [GNU AGPL v3](LICENSE) (with the attribution terms in [NOTICE](NOTICE)) and,
separately, under commercial licences. So that both stay possible, every contributor signs the
[Contributor License Agreement](CLA.md) once: you assign the copyright in your contributions to the project's owner
(or, where that is not possible, grant a licence that allows relicensing), and confirm the work is yours to give. When
you open your first pull request, a bot asks you to sign by posting a comment; a pull request cannot be merged before
that.

Your contribution is released to everyone under the AGPL v3. The model weights are not part of this project and keep
Tencent's Apache-2.0 licence.

Questions: open an issue or write to song@entropinia.com.

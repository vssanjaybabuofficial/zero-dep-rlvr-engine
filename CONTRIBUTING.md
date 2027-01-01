# Contributing

## Branches

- `main`: released, reviewed code only. Never commit to it directly.
- `develop`: integration branch. Open pull requests against `develop`.
- Feature branches: `feat/<topic>`, `fix/<topic>`, `docs/<topic>`, branched from `develop`.

## Ground rules

1. **Runtime dependencies stay at `torch` only** (`triton` optional). Test-only dependencies such as `pytest` and `transformers` go in extras or are skipped with `importorskip`.
2. **Every Triton kernel has a PyTorch reference** in `zengine/kernels/reference.py` and a parity test in `tests/test_triton_kernels.py`.
3. **Every engine optimization keeps greedy outputs unchanged**: compare against the dense forward path, as `tests/test_engine.py` does.
4. Verifiers must be deterministic for a given completion and example.

## Development

```bash
pip install -e ".[dev]"
pytest -q                       # CPU suite (~10s)
pytest -q -m cuda               # Triton kernels, on a CUDA machine
pip install transformers && pytest -q tests/test_hf_parity.py
```

## Commit messages

Use conventional-commit subjects (`feat(scope): ...`, `fix(scope): ...`) followed by `Added:` / `Modified:` / `Deleted:` sections that describe the behavior change.

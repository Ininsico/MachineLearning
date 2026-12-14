# Language - Experimental Transformer Research Scripts

Two standalone research prototypes exploring transformer architectures and
training infrastructure. They are experiment scripts, not a packaged library:
there is no shared module, no pinned environment, and no test suite. The code
is kept for reference and further experimentation.

## Files

| Script | Focus |
|---|---|
| `Build/Understanding.py` | Context-aware/differential attention transformer: custom attention and feed-forward blocks, a differential context encoder/decoder, context memory, custom loss, chat dataset, TPU checkpoint/training wrappers, and an inference server scaffold. |
| `Build/test2.py` | Integrated experimental architecture: gradient checkpointing, progressive layer management, chunked memory-mapped datasets, dynamic memory/session tracking, symbolic manipulation, causal/Bayesian reasoning components, meta-learning and program-synthesis modules, a fused transformer stack, and a distributed training manager. |

Both scripts define `main()` and are driven by their bottom-of-file
`if __name__ == "__main__"` block. They are research sketches: many components
are wired together to explore an idea rather than validated end-to-end models.

## Requirements

The scripts import:

- `torch`, `numpy`
- `wandb` (`Understanding.py`; used for experiment logging)
- optionally TPU libraries on the paths guarded by availability checks

Install what you need, for example:

```bash
pip install -r requirements.txt
```

The requirements file lists `torch`, `numpy`, and `wandb`; check the imports at
the top of each script before running.

## Running

```bash
cd Language
python Build/Understanding.py
python Build/test2.py
```

Both scripts contain hard-coded checkpoint/output paths and dataset assumptions.
Expect to edit the configuration constants at the top of `main()` or the module
before a run. No datasets or checkpoints are committed.

## Warnings

- These are experimental prototypes. They are not maintained as a library and
  no API is guaranteed.
- Some modules reference optional infrastructure (TPU, distributed launch,
  external datasets) that is not available in this repository.
- The scripts were previously hidden by the repository's generic `build/`
  ignore rule. An explicit `.gitignore` exception now keeps them tracked.
- No automated tests. Any serious use should start by isolating the specific
  component you need rather than running the full script.

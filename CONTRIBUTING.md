# Contributing to Glypton-Dendron

Contributions that strengthen scientific rigor, formal verification, or reproducible benchmarking are welcome.

## Standards
1. **Zero Hidden Crutches:** Any new learning rule or continual-learning algorithm must respect the declared biological/computational contract (no global backpropagation, no $W^\top$ weight transport, no task IDs, no raw-sample replay unless explicitly labeled as a comparator baseline).
2. **Formal Verification Hygiene:** New Lean 4 modules must compile cleanly on bare Lean 4.36.0 (0 Mathlib, 0 `sorryAx`, 0 `native_decide`, 0 warnings) and include falsified negative controls (`NegControl_*.lean`) that are verified to fail compilation.
3. **Deterministic Reproducibility:** All benchmark claims must emit raw JSON logs under `results/` and regenerate figures deterministically via `python paper/generate_figures.py`.
4. **Honest Reporting:** Report negative controls, saturation walls, and compute overheads transparently alongside gains.

## Quick Verification Before Opening a PR
```bash
python scripts/verify_all.py
```

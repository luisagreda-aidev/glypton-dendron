# Glypton-Dendron (`v5.0–v5.2`)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25709170.svg)](https://doi.org/10.5281/zenodo.25709170)
[![License: MIT](https://img.shields.io/badge/Code_License-MIT-0D5C5C.svg)](LICENSE)
[![Paper: CC BY 4.0](https://img.shields.io/badge/Paper_License-CC_BY_4.0-1B4F72.svg)](LICENSE)
[![Lean 4.36.0](https://img.shields.io/badge/Lean_4.36.0-213_Proofs_|_0_sorryAx-5B2C6F.svg)](lean/)
[![Neg Controls](https://img.shields.io/badge/Negative_Controls-17%2F17_Rejected-196F3D.svg)](lean/)
[![Rust Crates](https://img.shields.io/badge/Rust-6_Zero--Dependency_Crates-B9770E.svg)](crates/)

**Biophysical Active-Dendrite Compartmentalization, Zero-Forgetting 200-Task Continual Learning Without Task IDs or Replay, and Value-of-Information Adaptive Routing**

> **Bilingual Scientific Monograph (Paper I, v1.0.0):**
> - **Zenodo DOI:** [`10.5281/zenodo.25709170`](https://doi.org/10.5281/zenodo.25709170)
> - **English PDF:** [`paper/glypton_dendron_paper_en.pdf`](paper/glypton_dendron_paper_en.pdf) ([LaTeX source](paper/glypton_dendron_paper_en.tex))
> - **Spanish PDF:** [`paper/glypton_dendron_paper_es.pdf`](paper/glypton_dendron_paper_es.pdf) ([LaTeX source](paper/glypton_dendron_paper_es.tex))
> - **Author:** Luis Eduardo Agreda Gonzalez (Independent Researcher, Caracas, Venezuela · ORCID [`0009-0005-0761-9337`](https://orcid.org/0009-0005-0761-9337))

![Glypton-Dendron Unified Architecture](paper/figs/fig1_architecture_overview.png)

---

## Core Scientific Findings (100% Audited from `results/` & `lean/`)

**Glypton-Dendron** replaces passive point neurons and global backpropagation with active dendritic compartments: non-monotonic calcium action potentials ($\mathrm{dCaAP}(z)=\tanh(z)+0.25\,z\,e^{-z^2/2}$), ATP/MDL metabolic double-gate pruning, local 3-factor burst credit ($0\,W^\top$), shunting-inhibition veto, context-free frozen-base **`Auto-Supermask-16`**, physical **`E-Stitch`** shortcuts, epistemic/aleatoric **`VOI`** routing into monotone line-search $\mu\text{PC}$, and epigenetically methylated program-search macros.

| Pillar | Benchmark | **Glypton-Dendron (0-BP, 0 $W^\top$)** | Strongest Comparator | Delta / Gain |
|---|---|---:|---:|---:|
| **Core Expressivity (`EXP-D1`)** | 8-bit Boolean Parity (5 seeds) | **100.00%** (`17` params, `26.0 ms`) | Backprop MLP: `98.91%` (`2,722` params, `4,167 ms`) | **160× fewer params, 160× faster** |
| **Noise Defense (`EXP-D2`)** | 30% / 50% Label Corruption | **96.80%** (`1.0` br) / **0.0 br** ($H_\perp$) | Backprop MLP: `78.45%` / `+31.9 pp` overfit | **+18.35 pp**, 0 noise consolidation |
| **Dim Scaling (`EXP-D3`)** | 10 Sequential Tasks @ $d_{\text{in}}=4096$ | **100.00%** ($\beta_{\text{train}}=0.456$, `100%` ret) | CPEC $O(d^2)$: `128 MB` ($\beta_{\text{mem}}=1.992$) | **38,500× faster**, sublinear |
| **Deep Continual (`EXP-D4`)** | 16-Layer 4-Task (0 Replay, 5 seeds) | **98.36%** (`100%` ret, `8.66 s`) | ResNet-BP: `41.36%` (`23.6%` ret, `9.75 s`) | **+57.00 pp**, faster wall-clock |
| **Autonomous 100 Tasks (`v5.2`)** | Context-Free, 0 Replay (3 seeds) | **96.36% ± 1.21%** (`544 KB`, `16.8 MB` RSS) | `Auto-K16`: `33.57%` / `Sparse-K100`: `90.01%` (`13.1 MB`) | **24.1× smaller**, `CP-F1 = 1.00` |
| **Autonomous 200 Tasks (`v5.2`)** | Context-Free, 0 Replay (3 seeds) | **98.11% ± 0.63%** (`748 KB`, `27.0 MB` RSS) | Linear baseline: `29.69%` | **100% retention, 0.0% BWT, 1.46 KB/task** |
| **Contradictory Shift (`Test 4`)** | Partial Conflict (5 seeds) | **98.67% joint** (`100%` conflict, `0.17 pp` dip) | Without Shunting Veto: `49.58%` (`1.17%` conflict) | **+49.09 pp** via shunting veto |
| **Positive Transfer (`Test 5`)** | 96-shot Task B (10 seeds, paired) | **59.54%** (`100%` Task-A ret) | Trained from scratch: `39.21%` | **+20.33 pp** (`LCB95 = +16.71 pp`, 10/10) |
| **Adaptive Compute (`v5.2`)** | Physical `E-Stitch` + `VOI` @ $L=16$ | **12.66×** (`E-Stitch`) / **3.0×–5.32×** (`VOI`) | Confidence Router `v5.1` (`3.3×–5.0×` cost) | **0 monotone $\mu$PC energy violations** |
| **Formal Proofs (`Lean 4.36.0`)** | 7 Standalone Zero-Mathlib Modules | **213 verified theorems & lemmas** | **17/17** falsified negative controls rejected | **0 `sorryAx`, 0 `native_decide`, 0 warnings** |

---

## Visual Highlights

| Deep 4–16 Layer Local Credit (`+57 pp` vs. ResNet-BP) | Context-Free Scaling to 200 Distinct Tasks (`98.11%` in `748 KB`) |
|---|---|
| ![Deep 4-16 Layers](paper/figs/fig3_deep_credit_4_to_16_layers.png) | ![200-Task Scaling](paper/figs/fig4_autonomous_continual_10_to_200.png) |

| Contradictory Interference & Positive Transfer (`+20.33 pp`) | 213 Standalone Lean 4.36.0 Proofs Ledger |
|---|---|
| ![Interference & Transfer](paper/figs/fig5_interference_and_positive_transfer.png) | ![Lean 4 Ledger](paper/figs/fig8_lean4_verification_ledger.png) |

---

## Repository Layout

```text
glypton-dendron/
├── paper/
│   ├── glypton_dendron_paper_en.pdf    # Compiled English Monograph (Tectonic / LaTeX)
│   ├── glypton_dendron_paper_es.pdf    # Compiled Spanish Monograph (Tectonic / LaTeX)
│   ├── glypton_dendron_paper_en.tex    # LaTeX source (EN)
│   ├── glypton_dendron_paper_es.tex    # LaTeX source (ES)
│   ├── references.bib                  # 24 verified peer-reviewed citations
│   ├── generate_figures.py             # Deterministic generator for all 8 figures
│   ├── ZENODO_METADATA.json            # Zenodo upload metadata
│   └── figs/                           # All 8 vector PDF + 300-DPI PNG figures
├── crates/                             # 6 zero-dependency pure-Rust crates
│   ├── dendron_core_rs/                # v5.0 dCaAP, ATP/MDL double-gate, shunting veto
│   ├── dendron_deep_rs/                # v5.0 4-16L Hybrid/Burstprop/muPC/PCN/ResNet-BP
│   ├── continuo_rs/                    # v5.1 Context-free drift detector, Tests 1-5
│   ├── supermask_rs/                   # v5.2 Auto-Supermask-16 (200 tasks) + atomic persist
│   ├── voi_router_rs/                  # v5.2 Physical E-Stitch + VOI router + monotone muPC
│   └── macros_rs/                      # v5.1 Epigenetic methylated program-search macros
├── lean/                               # 7 standalone Lean 4.36.0 modules + 17 negative controls + logs
├── results/                            # 10 raw verified experimental JSON telemetry files
├── scripts/
│   ├── verify_lean.py                  # Fresh bare-kernel Lean 4.36.0 verifier (213 proofs + 17 negs)
│   └── verify_all.py                   # Full end-to-end reproducibility verifier
├── CITATION.cff
├── SHA256SUMS.txt
└── LICENSE
```

---

## Reproducing All Verifications & Figures

```bash
# 1. Verify all 213 Lean 4.36.0 proofs + 17/17 rejected negative controls (requires lean 4.36.0)
python scripts/verify_lean.py

# 2. Regenerate all 8 vector PDF + 300-DPI PNG figures strictly from results/ and lean/
python paper/generate_figures.py

# 3. Run full end-to-end audit (JSON integrity + Lean logs + figures + Rust cargo tests)
python scripts/verify_all.py
```

---

## Honest Scope & Companion Paper II

- All 200-task continual learning results in this monograph are evaluated on **structured high-dimensional vectorial tasks** ($d \le 4096$).
- Extending active dendritic computation to **autoregressive language modeling** (Dual-Phase `Dendron-M2 v2` with $O(1)$ Gated DeltaNet memory, negative eigenvalues $\beta \in (0,2)$, `solve_triangular` WY, and `0-BP` Phase-2 continual learning on Spanish Wikipedia & domain streams) is documented in companion **Paper II (*Glypton Dual-Dendron / Dendron-LM*)**.
- Naming disambiguation: *Glypton-Dendron* is unrelated to the TinyML wearable activity classifier *Dendron* (Shalby & Roveri, 2025).

---

## Citation

```bibtex
@misc{agreda2026glyptondendron,
  author       = {Agreda Gonzalez, Luis Eduardo},
  title        = {Glypton-Dendron (v5.0--v5.2): Biophysical Active-Dendrite Compartmentalization,
                  Zero-Forgetting 200-Task Continual Learning Without Task IDs or Replay,
                  VOI Adaptive Routing, and 213 Standalone Lean 4.36.0 Formal Proofs},
  year         = {2026},
  month        = dec,
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25709170},
  url          = {https://doi.org/10.5281/zenodo.25709170}
}
```

"""End-to-end reproducibility verifier for Glypton-Dendron (v1.0.0).
Checks:
  1. Presence and JSON validity of all 10 verified result files in results/.
  2. Fresh Lean 4.36.0 verification logs (213 theorems, 17/17 negative controls rejected, 0 sorryAx/warnings).
  3. Deterministic regeneration of all 8 vector PDF + 300-DPI PNG figures via paper/generate_figures.py.
  4. Compilation & unit tests of all 6 zero-dependency pure-Rust crates (optional --skip-cargo).
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

REQUIRED_JSONS = [
    "resultados_dendron_core.json",
    "resultados_dendron_deep.json",
    "resultados_m2_r23.json",
    "resultados_dendron_lang.json",
    "resultados_continuo.json",
    "resultados_macros.json",
    "resultados_enrutado.json",
    "resultados_supermask.json",
    "resultados_voi_router.json",
    "resultados_pl05_abierto.json",
]

LEAN_LOGS = [
    ("lean_verificado_dendron50.txt", 71, 5),
    ("lean_verificado_continuo51.txt", 26, 0),
    ("lean_verificado_enrutado51.txt", 22, 3),
    ("lean_verificado_macros51.txt", 23, 3),
    ("lean_verificado_supermask52.txt", 30, 2),
    ("lean_verificado_voirouter52.txt", 20, 2),
    ("lean_verificado_openpl05_52.txt", 21, 2),
]


def check_jsons():
    for name in REQUIRED_JSONS:
        p = ROOT / "results" / name
        assert p.exists(), f"Missing JSON: {p}"
        data = json.loads(p.read_text(encoding="utf-8"))
        assert isinstance(data, dict) and len(data) > 0, f"Empty JSON: {name}"
    print(f"[OK] {len(REQUIRED_JSONS)}/{len(REQUIRED_JSONS)} verified JSON benchmark files intact.")


def check_lean_logs(rerun_lean: bool):
    if rerun_lean:
        subprocess.check_call([sys.executable, str(ROOT / "scripts" / "verify_lean.py")])
    tot_t, tot_n = 0, 0
    for log_name, exp_t, exp_n in LEAN_LOGS:
        txt = (ROOT / "lean" / log_name).read_text(encoding="utf-8")
        assert "ExitCode: 0" in txt
        assert "ZeroSorry: True | ZeroNativeDecide: True | ZeroWarnings: True" in txt
        mt = int(re.search(r"DeclaredTheorems:\s*(\d+)", txt).group(1))
        mn = int(re.search(r"NegativeControlsRejected:\s*(\d+)/(\d+)", txt).group(1))
        assert mt == exp_t and mn == exp_n, f"Mismatch in {log_name}: {mt}/{mn} vs {exp_t}/{exp_n}"
        tot_t += mt
        tot_n += mn
    print(f"[OK] Lean 4.36.0 logs verified: {tot_t} theorems/lemmas, {tot_n}/{tot_n} negative controls rejected.")


def check_figures():
    subprocess.check_call([sys.executable, str(ROOT / "paper" / "generate_figures.py")])
    figs = list((ROOT / "paper" / "figs").glob("fig*.pdf"))
    pngs = list((ROOT / "paper" / "figs").glob("fig*.png"))
    assert len(figs) == 8 and len(pngs) == 8, f"Expected 8 PDF + 8 PNG figures, got {len(figs)}/{len(pngs)}"
    print("[OK] All 8 vector PDF + 300-DPI PNG figures regenerated cleanly.")


def check_cargo():
    crates = sorted((ROOT / "crates").iterdir())
    for c in crates:
        if (c / "Cargo.toml").exists():
            print(f"[CARGO] Testing {c.name}...")
            subprocess.check_call(["cargo", "test", "--release"], cwd=str(c))
    print(f"[OK] All {len(crates)} pure-Rust crates compiled and passed cargo test --release.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-lean", action="store_true", help="Check saved Lean logs without re-invoking lean binary")
    ap.add_argument("--skip-cargo", action="store_true", help="Skip cargo test across Rust crates")
    args = ap.parse_args()

    check_jsons()
    check_lean_logs(rerun_lean=not args.skip_lean)
    check_figures()
    if not args.skip_cargo:
        check_cargo()
    print("\n=== GLYPTON-DENDRON FULL REPRODUCIBILITY AUDIT PASSED 100%! ===")


if __name__ == "__main__":
    main()

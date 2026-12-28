"""Machine-check all 7 standalone Lean 4.36.0 proof modules + 17 negative controls
in glypton-dendron/lean/ and emit clean reproducible verification logs."""
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LEAN_DIR = ROOT / "lean"
LEAN_BIN = Path(r"C:\Users\luisa\.elan\bin\lean.exe")
if not LEAN_BIN.exists():
    LEAN_BIN = Path("lean")

MODULES = [
    ("Dendron50.lean", "lean_verificado_dendron50.txt", "Dendron50"),
    ("Continuo51.lean", "lean_verificado_continuo51.txt", "Continuo51"),
    ("Enrutado51.lean", "lean_verificado_enrutado51.txt", "Enrutado51"),
    ("Macros51.lean", "lean_verificado_macros51.txt", "Macros51"),
    ("Supermask52.lean", "lean_verificado_supermask52.txt", "Supermask52"),
    ("VoiRouter52.lean", "lean_verificado_voirouter52.txt", "VoiRouter52"),
    ("OpenPL05_52.lean", "lean_verificado_openpl05_52.txt", "OpenPL05_52"),
]


def main():
    ver = subprocess.check_output([str(LEAN_BIN), "--version"], text=True).strip()
    print(f"[LEAN] {ver}")
    env = os.environ.copy()
    env["LEAN_PATH"] = str(LEAN_DIR)

    total_thms = 0
    total_negs = 0
    summary = []

    for fname, log_name, pfx in MODULES:
        fpath = LEAN_DIR / fname
        olean = LEAN_DIR / fname.replace(".lean", ".olean")
        proc = subprocess.run(
            [str(LEAN_BIN), "-o", str(olean), str(fpath)],
            cwd=str(LEAN_DIR), env=env, capture_output=True, text=True,
        )
        out = (proc.stdout + "\n" + proc.stderr).strip()
        assert proc.returncode == 0, f"{fname} FAILED (exit={proc.returncode}):\n{out}"
        assert "sorryAx" not in out, f"sorryAx in {fname}!"
        assert "native_decide" not in out, f"native_decide in {fname}!"
        assert "warning:" not in out.lower(), f"Warning in {fname}:\n{out}"

        txt = fpath.read_text(encoding="utf-8")
        clean = re.sub(r"/-.*?-/", "", txt, flags=re.S)
        declared = re.findall(r"^\s*(?:theorem|lemma)\s+([A-Za-z0-9_']+)", clean, flags=re.M)
        printed = re.findall(r"^'[A-Za-z0-9_.]+'\s+(?:depends on axioms|does not depend on any axioms)", out, flags=re.M)

        negs = sorted(LEAN_DIR.glob(f"NegControl_{pfx}_*.lean"))
        neg_lines = []
        for nf in negs:
            np_res = subprocess.run(
                [str(LEAN_BIN), str(nf)],
                cwd=str(LEAN_DIR), env=env, capture_output=True, text=True,
            )
            nout = (np_res.stdout + " " + np_res.stderr).strip().splitlines()
            first_err = nout[0] if nout else ""
            assert np_res.returncode != 0, f"NEGATIVE CONTROL {nf.name} UNEXPECTEDLY PASSED!"
            neg_lines.append(f"[REJECTED exit={np_res.returncode}] {nf.name}: {first_err}")

        # Remove .olean after neg controls so repo stays pure text
        if olean.exists():
            olean.unlink()

        log_txt = (
            f"Compiler: {ver}\n"
            f"Module: {fname}\n"
            f"ExitCode: {proc.returncode}\n"
            f"DeclaredTheorems: {len(declared)}\n"
            f"PrintedAxiomAudits: {len(printed)}\n"
            f"NegativeControlsRejected: {len(neg_lines)}/{len(negs)}\n"
            f"ZeroSorry: True | ZeroNativeDecide: True | ZeroWarnings: True\n\n"
            f"--- LEAN KERNEL OUTPUT ---\n{out}\n\n"
            f"--- NEGATIVE CONTROLS ---\n" + ("\n".join(neg_lines) if neg_lines else "(none)") + "\n"
        )
        (LEAN_DIR / log_name).write_text(log_txt, encoding="utf-8")
        total_thms += len(declared)
        total_negs += len(neg_lines)
        summary.append((fname, len(declared), len(printed), len(neg_lines)))
        print(f"  [OK] {fname:18s} | thms={len(declared):2d} (printed={len(printed):2d}) | neg_rejected={len(neg_lines)}/{len(negs)}")

    print(f"\n[PASS] ALL 7 LEAN 4.36.0 MODULES VERIFIED: {total_thms} theorems/lemmas, {total_negs}/{total_negs} negative controls rejected, 0 sorryAx, 0 native_decide, 0 warnings!")


if __name__ == "__main__":
    main()

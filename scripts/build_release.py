"""Clean target/ artifacts, run secret scanner, generate SHA256SUMS.txt, and package
Glypton-Dendron-1.0.0-Zenodo-Release.zip cleanly for Zenodo archival."""
import hashlib
import re
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ZIP_NAME = "Glypton-Dendron-1.0.0-Zenodo-Release.zip"
PREFIX = "Glypton-Dendron-1.0.0"

SECRET_PATTERNS = [
    re.compile(r"KGAT_[A-Za-z0-9]{16,}"),
    re.compile(r"gho_[A-Za-z0-9]{16,}"),
    re.compile(r"ghp_[A-Za-z0-9]{16,}"),
    re.compile(r"hf_[A-Za-z0-9]{16,}"),
    re.compile(r"AIza[0-9A-Za-z\-_]{30,}"),
]

EXCLUDE_DIRS = {".git", "target", "__pycache__"}
EXCLUDE_FILES = {ZIP_NAME, "SHA256SUMS.txt"}


def iter_release_files():
    out = []
    for p in sorted(ROOT.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(ROOT)
        if any(part in EXCLUDE_DIRS for part in rel.parts):
            continue
        if rel.name in EXCLUDE_FILES or rel.suffix in {".olean", ".pyc", ".aux", ".log", ".out"}:
            continue
        out.append((p, rel))
    return out


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    # 1. Remove any crates/*/target build caches
    for tdir in ROOT.glob("crates/*/target"):
        shutil.rmtree(tdir, ignore_errors=True)
    for pdir in ROOT.rglob("__pycache__"):
        shutil.rmtree(pdir, ignore_errors=True)

    files = iter_release_files()
    # 2. Security secret scan across all text files
    for p, rel in files:
        if p.suffix.lower() in {".pdf", ".png", ".zip"}:
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for pat in SECRET_PATTERNS:
            assert not pat.search(txt), f"SECRET PATTERN DETECTED IN {rel}!"
    print(f"[SECURITY OK] Scanned {len(files)} files — 0 API tokens or credentials found.")

    # 3. Write SHA256SUMS.txt
    lines = [f"{sha256_file(p)}  {rel.as_posix()}" for p, rel in files]
    (ROOT / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[SHA256 OK] Wrote SHA256SUMS.txt ({len(lines)} entries).")

    # 4. Build Zenodo ZIP (including SHA256SUMS.txt)
    zip_path = ROOT / ZIP_NAME
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for p, rel in files:
            zf.write(p, f"{PREFIX}/{rel.as_posix()}")
        zf.write(ROOT / "SHA256SUMS.txt", f"{PREFIX}/SHA256SUMS.txt")
    print(f"[ZIP OK] Created {zip_path} ({zip_path.stat().st_size / 1e6:.2f} MB, {len(files) + 1} files).")


if __name__ == "__main__":
    main()

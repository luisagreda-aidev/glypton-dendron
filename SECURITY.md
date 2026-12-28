# Security Policy

## Scope
Glypton-Dendron (`v1.0.0`) is an offline, zero-dependency scientific research framework written in Rust, Python, and Lean 4. It requires no external network endpoints, credentials, or cloud API keys to compile, verify, or reproduce its benchmarks.

## Reporting a Vulnerability
If you discover a soundness issue in any Lean 4 module, a memory/persistence bug in the Rust atomic storage crates, or a reproducibility discrepancy in the benchmark scripts, please report it via email to **luisagreda.ai@gmail.com** or open a security advisory on GitHub at `https://github.com/luisagreda-aidev/glypton-dendron/security`.

## Artifact Integrity
All published release artifacts are accompanied by cryptographic checksums in `SHA256SUMS.txt`. Always verify checksums before relying on serialized results or release bundles.

#![forbid(unsafe_code)]
//! Glypton 5.2 · Pista 2 (`voi_router_rs`):
//!   - Monotone `μPC` with exact local `f64` backtracking, cached curvatures,
//!     direct `E-Stitch` Warm-Start, and Monotone Early-Stop (`mupc_monotono`)
//!   - Physical `E-Stitch` `16 -> 4` hop inference acceleration (`hybrid_estitch`)
//!   - Label-free Epistemic vs. Aleatoric VoI Router + Hard CPU Quota Controller (`voi_router`)
//! Zero external crates. Zero `unsafe` code.

pub mod hybrid_estitch;
pub mod json_io;
pub mod mupc_monotono;
pub mod rng;
pub mod tasks;
pub mod voi_router;

#![forbid(unsafe_code)]
//! Glypton 5.2 Producción · Pista 1 (`supermask_rs`):
//! `Auto-Supermask-16` — 16 Freezeable Base Modules + Sparse Dendritic Supermasks +
//! Compact Low-Rank Micro-Adapters (`<= 2 KB/task`) + Dual-Channel E-Detector (`H_perp`) +
//! Atomic SHA-256 Disk Persistence.
//!
//! Structural guarantees:
//!   - ZERO external crates (`std` only)
//!   - `#![forbid(unsafe_code)]`
//!   - ZERO Backpropagation
//!   - ZERO `W^T` Weight Transport (strictly separate feedback matrices via Kolen-Pollack + Weight Mirroring)
//!   - ZERO Replay
//!   - ZERO `ctx` / `task_id` (`BlindSample { x, y }`)

pub mod baseline_v51;
pub mod detector;
pub mod json_io;
pub mod persist;
pub mod rng;
pub mod sha256;
pub mod supermask;
pub mod tasks;

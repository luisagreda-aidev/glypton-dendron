//! Glypton 5.1 · Pista 1 (`continuo_rs`): Autonomous Continual Learning WITHOUT `ctx`,
//! ZERO Backpropagation, ZERO W^T Weight Transport, ZERO Replay (`lr = 0.024`).
//!
//! Zero external crates (`std` only).

pub mod detector;
pub mod hybrid_auto;
pub mod json_io;
pub mod resnet_bp;
pub mod rng;
pub mod tasks;

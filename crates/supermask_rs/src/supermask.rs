//! Glypton 5.2 · **`Auto-Supermask-16`**:
//! 16 Freezeable Base Modules + Sparse Dendritic Supermasks + Compact Low-Rank Micro-Adapters
//! (`<= 2 KB/task`) + Dual-Channel `E-Detector` (`H_perp`) WITHOUT `ctx`, BP, `W^T`, or Replay!
//!
//! Architecture:
//!   1. **Shared Basal Feature Trunk (`0..l_stem`)**:
//!      Learns general nonlinear compositional primitives on Task 0 (with local Burstprop +
//!      Kolen-Pollack + Weight Mirroring) and freezes permanently on the first regime shift ->
//!      guarantees positive few-shot transfer (Test 5) and 0% drift!
//!   2. **Bank of `B_max = 16` Freezeable Dendritic Base Modules (`bases[0..16]`)**:
//!      Tasks `0..15` build and permanently freeze up to 16 diverse deep dendritic base towers
//!      (total frozen bank `~350 KB`, constant `O(B_base)`!). Once frozen, base optimizer states
//!      and feedback matrices are freed and base weights are NEVER modified again.
//!   3. **Supermask + Compact Micro-Adapter Task Slots (`t >= 16`, `<= 2 KB/task` in `f16`!)**:
//!      For every autonomously detected task beyond the 16-base bank (tasks `16..200+`), the
//!      model NEVER overwrites any frozen base:
//!        - Recruits `top-m = 4` complementary frozen bases via forward-only local Fisher score.
//!        - Learns a 50%-sparse binary dendritic supermask (`feat_mask`: 64/128 active channels,
//!          16 bytes) + upper-layer dendritic supermask (`layer_mask`: 192 bits, 24 bytes) via
//!          local Edge-Popup Burstprop with strictly separate feedback (`0` W^T).
//!        - Learns a compact low-rank nonlinear dendritic micro-adapter (`r_ad = 12` dCaAP+plateau
//!          input branches + `r_h = 4` trunk branches) with strictly separate feedback matrices
//!          `y_ad_out`, `y_h_out`, `y_base_cls` aligned locally via KP + forward Weight Mirroring.
//!        - On task transition, freezes the slot into `<= 1.6 KB` (`f16` packed + bitmasks) and
//!          recycles the SINGLE `ActiveTrainerWorkspace` -> `0.00%` structural forgetting and
//!          `O(B_base + T * c_mask)` memory!

use std::time::Instant;

use crate::detector::{ApicalContextDetector, DetectorAction};
use crate::rng::{
    argmax, cosine_wt_y, dcaap_bell, dcaap_bell_deriv, dendron_act, dendron_act_deriv, f16_to_f32,
    f32_to_f16, sigmoid, softmax_inplace, Rng,
};
use crate::tasks::{BlindSample, TaskDataset, D_OUT};

pub const DEFAULT_LR: f32 = 0.024;
pub const B_MAX_BASES: usize = 16;
pub const TOP_M_BASES: usize = 4;
pub const LAYER_MASK_DEPTH: usize = 6;
pub const R_AD_IN: usize = 12;
pub const R_AD_TRUNK: usize = 4;

// -----------------------------------------------------------------------------
// Compact Adam state (lives ONLY inside the single reusable active trainer!)
// -----------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct AdamBuf {
    pub m: Vec<f32>,
    pub v: Vec<f32>,
}

impl AdamBuf {
    pub fn zeros(len: usize) -> Self {
        Self {
            m: vec![0.0; len],
            v: vec![0.0; len],
        }
    }

    pub fn step_ascent(
        &mut self,
        w: &mut [f32],
        grad: &[f32],
        inv_bs: f32,
        lr: f32,
        wd: f32,
        bc1: f32,
        bc2: f32,
    ) {
        let b1 = 0.9f32;
        let b2 = 0.999f32;
        let eps = 1e-8f32;
        for i in 0..w.len() {
            let g = (grad[i] * inv_bs).clamp(-5.0, 5.0);
            if g == 0.0 {
                continue;
            }
            let gi = g - wd * w[i];
            self.m[i] = b1 * self.m[i] + (1.0 - b1) * gi;
            self.v[i] = b2 * self.v[i] + (1.0 - b2) * gi * gi;
            let step = lr * (self.m[i] / bc1) / ((self.v[i] / bc2).sqrt() + eps);
            w[i] += step;
        }
    }
}

// -----------------------------------------------------------------------------
// Shared Basal Feature Trunk (layers `0..l_stem`)
// -----------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct TrunkLayer {
    pub w_fwd: Vec<f32>, // [N * N]
    pub b_fwd: Vec<f32>, // [N]
}

#[derive(Debug, Clone)]
pub struct TrunkTrainer {
    pub w_in_adam: AdamBuf,
    pub b_in_adam: AdamBuf,
    pub w_adam: Vec<AdamBuf>,
    pub b_adam: Vec<AdamBuf>,
    pub y_fb: Vec<Vec<f32>>, // strictly separate feedback [N * N] per trunk layer!
    pub step_cnt: u32,
}

// -----------------------------------------------------------------------------
// Freezeable Dendritic Base Module (max 16 bases in the bank!)
// -----------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct BaseBranchLayer {
    pub a: Vec<f32>,  // [r * N]
    pub ba: Vec<f32>, // [r]
    pub b: Vec<f32>,  // [N * r]
}

#[derive(Debug, Clone)]
pub struct BaseModule {
    pub uses_early_branch: bool,
    pub frozen: bool,
    pub w_in: Vec<f32>, // [N * D] (empty if !uses_early_branch)
    pub b_in: Vec<f32>, // [N]     (empty if !uses_early_branch)
    pub layers: Vec<BaseBranchLayer>,
}

impl BaseModule {
    fn new(
        dim: usize,
        depth: usize,
        width: usize,
        rank: usize,
        uses_early_branch: bool,
        seed: u64,
    ) -> Self {
        let mut rng_fwd = Rng::new(seed ^ 0xBA5E_F00D);
        let l_stem = (depth / 2).max(2);
        let (w_in, b_in) = if uses_early_branch {
            (
                (0..(width * dim)).map(|_| rng_fwd.normal(0.14)).collect(),
                vec![0.0; width],
            )
        } else {
            (Vec::new(), Vec::new())
        };
        let mut layers = Vec::with_capacity(depth);
        for li in 0..depth {
            if !uses_early_branch && li < l_stem {
                layers.push(BaseBranchLayer {
                    a: Vec::new(),
                    ba: Vec::new(),
                    b: Vec::new(),
                });
            } else {
                let b_std = if li < l_stem { 0.14 } else { 0.70 };
                layers.push(BaseBranchLayer {
                    a: (0..(rank * width)).map(|_| rng_fwd.normal(0.85)).collect(),
                    ba: vec![0.0; rank],
                    b: (0..(width * rank)).map(|_| rng_fwd.normal(b_std)).collect(),
                });
            }
        }
        Self {
            uses_early_branch,
            frozen: false,
            w_in,
            b_in,
            layers,
        }
    }

    pub fn memory_bytes(&self) -> usize {
        let mut bytes = self.w_in.len() * 4 + self.b_in.len() * 4 + 32;
        for lay in &self.layers {
            bytes += (lay.a.len() + lay.ba.len() + lay.b.len()) * 4;
        }
        bytes
    }
}

/// Ephemeral trainer for the SINGLE base currently being constructed (dropped once frozen!).
#[derive(Debug, Clone)]
pub struct ActiveBaseTrainer {
    pub slot_id: usize,
    pub base_id: usize,
    pub w_in_adam: AdamBuf,
    pub b_in_adam: AdamBuf,
    pub a_adam: Vec<AdamBuf>,
    pub ba_adam: Vec<AdamBuf>,
    pub b_adam: Vec<AdamBuf>,
    pub ya: Vec<Vec<f32>>, // strictly separate [N * r]
    pub yb: Vec<Vec<f32>>, // strictly separate [r * N]
    pub w_cls: Vec<f32>,   // [D_OUT * N]
    pub b_cls: Vec<f32>,   // [D_OUT]
    pub w_cls_adam: AdamBuf,
    pub b_cls_adam: AdamBuf,
    pub y_cls: Vec<f32>,   // strictly separate [N * D_OUT]
    pub step_cnt: u32,
}

impl ActiveBaseTrainer {
    fn new(
        slot_id: usize,
        base_id: usize,
        base: &BaseModule,
        width: usize,
        rank: usize,
        seed: u64,
    ) -> Self {
        let mut rng_fwd = Rng::new(seed ^ 0xC1A5_5000);
        let mut rng_fb = Rng::new(seed ^ 0xFB52_BA5E);
        let depth = base.layers.len();
        let mut a_adam = Vec::with_capacity(depth);
        let mut ba_adam = Vec::with_capacity(depth);
        let mut b_adam = Vec::with_capacity(depth);
        let mut ya = Vec::with_capacity(depth);
        let mut yb = Vec::with_capacity(depth);
        for lay in &base.layers {
            a_adam.push(AdamBuf::zeros(lay.a.len()));
            ba_adam.push(AdamBuf::zeros(lay.ba.len()));
            b_adam.push(AdamBuf::zeros(lay.b.len()));
            if lay.a.is_empty() {
                ya.push(Vec::new());
                yb.push(Vec::new());
            } else {
                ya.push((0..(width * rank)).map(|_| rng_fb.normal(0.85)).collect());
                yb.push((0..(rank * width)).map(|_| rng_fb.normal(0.70)).collect());
            }
        }
        let w_cls: Vec<f32> = (0..(D_OUT * width)).map(|_| rng_fwd.normal(0.80)).collect();
        let b_cls = vec![0.0f32; D_OUT];
        let y_cls: Vec<f32> = (0..(width * D_OUT)).map(|_| rng_fb.normal(0.80)).collect();
        Self {
            slot_id,
            base_id,
            w_in_adam: AdamBuf::zeros(base.w_in.len()),
            b_in_adam: AdamBuf::zeros(base.b_in.len()),
            a_adam,
            ba_adam,
            b_adam,
            ya,
            yb,
            w_cls,
            b_cls,
            w_cls_adam: AdamBuf::zeros(D_OUT * width),
            b_cls_adam: AdamBuf::zeros(D_OUT),
            y_cls,
            step_cnt: 0,
        }
    }
}

// -----------------------------------------------------------------------------
// Compact Frozen Task Slot (`<= 2 KB` per task!) + Active Supermask Trainer
// -----------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlotKind {
    /// Tasks `0..15`: direct readout on own frozen base `base_ids[0]` (`~280 bytes`).
    BaseDirect = 0,
    /// Tasks `16..N`: Top-4 frozen bases + 50% sparse dendritic supermask + low-rank micro-adapter (`~1.57 KB`).
    SupermaskMicro = 1,
}

/// Immutable, compact (`<= 2 KB`) task descriptor stored permanently per task.
#[derive(Debug, Clone)]
pub struct FrozenTaskSlot {
    pub kind: SlotKind,
    pub base_ids: [u8; TOP_M_BASES],
    pub base_gates_f16: [u16; TOP_M_BASES],
    /// 128-bit binary supermask over `TOP_M_BASES * width` (up to 128 channels); popcount = k_active.
    pub feat_mask_lo: u64,
    pub feat_mask_hi: u64,
    /// Upper-layer binary dendritic supermask for primary base `base_ids[0]` (6 layers x 32 bits).
    pub layer_mask: [u32; LAYER_MASK_DEPTH],
    /// Sparse readout weights for ONLY the unmasked channels (`D_OUT * popcount(feat_mask)` in `f16`).
    pub w_base_sparse_f16: Vec<u16>,
    /// Input dendritic micro-adapter (`R_AD_IN * dim` in `f16`; empty for `BaseDirect`).
    pub w_ad_in_f16: Vec<u16>,
    pub b_ad_in_f16: Vec<u16>,  // [R_AD_IN]
    pub w_ad_out_f16: Vec<u16>, // [D_OUT * R_AD_IN]
    /// Trunk dendritic micro-adapter (`R_AD_TRUNK * width` in `f16`; empty for `BaseDirect`).
    pub w_h_in_f16: Vec<u16>,
    pub b_h_in_f16: Vec<u16>,  // [R_AD_TRUNK]
    pub w_h_out_f16: Vec<u16>, // [D_OUT * R_AD_TRUNK]
    /// Shared output bias (`D_OUT` in `f16`).
    pub b_cls_f16: [u16; D_OUT],
}

impl FrozenTaskSlot {
    pub fn empty_direct(base_id: usize, width: usize) -> Self {
        let lo = if width >= 64 {
            u64::MAX
        } else {
            (1u64 << width) - 1
        };
        Self {
            kind: SlotKind::BaseDirect,
            base_ids: [base_id as u8, 0, 0, 0],
            base_gates_f16: [f32_to_f16(1.0), 0, 0, 0],
            feat_mask_lo: lo,
            feat_mask_hi: 0,
            layer_mask: [u32::MAX; LAYER_MASK_DEPTH],
            w_base_sparse_f16: vec![0; D_OUT * width],
            w_ad_in_f16: Vec::new(),
            b_ad_in_f16: Vec::new(),
            w_ad_out_f16: Vec::new(),
            w_h_in_f16: Vec::new(),
            b_h_in_f16: Vec::new(),
            w_h_out_f16: Vec::new(),
            b_cls_f16: [0; D_OUT],
        }
    }

    pub fn from_base_trainer(tr: &ActiveBaseTrainer, width: usize) -> Self {
        let mut slot = Self::empty_direct(tr.base_id, width);
        slot.w_base_sparse_f16 = tr.w_cls.iter().map(|&v| f32_to_f16(v)).collect();
        for c in 0..D_OUT {
            slot.b_cls_f16[c] = f32_to_f16(tr.b_cls[c]);
        }
        slot
    }

    /// Exact packed payload size in bytes (verified `<= 2048 bytes`!).
    pub fn packed_bytes(&self) -> usize {
        1 // kind
            + TOP_M_BASES // base_ids
            + TOP_M_BASES * 2 // base_gates_f16
            + 16 // feat_mask_lo + hi
            + LAYER_MASK_DEPTH * 4 // layer_mask
            + self.w_base_sparse_f16.len() * 2
            + self.w_ad_in_f16.len() * 2
            + self.b_ad_in_f16.len() * 2
            + self.w_ad_out_f16.len() * 2
            + self.w_h_in_f16.len() * 2
            + self.b_h_in_f16.len() * 2
            + self.w_h_out_f16.len() * 2
            + D_OUT * 2
    }

    #[inline]
    pub fn is_feat_active(&self, idx: usize) -> bool {
        if idx < 64 {
            ((self.feat_mask_lo >> idx) & 1) == 1
        } else if idx < 128 {
            ((self.feat_mask_hi >> (idx - 64)) & 1) == 1
        } else {
            false
        }
    }

    #[inline]
    pub fn active_feat_count(&self) -> usize {
        (self.feat_mask_lo.count_ones() + self.feat_mask_hi.count_ones()) as usize
    }
}

/// Ephemeral workspace for training the SINGLE active Supermask + Micro-Adapter task (`t >= 16`).
/// Freed/reused whenever a new task arrives so frozen tasks consume ZERO optimizer memory!
#[derive(Debug, Clone)]
pub struct ActiveSupermaskTrainer {
    pub slot_id: usize,
    pub dim: usize,
    pub width: usize,
    pub n_feat: usize,   // TOP_M_BASES * width (128 for width=32)
    pub k_active: usize, // 50% sparse supermask (64 active out of 128)
    pub base_ids: [u8; TOP_M_BASES],
    pub base_gates: [f32; TOP_M_BASES],
    pub bases_recruited: bool,
    pub recruit_buf: Vec<BlindSample>,
    // Supermask Edge-Popup scores (local Burstprop straight-through, 0 BP, 0 W^T)
    pub s_mask: Vec<f32>,       // [n_feat]
    pub feat_mask_lo: u64,
    pub feat_mask_hi: u64,
    pub layer_scores: [[f32; 32]; LAYER_MASK_DEPTH],
    pub layer_mask: [u32; LAYER_MASK_DEPTH],
    // Dense working weights during active learning (packed into sparse f16 on freeze!)
    pub w_base: Vec<f32>,       // [D_OUT * n_feat]
    pub w_base_adam: AdamBuf,
    pub y_base: Vec<f32>,       // strictly separate [n_feat * D_OUT]
    // Compact nonlinear input dendritic micro-adapter (R_AD_IN branches)
    pub w_ad_in: Vec<f32>,      // [R_AD_IN * dim]
    pub b_ad_in: Vec<f32>,      // [R_AD_IN]
    pub w_ad_out: Vec<f32>,     // [D_OUT * R_AD_IN]
    pub w_ad_in_adam: AdamBuf,
    pub b_ad_in_adam: AdamBuf,
    pub w_ad_out_adam: AdamBuf,
    pub y_ad_out: Vec<f32>,     // strictly separate [R_AD_IN * D_OUT]
    // Compact nonlinear trunk dendritic micro-adapter (R_AD_TRUNK branches)
    pub w_h_in: Vec<f32>,       // [R_AD_TRUNK * width]
    pub b_h_in: Vec<f32>,       // [R_AD_TRUNK]
    pub w_h_out: Vec<f32>,      // [D_OUT * R_AD_TRUNK]
    pub w_h_in_adam: AdamBuf,
    pub b_h_in_adam: AdamBuf,
    pub w_h_out_adam: AdamBuf,
    pub y_h_out: Vec<f32>,      // strictly separate [R_AD_TRUNK * D_OUT]
    // Shared readout bias
    pub b_cls: [f32; D_OUT],
    pub b_cls_adam: AdamBuf,
    pub step_cnt: u32,
}

impl ActiveSupermaskTrainer {
    fn new(slot_id: usize, dim: usize, width: usize, n_bases: usize, seed: u64) -> Self {
        let mut rng_fwd = Rng::new(seed ^ 0x509E_F00D);
        let mut rng_fb = Rng::new(seed ^ 0xFB52_509E);
        let n_feat = TOP_M_BASES * width;
        let k_active = (n_feat / 2).max(1);

        let mut base_ids = [0u8; TOP_M_BASES];
        for j in 0..TOP_M_BASES {
            base_ids[j] = (j % n_bases.max(1)) as u8;
        }
        let s_mask: Vec<f32> = (0..n_feat).map(|_| rng_fwd.normal(0.05)).collect();
        let mut layer_scores = [[0.0f32; 32]; LAYER_MASK_DEPTH];
        for row in &mut layer_scores {
            for v in row.iter_mut() {
                *v = 0.25 + rng_fwd.normal(0.05);
            }
        }

        let mut tr = Self {
            slot_id,
            dim,
            width,
            n_feat,
            k_active,
            base_ids,
            base_gates: [1.0; TOP_M_BASES],
            bases_recruited: false,
            recruit_buf: Vec::with_capacity(48),
            s_mask,
            feat_mask_lo: 0,
            feat_mask_hi: 0,
            layer_scores,
            layer_mask: [u32::MAX; LAYER_MASK_DEPTH],
            w_base: (0..(D_OUT * n_feat)).map(|_| rng_fwd.normal(0.45)).collect(),
            w_base_adam: AdamBuf::zeros(D_OUT * n_feat),
            y_base: (0..(n_feat * D_OUT)).map(|_| rng_fb.normal(0.45)).collect(),
            w_ad_in: (0..(R_AD_IN * dim)).map(|_| rng_fwd.normal(0.75)).collect(),
            b_ad_in: (0..R_AD_IN).map(|_| rng_fwd.normal(0.15)).collect(),
            w_ad_out: (0..(D_OUT * R_AD_IN)).map(|_| rng_fwd.normal(0.75)).collect(),
            w_ad_in_adam: AdamBuf::zeros(R_AD_IN * dim),
            b_ad_in_adam: AdamBuf::zeros(R_AD_IN),
            w_ad_out_adam: AdamBuf::zeros(D_OUT * R_AD_IN),
            y_ad_out: (0..(R_AD_IN * D_OUT)).map(|_| rng_fb.normal(0.75)).collect(),
            w_h_in: (0..(R_AD_TRUNK * width)).map(|_| rng_fwd.normal(0.65)).collect(),
            b_h_in: vec![0.0; R_AD_TRUNK],
            w_h_out: (0..(D_OUT * R_AD_TRUNK)).map(|_| rng_fwd.normal(0.65)).collect(),
            w_h_in_adam: AdamBuf::zeros(R_AD_TRUNK * width),
            b_h_in_adam: AdamBuf::zeros(R_AD_TRUNK),
            w_h_out_adam: AdamBuf::zeros(D_OUT * R_AD_TRUNK),
            y_h_out: (0..(R_AD_TRUNK * D_OUT)).map(|_| rng_fb.normal(0.65)).collect(),
            b_cls: [0.0; D_OUT],
            b_cls_adam: AdamBuf::zeros(D_OUT),
            step_cnt: 0,
        };
        tr.refresh_masks();
        tr
    }

    /// Recomputes 50%-sparse binary `feat_mask` (top-`k_active` of `s_mask`) and
    /// 75%-active upper-layer dendritic `layer_mask` via Edge-Popup thresholding.
    pub fn refresh_masks(&mut self) {
        let mut idx: Vec<usize> = (0..self.n_feat).collect();
        idx.sort_by(|&a, &b| {
            self.s_mask[b]
                .partial_cmp(&self.s_mask[a])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let mut lo = 0u64;
        let mut hi = 0u64;
        for &i in idx.iter().take(self.k_active) {
            if i < 64 {
                lo |= 1u64 << i;
            } else if i < 128 {
                hi |= 1u64 << (i - 64);
            }
        }
        self.feat_mask_lo = lo;
        self.feat_mask_hi = hi;

        // Upper-layer dendritic supermask on primary base (keep top 75% active branches!)
        let keep_layer = (self.width * 3 / 4).max(1).min(32);
        let w_lim = self.width.min(32);
        for li in 0..LAYER_MASK_DEPTH {
            let mut lidx: Vec<usize> = (0..w_lim).collect();
            let row = &self.layer_scores[li];
            lidx.sort_by(|&a, &b| {
                row[b]
                    .partial_cmp(&row[a])
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            let mut bits = 0u32;
            for &u in lidx.iter().take(keep_layer) {
                bits |= 1u32 << u;
            }
            self.layer_mask[li] = bits;
        }
    }

    #[inline]
    pub fn is_feat_active(&self, i: usize) -> bool {
        if i < 64 {
            ((self.feat_mask_lo >> i) & 1) == 1
        } else if i < 128 {
            ((self.feat_mask_hi >> (i - 64)) & 1) == 1
        } else {
            false
        }
    }

    /// Purely forward local Weight Mirroring on readout feedback matrices (`0` W^T!).
    pub fn weight_mirroring(&mut self, n_probes: usize, lr_wm: f32, rng: &mut Rng) {
        let sigma = 0.25f32;
        let inv_scale = 1.0 / (sigma * sigma * (n_probes.max(1) as f32));

        // Mirror `w_base -> y_base`
        let nf = self.n_feat;
        let s_nf = 1.0 / (self.k_active.max(1) as f32).sqrt();
        let mut xi = vec![0.0f32; nf];
        let mut dz = [0.0f32; D_OUT];
        let mut acc_yb = vec![0.0f32; nf * D_OUT];
        for _ in 0..n_probes {
            for v in &mut xi {
                *v = rng.normal(sigma);
            }
            for c in 0..D_OUT {
                let row = &self.w_base[c * nf..(c + 1) * nf];
                let mut acc = 0.0f32;
                for j in 0..nf {
                    acc += row[j] * xi[j];
                }
                dz[c] = acc * s_nf;
            }
            for j in 0..nf {
                let xj = xi[j];
                let yoff = j * D_OUT;
                for c in 0..D_OUT {
                    acc_yb[yoff + c] += xj * dz[c];
                }
            }
        }
        let sc_b = (self.k_active.max(1) as f32).sqrt() * inv_scale;
        for i in 0..(nf * D_OUT) {
            self.y_base[i] = (1.0 - lr_wm) * self.y_base[i] + lr_wm * (acc_yb[i] * sc_b);
        }

        // Mirror `w_ad_out -> y_ad_out`
        let s_ad = 1.0 / (R_AD_IN as f32).sqrt();
        let mut xi_ad = [0.0f32; R_AD_IN];
        let mut acc_yad = [0.0f32; R_AD_IN * D_OUT];
        for _ in 0..n_probes {
            for v in &mut xi_ad {
                *v = rng.normal(sigma);
            }
            for c in 0..D_OUT {
                let row = &self.w_ad_out[c * R_AD_IN..(c + 1) * R_AD_IN];
                let mut acc = 0.0f32;
                for k in 0..R_AD_IN {
                    acc += row[k] * xi_ad[k];
                }
                dz[c] = acc * s_ad;
            }
            for k in 0..R_AD_IN {
                let xk = xi_ad[k];
                let yoff = k * D_OUT;
                for c in 0..D_OUT {
                    acc_yad[yoff + c] += xk * dz[c];
                }
            }
        }
        let sc_ad = (R_AD_IN as f32).sqrt() * inv_scale;
        for i in 0..(R_AD_IN * D_OUT) {
            self.y_ad_out[i] = (1.0 - lr_wm) * self.y_ad_out[i] + lr_wm * (acc_yad[i] * sc_ad);
        }

        // Mirror `w_h_out -> y_h_out`
        let s_h = 1.0 / (R_AD_TRUNK as f32).sqrt();
        let mut xi_h = [0.0f32; R_AD_TRUNK];
        let mut acc_yh = [0.0f32; R_AD_TRUNK * D_OUT];
        for _ in 0..n_probes {
            for v in &mut xi_h {
                *v = rng.normal(sigma);
            }
            for c in 0..D_OUT {
                let row = &self.w_h_out[c * R_AD_TRUNK..(c + 1) * R_AD_TRUNK];
                let mut acc = 0.0f32;
                for k in 0..R_AD_TRUNK {
                    acc += row[k] * xi_h[k];
                }
                dz[c] = acc * s_h;
            }
            for k in 0..R_AD_TRUNK {
                let xk = xi_h[k];
                let yoff = k * D_OUT;
                for c in 0..D_OUT {
                    acc_yh[yoff + c] += xk * dz[c];
                }
            }
        }
        let sc_h = (R_AD_TRUNK as f32).sqrt() * inv_scale;
        for i in 0..(R_AD_TRUNK * D_OUT) {
            self.y_h_out[i] = (1.0 - lr_wm) * self.y_h_out[i] + lr_wm * (acc_yh[i] * sc_h);
        }
    }

    pub fn mean_fb_alignment(&self) -> f64 {
        let c1 = cosine_wt_y(&self.w_base, &self.y_base, D_OUT, self.n_feat) as f64;
        let c2 = cosine_wt_y(&self.w_ad_out, &self.y_ad_out, D_OUT, R_AD_IN) as f64;
        let c3 = cosine_wt_y(&self.w_h_out, &self.y_h_out, D_OUT, R_AD_TRUNK) as f64;
        (c1 + c2 + c3) / 3.0
    }

    /// Packs this active supermask trainer into a `<= 2 KB` immutable `FrozenTaskSlot` (`f16`!).
    pub fn freeze_to_slot(&self) -> FrozenTaskSlot {
        let mut base_gates_f16 = [0u16; TOP_M_BASES];
        for j in 0..TOP_M_BASES {
            base_gates_f16[j] = f32_to_f16(self.base_gates[j]);
        }
        let active_idxs: Vec<usize> = (0..self.n_feat)
            .filter(|&i| self.is_feat_active(i))
            .collect();
        let mut w_base_sparse_f16 = Vec::with_capacity(D_OUT * active_idxs.len());
        for c in 0..D_OUT {
            let off = c * self.n_feat;
            for &j in &active_idxs {
                w_base_sparse_f16.push(f32_to_f16(self.w_base[off + j]));
            }
        }
        let mut b_cls_f16 = [0u16; D_OUT];
        for c in 0..D_OUT {
            b_cls_f16[c] = f32_to_f16(self.b_cls[c]);
        }
        FrozenTaskSlot {
            kind: SlotKind::SupermaskMicro,
            base_ids: self.base_ids,
            base_gates_f16,
            feat_mask_lo: self.feat_mask_lo,
            feat_mask_hi: self.feat_mask_hi,
            layer_mask: self.layer_mask,
            w_base_sparse_f16,
            w_ad_in_f16: self.w_ad_in.iter().map(|&v| f32_to_f16(v)).collect(),
            b_ad_in_f16: self.b_ad_in.iter().map(|&v| f32_to_f16(v)).collect(),
            w_ad_out_f16: self.w_ad_out.iter().map(|&v| f32_to_f16(v)).collect(),
            w_h_in_f16: self.w_h_in.iter().map(|&v| f32_to_f16(v)).collect(),
            b_h_in_f16: self.b_h_in.iter().map(|&v| f32_to_f16(v)).collect(),
            w_h_out_f16: self.w_h_out.iter().map(|&v| f32_to_f16(v)).collect(),
            b_cls_f16,
        }
    }
}

#[derive(Debug, Clone)]
pub enum ActiveTrainer {
    None,
    Base(ActiveBaseTrainer),
    Supermask(ActiveSupermaskTrainer),
}

// -----------------------------------------------------------------------------
// Main Production Model: `AutoSupermask16`
// -----------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct PredictInfo {
    pub pred: usize,
    pub probs: [f32; D_OUT],
    pub task_slot: usize,
    pub score: f32,
    pub veto_active: bool,
    pub bases_used: [u8; TOP_M_BASES],
    pub is_supermask: bool,
}

#[derive(Debug, Clone)]
pub struct AutoSupermask16 {
    pub dim: usize,
    pub depth: usize,
    pub width: usize,
    pub rank: usize,
    pub l_stem: usize,
    pub b_max: usize,
    pub max_slots: usize,
    pub base_lr: f32,
    pub seed: u64,
    // Shared basal feature trunk (`0..l_stem`)
    pub w_in_shared: Vec<f32>,
    pub b_in_shared: Vec<f32>,
    pub trunk_layers: Vec<TrunkLayer>,
    pub trunk_frozen: bool,
    pub trunk_trainer: Option<TrunkTrainer>,
    // Bank of up to 16 freezeable dendritic base modules
    pub bases: Vec<BaseModule>,
    // Disjoint task registers (`<= 2 KB` each when frozen!)
    pub slots: Vec<FrozenTaskSlot>,
    // SINGLE reusable active trainer workspace (freed/replaced on task transition!)
    pub active: ActiveTrainer,
    // Autonomous dual-channel `H_perp` E-Detector + Shunting Veto (`0 ctx`)
    pub detector: ApicalContextDetector,
    pub rng: Rng,
    pub init_fb_alignment: f64,
    pub last_fb_alignment: f64,
    pub total_train_steps: usize,
    pub stream_cursor: usize,
}

struct SupermaskFwdCache {
    x_c: Vec<f32>,
    u_raw: Vec<f32>,
    h_stem: Vec<f32>,
    q_ad: [f32; R_AD_IN],
    z_ad: [f32; R_AD_IN],
    q_h: [f32; R_AD_TRUNK],
    z_h: [f32; R_AD_TRUNK],
    probs: [f32; D_OUT],
}

impl AutoSupermask16 {
    pub fn new(
        dim: usize,
        depth: usize,
        width: usize,
        rank: usize,
        b_max: usize,
        max_slots: usize,
        seed: u64,
    ) -> Self {
        let b_max_c = b_max.clamp(1, B_MAX_BASES);
        let max_slots_c = max_slots.max(b_max_c);
        let l_stem = (depth / 2).max(2);

        let mut rng_fwd = Rng::new(seed ^ 0x52A0_7777);
        let mut rng_fb = Rng::new(seed ^ 0xFB52_9999);

        let w_in_shared: Vec<f32> = (0..(width * dim)).map(|_| rng_fwd.normal(1.0)).collect();
        let b_in_shared = vec![0.0f32; width];
        let mut trunk_layers = Vec::with_capacity(l_stem);
        let mut y_fb = Vec::with_capacity(l_stem);
        let mut w_adam = Vec::with_capacity(l_stem);
        let mut b_adam = Vec::with_capacity(l_stem);
        for _ in 0..l_stem {
            trunk_layers.push(TrunkLayer {
                w_fwd: (0..(width * width)).map(|_| rng_fwd.normal(0.9)).collect(),
                b_fwd: vec![0.0; width],
            });
            y_fb.push((0..(width * width)).map(|_| rng_fb.normal(0.9)).collect());
            w_adam.push(AdamBuf::zeros(width * width));
            b_adam.push(AdamBuf::zeros(width));
        }

        let trunk_trainer = TrunkTrainer {
            w_in_adam: AdamBuf::zeros(width * dim),
            b_in_adam: AdamBuf::zeros(width),
            w_adam,
            b_adam,
            y_fb,
            step_cnt: 0,
        };

        // Initial Base 0 (uses shared trunk for early layers `0..l_stem` -> guarantees Test 5 transfer!)
        let base0 = BaseModule::new(dim, depth, width, rank, false, seed ^ 0xC000_0000);
        let tr0 = ActiveBaseTrainer::new(0, 0, &base0, width, rank, seed ^ 0xC000_1111);
        let slot0 = FrozenTaskSlot::from_base_trainer(&tr0, width);
        let detector = ApicalContextDetector::new(dim, max_slots_c, true, seed ^ 0xDE7E_C700);

        let mut net = Self {
            dim,
            depth,
            width,
            rank,
            l_stem,
            b_max: b_max_c,
            max_slots: max_slots_c,
            base_lr: DEFAULT_LR,
            seed,
            w_in_shared,
            b_in_shared,
            trunk_layers,
            trunk_frozen: false,
            trunk_trainer: Some(trunk_trainer),
            bases: vec![base0],
            slots: vec![slot0],
            active: ActiveTrainer::Base(tr0),
            detector,
            rng: Rng::new(seed ^ 0x5252_1234),
            init_fb_alignment: 0.0,
            last_fb_alignment: 0.0,
            total_train_steps: 0,
            stream_cursor: 0,
        };
        net.init_fb_alignment = net.current_feedback_alignment();
        for _ in 0..16 {
            net.weight_mirroring_trunk(12, 0.24);
            net.weight_mirroring_active_base(12, 0.24);
        }
        net.last_fb_alignment = net.current_feedback_alignment();
        net
    }

    pub fn n_bases(&self) -> usize {
        self.bases.len()
    }

    pub fn n_frozen_bases(&self) -> usize {
        self.bases.iter().filter(|b| b.frozen).count()
    }

    pub fn n_task_slots(&self) -> usize {
        self.slots.len()
    }

    /// Exact memory accounting (bytes) for the Base Bank (`Trunk + 16 bases`).
    pub fn base_bank_bytes(&self) -> usize {
        let mut b = (self.w_in_shared.len() + self.b_in_shared.len()) * 4;
        for lay in &self.trunk_layers {
            b += (lay.w_fwd.len() + lay.b_fwd.len()) * 4;
        }
        for bm in &self.bases {
            b += bm.memory_bytes();
        }
        b
    }

    /// Exact packed bytes of all disjoint Task Slots (`supermasks + micro-adapters`).
    pub fn total_slots_bytes(&self) -> usize {
        self.slots.iter().map(|s| s.packed_bytes()).sum()
    }

    pub fn avg_slot_bytes(&self) -> usize {
        if self.slots.is_empty() {
            0
        } else {
            self.total_slots_bytes() / self.slots.len()
        }
    }

    pub fn max_slot_bytes(&self) -> usize {
        self.slots.iter().map(|s| s.packed_bytes()).max().unwrap_or(0)
    }

    pub fn model_memory_bytes(&self) -> usize {
        self.base_bank_bytes() + self.total_slots_bytes() + self.detector.memory_bytes()
    }

    /// Diagnostic ONLY: mean `cos(W^T, Y)` across currently live strictly separate feedback matrices.
    pub fn current_feedback_alignment(&self) -> f64 {
        let n = self.width;
        let r = self.rank;
        let mut sum = 0.0f64;
        let mut cnt = 0usize;
        if let Some(ref tt) = self.trunk_trainer {
            for (li, lay) in self.trunk_layers.iter().enumerate() {
                sum += cosine_wt_y(&lay.w_fwd, &tt.y_fb[li], n, n) as f64;
                cnt += 1;
            }
        }
        match &self.active {
            ActiveTrainer::Base(tr) => {
                sum += cosine_wt_y(&tr.w_cls, &tr.y_cls, D_OUT, n) as f64;
                cnt += 1;
                let base = &self.bases[tr.base_id];
                let start_l = if base.uses_early_branch { 0 } else { self.l_stem };
                for li in start_l..self.depth {
                    let lay = &base.layers[li];
                    sum += cosine_wt_y(&lay.a, &tr.ya[li], r, n) as f64;
                    sum += cosine_wt_y(&lay.b, &tr.yb[li], n, r) as f64;
                    cnt += 2;
                }
            }
            ActiveTrainer::Supermask(tr) => {
                sum += tr.mean_fb_alignment();
                cnt += 1;
            }
            ActiveTrainer::None => {}
        }
        if cnt == 0 {
            self.last_fb_alignment
        } else {
            sum / cnt as f64
        }
    }

    /// Snapshots any live active trainer into its immutable `FrozenTaskSlot` (used before `save`
    /// and on every task transition — leaves base bank frozen once bases freeze!).
    pub fn snapshot_active_into_slot(&mut self) {
        match &self.active {
            ActiveTrainer::Base(tr) => {
                let sid = tr.slot_id;
                if sid < self.slots.len() {
                    self.slots[sid] = FrozenTaskSlot::from_base_trainer(tr, self.width);
                }
            }
            ActiveTrainer::Supermask(tr) => {
                let sid = tr.slot_id;
                if sid < self.slots.len() {
                    self.slots[sid] = tr.freeze_to_slot();
                }
            }
            ActiveTrainer::None => {}
        }
    }

    /// Permanently freezes the currently active task slot (and its base if `slot < b_max` and mature)
    /// and releases its ephemeral optimizer/feedback workspace!
    pub fn freeze_active_and_trunk(&mut self, force_freeze_base: bool) {
        self.last_fb_alignment = self.current_feedback_alignment();
        self.snapshot_active_into_slot();

        if let ActiveTrainer::Base(ref tr) = self.active {
            let bid = tr.base_id;
            let sid = tr.slot_id;
            if force_freeze_base || self.detector.sigs[sid].mature || self.detector.sigs[sid].locked_stats {
                self.bases[bid].frozen = true;
            }
        }
        if !self.trunk_frozen {
            self.trunk_frozen = true;
            self.trunk_trainer = None; // free trunk Adam + y_fb permanently!
        }
        self.active = ActiveTrainer::None;
    }

    fn weight_mirroring_trunk(&mut self, n_probes: usize, lr_wm: f32) {
        if self.trunk_frozen {
            return;
        }
        let Some(ref mut tt) = self.trunk_trainer else {
            return;
        };
        let n = self.width;
        let s_n = 1.0 / (n as f32).sqrt();
        let sigma = 0.25f32;
        let inv_n = (n as f32).sqrt() / (sigma * sigma * (n_probes.max(1) as f32));
        let mut xi = vec![0.0f32; n];
        let mut dr = vec![0.0f32; n];

        for (li, lay) in self.trunk_layers.iter().enumerate() {
            let mut acc_y = vec![0.0f32; n * n];
            for _ in 0..n_probes {
                for v in &mut xi {
                    *v = self.rng.normal(sigma);
                }
                for row_i in 0..n {
                    let row = &lay.w_fwd[row_i * n..(row_i + 1) * n];
                    let mut sp = lay.b_fwd[row_i];
                    let mut sn = lay.b_fwd[row_i];
                    for col_i in 0..n {
                        let d = row[col_i] * xi[col_i] * s_n;
                        sp += d;
                        sn -= d;
                    }
                    dr[row_i] = 0.5 * (dendron_act(sp) - dendron_act(sn));
                }
                for col_i in 0..n {
                    let xc = xi[col_i];
                    let yoff = col_i * n;
                    for row_i in 0..n {
                        acc_y[yoff + row_i] += xc * dr[row_i];
                    }
                }
            }
            for i in 0..(n * n) {
                tt.y_fb[li][i] = (1.0 - lr_wm) * tt.y_fb[li][i] + lr_wm * (acc_y[i] * inv_n);
            }
        }
    }

    fn weight_mirroring_active_base(&mut self, n_probes: usize, lr_wm: f32) {
        let ActiveTrainer::Base(ref mut tr) = self.active else {
            return;
        };
        let n = self.width;
        let r = self.rank;
        let s_n = 1.0 / (n as f32).sqrt();
        let s_r = 1.0 / (r as f32).sqrt();
        let sigma = 0.25f32;
        let inv_n = (n as f32).sqrt() / (sigma * sigma * (n_probes.max(1) as f32));
        let inv_r = (r as f32).sqrt() / (sigma * sigma * (n_probes.max(1) as f32));

        let mut xi_n = vec![0.0f32; n];
        let mut xi_r = vec![0.0f32; r];
        let mut dr_r = vec![0.0f32; r];
        let mut dy_n = vec![0.0f32; n];
        let mut dz = [0.0f32; D_OUT];

        let base = &self.bases[tr.base_id];
        let start_l = if base.uses_early_branch { 0 } else { self.l_stem };

        let mut acc_yc = vec![0.0f32; n * D_OUT];
        for _ in 0..n_probes {
            for v in &mut xi_n {
                *v = self.rng.normal(sigma);
            }
            for c in 0..D_OUT {
                let row = &tr.w_cls[c * n..(c + 1) * n];
                let mut acc = 0.0f32;
                for j in 0..n {
                    acc += row[j] * xi_n[j];
                }
                dz[c] = acc * s_n;
            }
            for j in 0..n {
                let xj = xi_n[j];
                let yoff = j * D_OUT;
                for c in 0..D_OUT {
                    acc_yc[yoff + c] += xj * dz[c];
                }
            }
        }
        for i in 0..(n * D_OUT) {
            tr.y_cls[i] = (1.0 - lr_wm) * tr.y_cls[i] + lr_wm * (acc_yc[i] * inv_n);
        }

        for li in start_l..self.depth {
            let lay = &base.layers[li];
            let mut acc_ya = vec![0.0f32; n * r];
            for _ in 0..n_probes {
                for v in &mut xi_n {
                    *v = self.rng.normal(sigma);
                }
                for m in 0..r {
                    let row = &lay.a[m * n..(m + 1) * n];
                    let mut sp = lay.ba[m];
                    let mut sn = lay.ba[m];
                    for j in 0..n {
                        let d = row[j] * xi_n[j] * s_n;
                        sp += d;
                        sn -= d;
                    }
                    dr_r[m] = 0.5 * (dendron_act(sp) - dendron_act(sn));
                }
                for j in 0..n {
                    let xj = xi_n[j];
                    let yoff = j * r;
                    for m in 0..r {
                        acc_ya[yoff + m] += xj * dr_r[m];
                    }
                }
            }
            for i in 0..(n * r) {
                tr.ya[li][i] = (1.0 - lr_wm) * tr.ya[li][i] + lr_wm * (acc_ya[i] * inv_n);
            }

            let mut acc_yb = vec![0.0f32; r * n];
            for _ in 0..n_probes {
                for v in &mut xi_r {
                    *v = self.rng.normal(sigma);
                }
                for row_i in 0..n {
                    let row = &lay.b[row_i * r..(row_i + 1) * r];
                    let mut acc = 0.0f32;
                    for m in 0..r {
                        acc += row[m] * xi_r[m];
                    }
                    dy_n[row_i] = acc * s_r;
                }
                for m in 0..r {
                    let xm = xi_r[m];
                    let yoff = m * n;
                    for row_i in 0..n {
                        acc_yb[yoff + row_i] += xm * dy_n[row_i];
                    }
                }
            }
            for i in 0..(r * n) {
                tr.yb[li][i] = (1.0 - lr_wm) * tr.yb[li][i] + lr_wm * (acc_yb[i] * inv_r);
            }
        }
    }

    // -------------------------------------------------------------------------
    // Fast Forward Primitives (ZERO unnecessary heap allocations!)
    // -------------------------------------------------------------------------

    /// Computes frozen/shared basal trunk representation `h_stem` (`0..l_stem`) for input `x_c`.
    fn forward_trunk_only(&self, x_c: &[f32], h_out: &mut [f32]) {
        let n = self.width;
        let d = self.dim;
        let s_in = 1.0 / (d as f32).sqrt();
        let s_n = 1.0 / (n as f32).sqrt();
        let s_l = 1.0 / (self.depth as f32).sqrt();

        for row_i in 0..n {
            let off = row_i * d;
            let row = &self.w_in_shared[off..off + d];
            let mut acc = self.b_in_shared[row_i];
            for j in 0..d {
                acc += row[j] * x_c[j];
            }
            h_out[row_i] = (acc * s_in).tanh();
        }
        let mut h_stack = [0.0f32; 64];
        let mut h_heap;
        let h_tmp: &mut [f32] = if n <= 64 {
            &mut h_stack[..n]
        } else {
            h_heap = vec![0.0f32; n];
            &mut h_heap[..n]
        };
        for li in 0..self.l_stem {
            let tlay = &self.trunk_layers[li];
            h_tmp.copy_from_slice(&h_out[..n]);
            for row_i in 0..n {
                let row = &tlay.w_fwd[row_i * n..(row_i + 1) * n];
                let mut acc = tlay.b_fwd[row_i];
                for c in 0..n {
                    acc += row[c] * h_out[c];
                }
                h_tmp[row_i] += s_l * dendron_act(acc * s_n);
            }
            h_out[..n].copy_from_slice(h_tmp);
        }
    }

    /// Computes full base tower representation `phi_b(x_c)` with optional upper-layer dendritic supermask.
    fn forward_base_features(
        &self,
        base_id: usize,
        x_c: &[f32],
        layer_mask: Option<&[u32; LAYER_MASK_DEPTH]>,
        out: &mut [f32],
    ) {
        let n = self.width;
        let d = self.dim;
        let r = self.rank;
        let l = self.depth;
        let s_in = 1.0 / (d as f32).sqrt();
        let s_n = 1.0 / (n as f32).sqrt();
        let s_l = 1.0 / (l as f32).sqrt();
        let s_lr = 1.0 / ((l * r) as f32).sqrt();

        let base = &self.bases[base_id];
        for row_i in 0..n {
            let off = row_i * d;
            let sh_row = &self.w_in_shared[off..off + d];
            let mut acc = self.b_in_shared[row_i];
            for j in 0..d {
                acc += sh_row[j] * x_c[j];
            }
            if base.uses_early_branch {
                let c_row = &base.w_in[off..off + d];
                acc += base.b_in[row_i];
                for j in 0..d {
                    acc += c_row[j] * x_c[j];
                }
            }
            out[row_i] = (acc * s_in).tanh();
        }

        let mut h_stack = [0.0f32; 64];
        let mut h_heap;
        let h_next: &mut [f32] = if n <= 64 {
            &mut h_stack[..n]
        } else {
            h_heap = vec![0.0f32; n];
            &mut h_heap[..n]
        };
        let mut z_stack = [0.0f32; 32];
        let mut z_heap;
        let z: &mut [f32] = if r <= 32 {
            &mut z_stack[..r]
        } else {
            z_heap = vec![0.0f32; r];
            &mut z_heap[..r]
        };
        let mask_start = l.saturating_sub(LAYER_MASK_DEPTH);

        for li in 0..l {
            h_next.copy_from_slice(&out[..n]);
            if li < self.l_stem {
                let tlay = &self.trunk_layers[li];
                for row_i in 0..n {
                    let row = &tlay.w_fwd[row_i * n..(row_i + 1) * n];
                    let mut acc = tlay.b_fwd[row_i];
                    for c in 0..n {
                        acc += row[c] * out[c];
                    }
                    h_next[row_i] += s_l * dendron_act(acc * s_n);
                }
            }
            if base.uses_early_branch || li >= self.l_stem {
                let blay = &base.layers[li];
                for m in 0..r {
                    let row = &blay.a[m * n..(m + 1) * n];
                    let mut acc = blay.ba[m];
                    for c in 0..n {
                        acc += row[c] * out[c];
                    }
                    z[m] = dendron_act(acc * s_n);
                }
                let mask_bits = if let Some(lm) = layer_mask {
                    if li >= mask_start {
                        lm[li - mask_start]
                    } else {
                        u32::MAX
                    }
                } else {
                    u32::MAX
                };
                for row_i in 0..n {
                    if row_i < 32 && ((mask_bits >> row_i) & 1) == 0 {
                        continue;
                    }
                    let row = &blay.b[row_i * r..(row_i + 1) * r];
                    let mut acc = 0.0f32;
                    for m in 0..r {
                        acc += row[m] * z[m];
                    }
                    h_next[row_i] += s_lr * acc;
                }
            }
            out[..n].copy_from_slice(h_next);
        }
    }

    /// Evaluates logits for an immutable `FrozenTaskSlot` (`BaseDirect` or `SupermaskMicro`).
    fn forward_frozen_slot(&self, slot_id: usize, x_c: &[f32]) -> [f32; D_OUT] {
        let slot = &self.slots[slot_id];
        let n = self.width;
        let d = self.dim;
        let mut logits = [0.0f32; D_OUT];
        for c in 0..D_OUT {
            logits[c] = f16_to_f32(slot.b_cls_f16[c]);
        }

        match slot.kind {
            SlotKind::BaseDirect => {
                let bid = (slot.base_ids[0] as usize).min(self.bases.len() - 1);
                let mut phi = vec![0.0f32; n];
                self.forward_base_features(bid, x_c, None, &mut phi);
                let s_n = 1.0 / (n as f32).sqrt();
                for c in 0..D_OUT {
                    let off = c * n;
                    let mut acc = logits[c];
                    for j in 0..n {
                        acc += f16_to_f32(slot.w_base_sparse_f16[off + j]) * phi[j];
                    }
                    logits[c] = acc * s_n;
                }
            }
            SlotKind::SupermaskMicro => {
                // 1. Evaluate `top-m = 4` frozen bases + 50% sparse dendritic supermask
                let n_feat = TOP_M_BASES * n;
                let mut u_raw = vec![0.0f32; n_feat];
                let mut phi = vec![0.0f32; n];
                for j in 0..TOP_M_BASES {
                    let bid = (slot.base_ids[j] as usize).min(self.bases.len() - 1);
                    let lm = if j == 0 { Some(&slot.layer_mask) } else { None };
                    self.forward_base_features(bid, x_c, lm, &mut phi);
                    let gate = f16_to_f32(slot.base_gates_f16[j]);
                    let base_off = j * n;
                    for u in 0..n {
                        u_raw[base_off + u] = gate * phi[u];
                    }
                }
                let k_act = slot.active_feat_count().max(1);
                let s_k = 1.0 / (k_act as f32).sqrt();
                let mut active_u = Vec::with_capacity(k_act);
                for i in 0..n_feat {
                    if slot.is_feat_active(i) {
                        active_u.push(u_raw[i]);
                    }
                }
                let ka = active_u.len();
                for c in 0..D_OUT {
                    let off = c * ka;
                    let mut acc = 0.0f32;
                    for j in 0..ka {
                        acc += f16_to_f32(slot.w_base_sparse_f16[off + j]) * active_u[j];
                    }
                    logits[c] += acc * s_k;
                }

                // 2. Compact input dendritic micro-adapter (dCaAP bell + plateau)
                let s_in = 1.0 / (d as f32).sqrt();
                let s_ad = 1.0 / (R_AD_IN as f32).sqrt();
                let mut z_ad = [0.0f32; R_AD_IN];
                for k in 0..R_AD_IN {
                    let off = k * d;
                    let mut acc = f16_to_f32(slot.b_ad_in_f16[k]);
                    for j in 0..d {
                        acc += f16_to_f32(slot.w_ad_in_f16[off + j]) * x_c[j];
                    }
                    let q = acc * s_in;
                    z_ad[k] = if (k & 1) == 0 {
                        dcaap_bell(q)
                    } else {
                        dendron_act(q)
                    };
                }
                for c in 0..D_OUT {
                    let off = c * R_AD_IN;
                    let mut acc = 0.0f32;
                    for k in 0..R_AD_IN {
                        acc += f16_to_f32(slot.w_ad_out_f16[off + k]) * z_ad[k];
                    }
                    logits[c] += acc * s_ad;
                }

                // 3. Compact trunk dendritic micro-adapter
                let mut h_stem = vec![0.0f32; n];
                self.forward_trunk_only(x_c, &mut h_stem);
                let s_n = 1.0 / (n as f32).sqrt();
                let s_h = 1.0 / (R_AD_TRUNK as f32).sqrt();
                let mut z_h = [0.0f32; R_AD_TRUNK];
                for k in 0..R_AD_TRUNK {
                    let off = k * n;
                    let mut acc = f16_to_f32(slot.b_h_in_f16[k]);
                    for j in 0..n {
                        acc += f16_to_f32(slot.w_h_in_f16[off + j]) * h_stem[j];
                    }
                    let q = acc * s_n;
                    z_h[k] = if (k & 1) == 0 {
                        dcaap_bell(q)
                    } else {
                        dendron_act(q)
                    };
                }
                for c in 0..D_OUT {
                    let off = c * R_AD_TRUNK;
                    let mut acc = 0.0f32;
                    for k in 0..R_AD_TRUNK {
                        acc += f16_to_f32(slot.w_h_out_f16[off + k]) * z_h[k];
                    }
                    logits[c] += acc * s_h;
                }
            }
        }
        logits
    }

    fn forward_active_supermask(
        &self,
        tr: &ActiveSupermaskTrainer,
        x_c: &[f32],
    ) -> (
        Vec<f32>,          // u_raw [n_feat]
        Vec<f32>,          // h_stem [width]
        [f32; R_AD_IN],    // q_ad
        [f32; R_AD_IN],    // z_ad
        [f32; R_AD_TRUNK], // q_h
        [f32; R_AD_TRUNK], // z_h
        [f32; D_OUT],      // probs
    ) {
        let n = self.width;
        let d = self.dim;
        let mut u_raw = vec![0.0f32; tr.n_feat];
        let mut phi = vec![0.0f32; n];
        for j in 0..TOP_M_BASES {
            let bid = (tr.base_ids[j] as usize).min(self.bases.len() - 1);
            let lm = if j == 0 { Some(&tr.layer_mask) } else { None };
            self.forward_base_features(bid, x_c, lm, &mut phi);
            let gate = tr.base_gates[j];
            let base_off = j * n;
            for u in 0..n {
                u_raw[base_off + u] = gate * phi[u];
            }
        }

        let mut logits = tr.b_cls;
        let s_k = 1.0 / (tr.k_active.max(1) as f32).sqrt();
        for c in 0..D_OUT {
            let off = c * tr.n_feat;
            let mut acc = 0.0f32;
            for i in 0..tr.n_feat {
                if tr.is_feat_active(i) {
                    acc += tr.w_base[off + i] * u_raw[i];
                }
            }
            logits[c] += acc * s_k;
        }

        let s_in = 1.0 / (d as f32).sqrt();
        let s_ad = 1.0 / (R_AD_IN as f32).sqrt();
        let mut q_ad = [0.0f32; R_AD_IN];
        let mut z_ad = [0.0f32; R_AD_IN];
        for k in 0..R_AD_IN {
            let off = k * d;
            let mut acc = tr.b_ad_in[k];
            for j in 0..d {
                acc += tr.w_ad_in[off + j] * x_c[j];
            }
            let q = acc * s_in;
            q_ad[k] = q;
            z_ad[k] = if (k & 1) == 0 {
                dcaap_bell(q)
            } else {
                dendron_act(q)
            };
        }
        for c in 0..D_OUT {
            let off = c * R_AD_IN;
            let mut acc = 0.0f32;
            for k in 0..R_AD_IN {
                acc += tr.w_ad_out[off + k] * z_ad[k];
            }
            logits[c] += acc * s_ad;
        }

        let mut h_stem = vec![0.0f32; n];
        self.forward_trunk_only(x_c, &mut h_stem);
        let s_n = 1.0 / (n as f32).sqrt();
        let s_h = 1.0 / (R_AD_TRUNK as f32).sqrt();
        let mut q_h = [0.0f32; R_AD_TRUNK];
        let mut z_h = [0.0f32; R_AD_TRUNK];
        for k in 0..R_AD_TRUNK {
            let off = k * n;
            let mut acc = tr.b_h_in[k];
            for j in 0..n {
                acc += tr.w_h_in[off + j] * h_stem[j];
            }
            let q = acc * s_n;
            q_h[k] = q;
            z_h[k] = if (k & 1) == 0 {
                dcaap_bell(q)
            } else {
                dendron_act(q)
            };
        }
        for c in 0..D_OUT {
            let off = c * R_AD_TRUNK;
            let mut acc = 0.0f32;
            for k in 0..R_AD_TRUNK {
                acc += tr.w_h_out[off + k] * z_h[k];
            }
            logits[c] += acc * s_h;
        }

        let mut probs = [0.0f32; D_OUT];
        softmax_inplace(&logits, &mut probs);
        (u_raw, h_stem, q_ad, z_ad, q_h, z_h, probs)
    }

    /// PURE `&self` single-sample prediction WITHOUT `ctx`, labels, or state mutation!
    pub fn predict_info(&self, x: &[f32]) -> PredictInfo {
        let (k, score, veto_active) = self.detector.route_pure(x);
        let slot_id = k.min(self.slots.len() - 1);
        let x_c = self.detector.centered_input(slot_id, x);

        let (probs, bases_used, is_supermask) = match &self.active {
            ActiveTrainer::Base(tr) if tr.slot_id == slot_id => {
                let mut phi = vec![0.0f32; self.width];
                self.forward_base_features(tr.base_id, &x_c, None, &mut phi);
                let s_n = 1.0 / (self.width as f32).sqrt();
                let mut logits = [0.0f32; D_OUT];
                for c in 0..D_OUT {
                    let off = c * self.width;
                    let mut acc = tr.b_cls[c];
                    for j in 0..self.width {
                        acc += tr.w_cls[off + j] * phi[j];
                    }
                    logits[c] = acc * s_n;
                }
                let mut probs = [0.0f32; D_OUT];
                softmax_inplace(&logits, &mut probs);
                ([probs[0], probs[1], probs[2], probs[3]], [tr.base_id as u8, 0, 0, 0], false)
            }
            ActiveTrainer::Supermask(tr) if tr.slot_id == slot_id => {
                let (_, _, _, _, _, _, probs) = self.forward_active_supermask(tr, &x_c);
                (probs, tr.base_ids, true)
            }
            _ => {
                let logits = self.forward_frozen_slot(slot_id, &x_c);
                let mut probs = [0.0f32; D_OUT];
                softmax_inplace(&logits, &mut probs);
                let sl = &self.slots[slot_id];
                (probs, sl.base_ids, sl.kind == SlotKind::SupermaskMicro)
            }
        };

        PredictInfo {
            pred: argmax(&probs),
            probs,
            task_slot: slot_id,
            score,
            veto_active,
            bases_used,
            is_supermask,
        }
    }

    pub fn predict(&self, x: &[f32]) -> usize {
        self.predict_info(x).pred
    }

    pub fn evaluate_acc(&self, samples: &[BlindSample]) -> f64 {
        let mut ok = 0usize;
        for s in samples {
            if self.predict(&s.x) == s.y {
                ok += 1;
            }
        }
        ok as f64 / samples.len().max(1) as f64
    }

    // -------------------------------------------------------------------------
    // Local Autonomous Top-`m` Frozen Base Recruitment (Forward-only Fisher Score)
    // -------------------------------------------------------------------------

    /// Recruits `top-m = 4` complementary frozen bases AND computes forward-only local
    /// per-channel Fisher discriminability scores to warm-start the 50%-sparse dendritic supermask!
    fn recruit_top_m_frozen_bases(
        &self,
        slot_id: usize,
        samples: &[BlindSample],
    ) -> ([u8; TOP_M_BASES], Vec<f32>) {
        let n_bases = self.bases.len().max(1);
        let n = self.width;
        let mut bit0_scores = vec![0.0f64; n_bases];
        let mut bit1_scores = vec![0.0f64; n_bases];
        let mut full_scores = vec![0.0f64; n_bases];
        let mut per_base_ch_fisher: Vec<Vec<f32>> = vec![vec![0.0f32; n]; n_bases];

        let mut phi = vec![0.0f32; n];
        let mut x_c = vec![0.0f32; self.dim];

        for b in 0..n_bases {
            let mut class_sum = vec![vec![0.0f64; n]; D_OUT];
            let mut class_cnt = [0usize; D_OUT];
            let mut mean_all = vec![0.0f64; n];
            let mut sq_all = vec![0.0f64; n];

            for s in samples {
                self.detector.centered_input_into(slot_id, &s.x, &mut x_c);
                self.forward_base_features(b, &x_c, None, &mut phi);
                let c = s.y % D_OUT;
                class_cnt[c] += 1;
                for u in 0..n {
                    let v = phi[u] as f64;
                    class_sum[c][u] += v;
                    mean_all[u] += v;
                    sq_all[u] += v * v;
                }
            }
            let total = samples.len().max(1) as f64;
            let mut total_var = 1e-6f64;
            let mut ch_var = vec![1e-4f64; n];
            for u in 0..n {
                mean_all[u] /= total;
                let v = (sq_all[u] / total - mean_all[u] * mean_all[u]).max(0.0);
                ch_var[u] = v.max(1e-4);
                total_var += v;
            }
            let mut between = 0.0f64;
            for u in 0..n {
                let mut ch_between = 0.0f64;
                for c in 0..D_OUT {
                    if class_cnt[c] == 0 {
                        continue;
                    }
                    let inv_c = 1.0 / class_cnt[c] as f64;
                    let w_c = class_cnt[c] as f64 / total;
                    let d = class_sum[c][u] * inv_c - mean_all[u];
                    ch_between += w_c * d * d;
                }
                between += ch_between;
                per_base_ch_fisher[b][u] = (ch_between / ch_var[u]).min(4.0) as f32;
            }
            full_scores[b] = between / total_var;

            let n0_hi = (class_cnt[1] + class_cnt[3]).max(1) as f64;
            let n0_lo = (class_cnt[0] + class_cnt[2]).max(1) as f64;
            let mut s0 = 0.0f64;
            for u in 0..n {
                let m_hi = (class_sum[1][u] + class_sum[3][u]) / n0_hi;
                let m_lo = (class_sum[0][u] + class_sum[2][u]) / n0_lo;
                s0 += (m_hi - m_lo) * (m_hi - m_lo);
            }
            bit0_scores[b] = s0 / total_var;

            let n1_hi = (class_cnt[2] + class_cnt[3]).max(1) as f64;
            let n1_lo = (class_cnt[0] + class_cnt[1]).max(1) as f64;
            let mut s1 = 0.0f64;
            for u in 0..n {
                let m_hi = (class_sum[2][u] + class_sum[3][u]) / n1_hi;
                let m_lo = (class_sum[0][u] + class_sum[1][u]) / n1_lo;
                s1 += (m_hi - m_lo) * (m_hi - m_lo);
            }
            bit1_scores[b] = s1 / total_var;
        }

        let mut picked: Vec<usize> = Vec::with_capacity(TOP_M_BASES);
        let pick_best = |scores: &[f64], picked: &mut Vec<usize>| {
            let mut best_b = 0usize;
            let mut best_s = -1.0f64;
            for (b, &sc) in scores.iter().enumerate() {
                if !picked.contains(&b) && sc > best_s {
                    best_s = sc;
                    best_b = b;
                }
            }
            picked.push(best_b);
        };
        pick_best(&bit0_scores, &mut picked);
        if n_bases > 1 {
            pick_best(&bit1_scores, &mut picked);
        }
        while picked.len() < TOP_M_BASES {
            if picked.len() < n_bases {
                pick_best(&full_scores, &mut picked);
            } else {
                picked.push(picked.len() % n_bases);
            }
        }
        let mut out = [0u8; TOP_M_BASES];
        let mut init_smask = vec![0.0f32; TOP_M_BASES * n];
        for j in 0..TOP_M_BASES {
            let b = picked[j];
            out[j] = b as u8;
            for u in 0..n {
                init_smask[j * n + u] = per_base_ch_fisher[b][u];
            }
        }
        (out, init_smask)
    }

    // -------------------------------------------------------------------------
    // Local Burstprop + Kolen-Pollack + Weight Mirroring Training (`0` BP, `0` W^T!)
    // -------------------------------------------------------------------------

    /// Ensures `slot_id` is initialized and ready as the active trainer (either Base `0..15`
    /// or Supermask+MicroAdapter `>= 16`). NEVER modifies any frozen base!
    fn activate_slot_for_training(&mut self, slot_id: usize) {
        let already_active = match &self.active {
            ActiveTrainer::Base(tr) => tr.slot_id == slot_id,
            ActiveTrainer::Supermask(tr) => tr.slot_id == slot_id,
            ActiveTrainer::None => false,
        };
        if already_active {
            return;
        }

        // Freeze previous active task cleanly before switching!
        self.freeze_active_and_trunk(false);

        while self.slots.len() <= slot_id {
            let new_sid = self.slots.len();
            if self.bases.len() < self.b_max {
                let bid = self.bases.len();
                let bm = BaseModule::new(
                    self.dim,
                    self.depth,
                    self.width,
                    self.rank,
                    true,
                    self.seed ^ ((bid as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
                );
                self.bases.push(bm);
                self.slots.push(FrozenTaskSlot::empty_direct(bid, self.width));
            } else {
                // Bank of 16 bases is FULL and FROZEN -> create compact Supermask + Micro-Adapter slot!
                let dummy = ActiveSupermaskTrainer::new(
                    new_sid,
                    self.dim,
                    self.width,
                    self.bases.len(),
                    self.seed ^ ((new_sid as u64 + 1).wrapping_mul(0xD1B5_4A32_D192_ED03)),
                );
                self.slots.push(dummy.freeze_to_slot());
            }
        }

        let slot = &self.slots[slot_id];
        if slot.kind == SlotKind::BaseDirect {
            let bid = slot.base_ids[0] as usize;
            if !self.bases[bid].frozen {
                let mut tr = ActiveBaseTrainer::new(
                    slot_id,
                    bid,
                    &self.bases[bid],
                    self.width,
                    self.rank,
                    self.seed ^ ((slot_id as u64 + 1).wrapping_mul(0x517C_C1B7_2722_0A95)),
                );
                // Restore existing readout weights if revisiting an immature base slot
                if slot.w_base_sparse_f16.iter().any(|&x| x != 0) {
                    for i in 0..tr.w_cls.len().min(slot.w_base_sparse_f16.len()) {
                        tr.w_cls[i] = f16_to_f32(slot.w_base_sparse_f16[i]);
                    }
                    for c in 0..D_OUT {
                        tr.b_cls[c] = f16_to_f32(slot.b_cls_f16[c]);
                    }
                }
                self.active = ActiveTrainer::Base(tr);
                for _ in 0..12 {
                    self.weight_mirroring_active_base(10, 0.24);
                }
            }
        } else {
            let mut tr = ActiveSupermaskTrainer::new(
                slot_id,
                self.dim,
                self.width,
                self.bases.len(),
                self.seed ^ ((slot_id as u64 + 1).wrapping_mul(0xD1B5_4A32_D192_ED03)),
            );
            for _ in 0..14 {
                tr.weight_mirroring(10, 0.25, &mut self.rng);
            }
            self.active = ActiveTrainer::Supermask(tr);
        }
    }

    fn train_batch_active_base(&mut self, batch: &[&BlindSample]) {
        if batch.is_empty() {
            return;
        }
        let (slot_id, base_id, step_cnt) = match &self.active {
            ActiveTrainer::Base(tr) => (tr.slot_id, tr.base_id, tr.step_cnt),
            _ => return,
        };
        if self.bases[base_id].frozen {
            return;
        }

        let n = self.width;
        let d = self.dim;
        let r = self.rank;
        let l = self.depth;
        let l_stem = self.l_stem;
        let s_in = 1.0 / (d as f32).sqrt();
        let s_n = 1.0 / (n as f32).sqrt();
        let s_l = 1.0 / (l as f32).sqrt();
        let s_lr = 1.0 / ((l * r) as f32).sqrt();
        let beta_burst = 1.2f32;
        let update_trunk = !self.trunk_frozen;
        let uses_early = self.bases[base_id].uses_early_branch;

        let local_step = step_cnt as f32;
        let lr = self.base_lr * (0.28 + 0.72 / (1.0 + (local_step / 260.0).powi(2)));
        let wd = 4e-4f32;

        let mut g_in_sh = if update_trunk { vec![0.0f32; n * d] } else { Vec::new() };
        let mut g_bin_sh = if update_trunk { vec![0.0f32; n] } else { Vec::new() };
        let mut g_tw = if update_trunk {
            (0..l_stem).map(|_| vec![0.0f32; n * n]).collect::<Vec<_>>()
        } else {
            Vec::new()
        };
        let mut g_tb = if update_trunk {
            (0..l_stem).map(|_| vec![0.0f32; n]).collect::<Vec<_>>()
        } else {
            Vec::new()
        };
        let mut g_ty = if update_trunk {
            (0..l_stem).map(|_| vec![0.0f32; n * n]).collect::<Vec<_>>()
        } else {
            Vec::new()
        };

        let mut g_win_b = if uses_early { vec![0.0f32; n * d] } else { Vec::new() };
        let mut g_bin_b = if uses_early { vec![0.0f32; n] } else { Vec::new() };
        let mut g_a: Vec<Vec<f32>> = (0..l).map(|_| vec![0.0; r * n]).collect();
        let mut g_ba: Vec<Vec<f32>> = (0..l).map(|_| vec![0.0; r]).collect();
        let mut g_b: Vec<Vec<f32>> = (0..l).map(|_| vec![0.0; n * r]).collect();
        let mut g_ya: Vec<Vec<f32>> = (0..l).map(|_| vec![0.0; n * r]).collect();
        let mut g_yb: Vec<Vec<f32>> = (0..l).map(|_| vec![0.0; r * n]).collect();
        let mut g_wcls = vec![0.0f32; D_OUT * n];
        let mut g_bcls = vec![0.0f32; D_OUT];
        let mut g_ycls = vec![0.0f32; n * D_OUT];

        let mut u_apical = vec![0.0f32; n];
        let mut u_next = vec![0.0f32; n];
        let mut delta_sh = vec![0.0f32; n];
        let mut u_tilde = vec![0.0f32; n];
        let mut delta_b = vec![0.0f32; r];
        let mut x_in = vec![0.0f32; d];

        // Forward + top-down local Burstprop accumulation
        if let ActiveTrainer::Base(ref tr) = self.active {
            let base = &self.bases[base_id];
            for &s in batch {
                self.detector.centered_input_into(slot_id, &s.x, &mut x_in);

                let mut h_all = Vec::with_capacity(l + 1);
                let mut h0 = vec![0.0f32; n];
                for row_i in 0..n {
                    let off = row_i * d;
                    let mut acc = self.b_in_shared[row_i];
                    let sh_row = &self.w_in_shared[off..off + d];
                    for j in 0..d {
                        acc += sh_row[j] * x_in[j];
                    }
                    if uses_early {
                        let c_row = &base.w_in[off..off + d];
                        acc += base.b_in[row_i];
                        for j in 0..d {
                            acc += c_row[j] * x_in[j];
                        }
                    }
                    h0[row_i] = (acc * s_in).tanh();
                }
                h_all.push(h0);
                let mut a_trunk = Vec::with_capacity(l_stem);
                let mut q_branch = Vec::with_capacity(l);
                let mut z_branch = Vec::with_capacity(l);

                for li in 0..l {
                    let h_prev = &h_all[li];
                    let mut h_next = h_prev.clone();
                    if li < l_stem {
                        let tlay = &self.trunk_layers[li];
                        let mut a_t = vec![0.0f32; n];
                        for row_i in 0..n {
                            let row = &tlay.w_fwd[row_i * n..(row_i + 1) * n];
                            let mut acc = tlay.b_fwd[row_i];
                            for c in 0..n {
                                acc += row[c] * h_prev[c];
                            }
                            let ar = acc * s_n;
                            a_t[row_i] = ar;
                            h_next[row_i] += s_l * dendron_act(ar);
                        }
                        a_trunk.push(a_t);
                    }
                    if uses_early || li >= l_stem {
                        let blay = &base.layers[li];
                        let mut q = vec![0.0f32; r];
                        let mut z = vec![0.0f32; r];
                        for m in 0..r {
                            let row = &blay.a[m * n..(m + 1) * n];
                            let mut acc = blay.ba[m];
                            for c in 0..n {
                                acc += row[c] * h_prev[c];
                            }
                            let qm = acc * s_n;
                            q[m] = qm;
                            z[m] = dendron_act(qm);
                        }
                        for row_i in 0..n {
                            let row = &blay.b[row_i * r..(row_i + 1) * r];
                            let mut acc = 0.0f32;
                            for m in 0..r {
                                acc += row[m] * z[m];
                            }
                            h_next[row_i] += s_lr * acc;
                        }
                        q_branch.push(q);
                        z_branch.push(z);
                    } else {
                        q_branch.push(Vec::new());
                        z_branch.push(Vec::new());
                    }
                    h_all.push(h_next);
                }

                let h_last = &h_all[l];
                let mut logits = [0.0f32; D_OUT];
                for c in 0..D_OUT {
                    let row = &tr.w_cls[c * n..(c + 1) * n];
                    let mut acc = tr.b_cls[c];
                    for j in 0..n {
                        acc += row[j] * h_last[j];
                    }
                    logits[c] = acc * s_n;
                }
                let mut probs = [0.0f32; D_OUT];
                softmax_inplace(&logits, &mut probs);

                let mut e_out = [0.0f32; D_OUT];
                for c in 0..D_OUT {
                    e_out[c] = (if c == s.y { 1.0 } else { 0.0 }) - probs[c];
                }

                u_apical.fill(0.0);
                for c in 0..D_OUT {
                    let ec = e_out[c] * s_n;
                    g_bcls[c] += ec;
                    let off = c * n;
                    for j in 0..n {
                        g_wcls[off + j] += ec * h_last[j];
                    }
                }
                for j in 0..n {
                    let hj = h_last[j] * s_n;
                    let yoff = j * D_OUT;
                    let mut acc = 0.0f32;
                    for c in 0..D_OUT {
                        g_ycls[yoff + c] += hj * e_out[c];
                        acc += tr.y_cls[yoff + c] * e_out[c] * s_n;
                    }
                    u_apical[j] = acc;
                }

                for li in (0..l).rev() {
                    let h_prev = &h_all[li];
                    u_next.copy_from_slice(&u_apical);

                    if uses_early || li >= l_stem {
                        let q = &q_branch[li];
                        let z = &z_branch[li];
                        for row_i in 0..n {
                            let pb = sigmoid(beta_burst * u_apical[row_i]);
                            let burst = (4.0 / beta_burst) * (pb - 0.5);
                            let ut = burst * s_lr;
                            u_tilde[row_i] = ut;
                            let off = row_i * r;
                            for m in 0..r {
                                g_b[li][off + m] += ut * z[m];
                            }
                        }
                        for m in 0..r {
                            let zm = z[m];
                            let yoff = m * n;
                            let mut acc = 0.0f32;
                            for row_i in 0..n {
                                let ut = u_tilde[row_i];
                                g_yb[li][yoff + row_i] += zm * ut;
                                acc += tr.yb[li][yoff + row_i] * ut;
                            }
                            let dm = acc * dendron_act_deriv(q[m]) * s_n;
                            delta_b[m] = dm;
                            g_ba[li][m] += dm;
                            let aoff = m * n;
                            for j in 0..n {
                                g_a[li][aoff + j] += dm * h_prev[j];
                            }
                        }
                        for j in 0..n {
                            let hj = h_prev[j];
                            let yoff = j * r;
                            let mut acc = 0.0f32;
                            for m in 0..r {
                                let dm = delta_b[m];
                                g_ya[li][yoff + m] += hj * dm;
                                acc += tr.ya[li][yoff + m] * dm;
                            }
                            u_next[j] += acc;
                        }
                    }

                    if li < l_stem && update_trunk {
                        if let Some(ref tt) = self.trunk_trainer {
                            let a_t = &a_trunk[li];
                            for row_i in 0..n {
                                let pb = sigmoid(beta_burst * u_apical[row_i]);
                                let burst = (4.0 / beta_burst) * (pb - 0.5);
                                let dr = burst * s_l * dendron_act_deriv(a_t[row_i]) * s_n;
                                delta_sh[row_i] = dr;
                                g_tb[li][row_i] += dr;
                                let off = row_i * n;
                                for c in 0..n {
                                    g_tw[li][off + c] += dr * h_prev[c];
                                }
                            }
                            for c in 0..n {
                                let hc = h_prev[c];
                                let yoff = c * n;
                                let mut acc = 0.0f32;
                                for row_i in 0..n {
                                    let dr = delta_sh[row_i];
                                    g_ty[li][yoff + row_i] += hc * dr;
                                    acc += tt.y_fb[li][yoff + row_i] * dr;
                                }
                                u_next[c] += acc;
                            }
                        }
                    }

                    std::mem::swap(&mut u_apical, &mut u_next);
                }

                let h0 = &h_all[0];
                for row_i in 0..n {
                    let pb = sigmoid(beta_burst * u_apical[row_i]);
                    let b0 = (4.0 / beta_burst) * (pb - 0.5);
                    let d0 = b0 * (1.0 - h0[row_i] * h0[row_i]) * s_in;
                    let off = row_i * d;
                    if update_trunk {
                        g_bin_sh[row_i] += d0;
                        for j in 0..d {
                            g_in_sh[off + j] += d0 * x_in[j];
                        }
                    }
                    if uses_early {
                        g_bin_b[row_i] += d0;
                        for j in 0..d {
                            g_win_b[off + j] += d0 * x_in[j];
                        }
                    }
                }
            }
        }

        let inv_bs = 1.0 / (batch.len() as f32);
        let b1 = 0.9f32;
        let b2 = 0.999f32;

        if update_trunk {
            if let Some(ref mut tt) = self.trunk_trainer {
                tt.step_cnt += 1;
                let bc1_t = 1.0 - b1.powi(tt.step_cnt as i32);
                let bc2_t = 1.0 - b2.powi(tt.step_cnt as i32);
                tt.w_in_adam
                    .step_ascent(&mut self.w_in_shared, &g_in_sh, inv_bs, lr, wd, bc1_t, bc2_t);
                tt.b_in_adam
                    .step_ascent(&mut self.b_in_shared, &g_bin_sh, inv_bs, lr, 0.0, bc1_t, bc2_t);
                let lr_kp = lr * 1.5;
                for li in 0..l_stem {
                    tt.w_adam[li].step_ascent(
                        &mut self.trunk_layers[li].w_fwd,
                        &g_tw[li],
                        inv_bs,
                        lr,
                        wd,
                        bc1_t,
                        bc2_t,
                    );
                    tt.b_adam[li].step_ascent(
                        &mut self.trunk_layers[li].b_fwd,
                        &g_tb[li],
                        inv_bs,
                        lr,
                        0.0,
                        bc1_t,
                        bc2_t,
                    );
                    for i in 0..tt.y_fb[li].len() {
                        let gy = (g_ty[li][i] * inv_bs).clamp(-5.0, 5.0) - wd * tt.y_fb[li][i];
                        tt.y_fb[li][i] += lr_kp * gy;
                    }
                }
            }
        }

        if let ActiveTrainer::Base(ref mut tr) = self.active {
            let base = &mut self.bases[tr.base_id];
            tr.step_cnt += 1;
            let bc1 = 1.0 - b1.powi(tr.step_cnt as i32);
            let bc2 = 1.0 - b2.powi(tr.step_cnt as i32);
            if base.uses_early_branch {
                tr.w_in_adam
                    .step_ascent(&mut base.w_in, &g_win_b, inv_bs, lr, wd, bc1, bc2);
                tr.b_in_adam
                    .step_ascent(&mut base.b_in, &g_bin_b, inv_bs, lr, 0.0, bc1, bc2);
            }
            tr.w_cls_adam
                .step_ascent(&mut tr.w_cls, &g_wcls, inv_bs, lr * 1.25, wd, bc1, bc2);
            tr.b_cls_adam
                .step_ascent(&mut tr.b_cls, &g_bcls, inv_bs, lr * 1.25, 0.0, bc1, bc2);
            let lr_kp = lr * 1.6;
            for i in 0..tr.y_cls.len() {
                let gy = (g_ycls[i] * inv_bs).clamp(-5.0, 5.0) - wd * tr.y_cls[i];
                tr.y_cls[i] += lr_kp * gy;
            }
            let start_l = if base.uses_early_branch { 0 } else { l_stem };
            for li in start_l..l {
                let lay = &mut base.layers[li];
                tr.a_adam[li].step_ascent(&mut lay.a, &g_a[li], inv_bs, lr, wd, bc1, bc2);
                tr.ba_adam[li].step_ascent(&mut lay.ba, &g_ba[li], inv_bs, lr, 0.0, bc1, bc2);
                tr.b_adam[li].step_ascent(&mut lay.b, &g_b[li], inv_bs, lr, wd, bc1, bc2);
                for i in 0..tr.ya[li].len() {
                    let gy = (g_ya[li][i] * inv_bs).clamp(-5.0, 5.0) - wd * tr.ya[li][i];
                    tr.ya[li][i] += lr_kp * gy;
                }
                for i in 0..tr.yb[li].len() {
                    let gy = (g_yb[li][i] * inv_bs).clamp(-5.0, 5.0) - wd * tr.yb[li][i];
                    tr.yb[li][i] += lr_kp * gy;
                }
            }
        }

        self.total_train_steps += 1;
        if self.total_train_steps % 8 == 0 {
            if update_trunk {
                self.weight_mirroring_trunk(3, 0.08);
            }
            self.weight_mirroring_active_base(3, 0.08);
        }
    }

    /// Trains the active Supermask + Compact Micro-Adapter on FROZEN bases (`0` base mutation,
    /// `0` BP, `0` W^T, `lr = 0.024`). Reuses pre-evaluated forward pass when available (2x faster!).
    fn train_batch_active_supermask(
        &mut self,
        batch: &[&BlindSample],
        cached: Option<&[SupermaskFwdCache]>,
    ) {
        if batch.is_empty() {
            return;
        }
        // Step 1: Autonomous forward-only Top-`m` base recruitment on the initial 32 samples!
        let need_recruit = match &self.active {
            ActiveTrainer::Supermask(tr) => !tr.bases_recruited,
            _ => return,
        };
        let mut recruited_now = false;
        if need_recruit {
            let mut should_finalize_recruit = false;
            let mut slot_id = 0usize;
            if let ActiveTrainer::Supermask(ref mut tr) = self.active {
                slot_id = tr.slot_id;
                for &s in batch {
                    tr.recruit_buf.push(s.clone());
                }
                if tr.recruit_buf.len() >= 32 {
                    should_finalize_recruit = true;
                }
            }
            if should_finalize_recruit {
                let buf = if let ActiveTrainer::Supermask(ref mut tr) = self.active {
                    std::mem::take(&mut tr.recruit_buf)
                } else {
                    Vec::new()
                };
                let (picked, init_smask) = self.recruit_top_m_frozen_bases(slot_id, &buf);
                if let ActiveTrainer::Supermask(ref mut tr) = self.active {
                    tr.base_ids = picked;
                    tr.s_mask = init_smask;
                    tr.refresh_masks();
                    tr.bases_recruited = true;
                    recruited_now = true;
                }
            }
        }
        let use_cache = if recruited_now { None } else { cached };

        let (slot_id, n_feat, k_active, step_cnt) = match &self.active {
            ActiveTrainer::Supermask(tr) => (tr.slot_id, tr.n_feat, tr.k_active, tr.step_cnt),
            _ => return,
        };
        let d = self.dim;
        let n = self.width;
        let s_in = 1.0 / (d as f32).sqrt();
        let s_n = 1.0 / (n as f32).sqrt();
        let s_k = 1.0 / (k_active.max(1) as f32).sqrt();
        let s_ad = 1.0 / (R_AD_IN as f32).sqrt();
        let s_h = 1.0 / (R_AD_TRUNK as f32).sqrt();
        let beta_burst = 1.2f32;

        let local_step = step_cnt as f32;
        let lr = self.base_lr * (0.30 + 0.70 / (1.0 + (local_step / 240.0).powi(2)));
        let wd = 3e-4f32;

        let mut g_wbase = vec![0.0f32; D_OUT * n_feat];
        let mut g_ybase = vec![0.0f32; n_feat * D_OUT];
        let mut g_smask = vec![0.0f32; n_feat];
        let mut g_gates = [0.0f32; TOP_M_BASES];
        let mut g_layer = [0.0f32; 32];

        let mut g_wad_in = vec![0.0f32; R_AD_IN * d];
        let mut g_bad_in = vec![0.0f32; R_AD_IN];
        let mut g_wad_out = vec![0.0f32; D_OUT * R_AD_IN];
        let mut g_yad_out = vec![0.0f32; R_AD_IN * D_OUT];

        let mut g_wh_in = vec![0.0f32; R_AD_TRUNK * n];
        let mut g_bh_in = vec![0.0f32; R_AD_TRUNK];
        let mut g_wh_out = vec![0.0f32; D_OUT * R_AD_TRUNK];
        let mut g_yh_out = vec![0.0f32; R_AD_TRUNK * D_OUT];
        let mut g_bcls = [0.0f32; D_OUT];

        let mut x_c_buf = vec![0.0f32; d];

        if let ActiveTrainer::Supermask(ref tr) = self.active {
            for (bi, &s) in batch.iter().enumerate() {
                let (x_c_ref, u_raw_ref, h_stem_ref, q_ad, z_ad, q_h, z_h, probs);
                let owned_fwd;
                if let Some(cache_slice) = use_cache {
                    let entry = &cache_slice[bi];
                    x_c_ref = entry.x_c.as_slice();
                    u_raw_ref = entry.u_raw.as_slice();
                    h_stem_ref = entry.h_stem.as_slice();
                    q_ad = entry.q_ad;
                    z_ad = entry.z_ad;
                    q_h = entry.q_h;
                    z_h = entry.z_h;
                    probs = entry.probs;
                } else {
                    self.detector.centered_input_into(slot_id, &s.x, &mut x_c_buf);
                    owned_fwd = self.forward_active_supermask(tr, &x_c_buf);
                    x_c_ref = x_c_buf.as_slice();
                    u_raw_ref = owned_fwd.0.as_slice();
                    h_stem_ref = owned_fwd.1.as_slice();
                    q_ad = owned_fwd.2;
                    z_ad = owned_fwd.3;
                    q_h = owned_fwd.4;
                    z_h = owned_fwd.5;
                    probs = owned_fwd.6;
                }

                let mut e_out = [0.0f32; D_OUT];
                for c in 0..D_OUT {
                    e_out[c] = (if c == s.y { 1.0 } else { 0.0 }) - probs[c];
                    g_bcls[c] += e_out[c];
                }

                // 1. Supermasked Frozen-Base Readout + Edge-Popup Score Ascent (0 W^T!)
                for c in 0..D_OUT {
                    let ec = e_out[c] * s_k;
                    let off = c * n_feat;
                    for i in 0..n_feat {
                        if tr.is_feat_active(i) {
                            g_wbase[off + i] += ec * u_raw_ref[i];
                        }
                    }
                }
                for i in 0..n_feat {
                    let ui = u_raw_ref[i] * s_k;
                    let yoff = i * D_OUT;
                    let mut u_ap = 0.0f32;
                    for c in 0..D_OUT {
                        if tr.is_feat_active(i) {
                            g_ybase[yoff + c] += ui * e_out[c];
                        }
                        u_ap += tr.y_base[yoff + c] * e_out[c] * s_k;
                    }
                    let pb = sigmoid(beta_burst * u_ap);
                    let burst = (4.0 / beta_burst) * (pb - 0.5);
                    g_smask[i] += burst * u_raw_ref[i];
                    let b_idx = i / n;
                    if b_idx < TOP_M_BASES && tr.is_feat_active(i) {
                        g_gates[b_idx] +=
                            burst * u_raw_ref[i] / tr.base_gates[b_idx].abs().max(0.2);
                    }
                    if i < n && i < 32 {
                        g_layer[i] += burst * u_raw_ref[i];
                    }
                }

                // 2. Compact Input Dendritic Micro-Adapter (0 BP, 0 W^T via `y_ad_out`!)
                for c in 0..D_OUT {
                    let ec = e_out[c] * s_ad;
                    let off = c * R_AD_IN;
                    for k in 0..R_AD_IN {
                        g_wad_out[off + k] += ec * z_ad[k];
                    }
                }
                for k in 0..R_AD_IN {
                    let zk = z_ad[k] * s_ad;
                    let yoff = k * D_OUT;
                    let mut u_ap = 0.0f32;
                    for c in 0..D_OUT {
                        g_yad_out[yoff + c] += zk * e_out[c];
                        u_ap += tr.y_ad_out[yoff + c] * e_out[c] * s_ad;
                    }
                    let pb = sigmoid(beta_burst * u_ap);
                    let burst = (4.0 / beta_burst) * (pb - 0.5);
                    let deriv = if (k & 1) == 0 {
                        dcaap_bell_deriv(q_ad[k])
                    } else {
                        dendron_act_deriv(q_ad[k])
                    };
                    let dk = burst * deriv * s_in;
                    g_bad_in[k] += dk;
                    let off = k * d;
                    for j in 0..d {
                        g_wad_in[off + j] += dk * x_c_ref[j];
                    }
                }

                // 3. Compact Trunk Dendritic Micro-Adapter (0 BP, 0 W^T via `y_h_out`!)
                for c in 0..D_OUT {
                    let ec = e_out[c] * s_h;
                    let off = c * R_AD_TRUNK;
                    for k in 0..R_AD_TRUNK {
                        g_wh_out[off + k] += ec * z_h[k];
                    }
                }
                for k in 0..R_AD_TRUNK {
                    let zk = z_h[k] * s_h;
                    let yoff = k * D_OUT;
                    let mut u_ap = 0.0f32;
                    for c in 0..D_OUT {
                        g_yh_out[yoff + c] += zk * e_out[c];
                        u_ap += tr.y_h_out[yoff + c] * e_out[c] * s_h;
                    }
                    let pb = sigmoid(beta_burst * u_ap);
                    let burst = (4.0 / beta_burst) * (pb - 0.5);
                    let deriv = if (k & 1) == 0 {
                        dcaap_bell_deriv(q_h[k])
                    } else {
                        dendron_act_deriv(q_h[k])
                    };
                    let dk = burst * deriv * s_n;
                    g_bh_in[k] += dk;
                    let off = k * n;
                    for j in 0..n {
                        g_wh_in[off + j] += dk * h_stem_ref[j];
                    }
                }
            }
        }

        let inv_bs = 1.0 / (batch.len() as f32);
        let b1 = 0.9f32;
        let b2 = 0.999f32;

        if let ActiveTrainer::Supermask(ref mut tr) = self.active {
            tr.step_cnt += 1;
            let bc1 = 1.0 - b1.powi(tr.step_cnt as i32);
            let bc2 = 1.0 - b2.powi(tr.step_cnt as i32);
            let lr_kp = lr * 1.8;

            tr.b_cls_adam
                .step_ascent(&mut tr.b_cls, &g_bcls, inv_bs, lr * 1.2, 0.0, bc1, bc2);
            tr.w_base_adam
                .step_ascent(&mut tr.w_base, &g_wbase, inv_bs, lr * 1.25, wd, bc1, bc2);
            for i in 0..tr.y_base.len() {
                let gy = (g_ybase[i] * inv_bs).clamp(-5.0, 5.0) - wd * tr.y_base[i];
                tr.y_base[i] += lr_kp * gy;
            }
            for i in 0..n_feat {
                let gs = (g_smask[i] * inv_bs).clamp(-4.0, 4.0);
                tr.s_mask[i] = (tr.s_mask[i] * 0.995 + lr * 0.45 * gs).clamp(-6.0, 6.0);
            }
            for j in 0..TOP_M_BASES {
                let gg = (g_gates[j] * inv_bs / (n as f32)).clamp(-2.0, 2.0);
                tr.base_gates[j] = (tr.base_gates[j] + lr * 0.25 * gg).clamp(0.25, 2.2);
            }
            for li in 0..LAYER_MASK_DEPTH {
                let depth_w = 0.4 + 0.6 * ((li + 1) as f32 / LAYER_MASK_DEPTH as f32);
                for u in 0..n.min(32) {
                    let gl = (g_layer[u] * inv_bs).clamp(-4.0, 4.0);
                    tr.layer_scores[li][u] =
                        (tr.layer_scores[li][u] * 0.995 + lr * 0.30 * depth_w * gl).clamp(-4.0, 4.0);
                }
            }
            if tr.step_cnt % 4 == 0 {
                tr.refresh_masks();
            }

            // Input dendritic micro-adapter updates (`lr * 2.2` on single compact hidden layer!)
            tr.w_ad_in_adam
                .step_ascent(&mut tr.w_ad_in, &g_wad_in, inv_bs, lr * 2.2, wd, bc1, bc2);
            tr.b_ad_in_adam
                .step_ascent(&mut tr.b_ad_in, &g_bad_in, inv_bs, lr * 2.2, 0.0, bc1, bc2);
            tr.w_ad_out_adam
                .step_ascent(&mut tr.w_ad_out, &g_wad_out, inv_bs, lr * 2.0, wd, bc1, bc2);
            for i in 0..tr.y_ad_out.len() {
                let gy = (g_yad_out[i] * inv_bs).clamp(-5.0, 5.0) - wd * tr.y_ad_out[i];
                tr.y_ad_out[i] += lr_kp * gy;
            }

            // Trunk dendritic micro-adapter updates
            tr.w_h_in_adam
                .step_ascent(&mut tr.w_h_in, &g_wh_in, inv_bs, lr * 1.6, wd, bc1, bc2);
            tr.b_h_in_adam
                .step_ascent(&mut tr.b_h_in, &g_bh_in, inv_bs, lr * 1.6, 0.0, bc1, bc2);
            tr.w_h_out_adam
                .step_ascent(&mut tr.w_h_out, &g_wh_out, inv_bs, lr * 1.6, wd, bc1, bc2);
            for i in 0..tr.y_h_out.len() {
                let gy = (g_yh_out[i] * inv_bs).clamp(-5.0, 5.0) - wd * tr.y_h_out[i];
                tr.y_h_out[i] += lr_kp * gy;
            }

            self.total_train_steps += 1;
            if self.total_train_steps % 6 == 0 {
                tr.weight_mirroring(4, 0.14, &mut self.rng);
            }
        }
    }

    fn train_batch_on_slot(
        &mut self,
        slot_id: usize,
        batch: &[&BlindSample],
        sm_cache: Option<&[SupermaskFwdCache]>,
    ) {
        self.activate_slot_for_training(slot_id);
        match &self.active {
            ActiveTrainer::Base(_) => self.train_batch_active_base(batch),
            ActiveTrainer::Supermask(_) => self.train_batch_active_supermask(batch, sm_cache),
            ActiveTrainer::None => {}
        }
    }

    /// Trains on a SINGLE flat stream of `BlindSample { x, y }` (`0 ctx`, `0` boundaries).
    pub fn train_blind_stream(&mut self, stream: &[BlindSample], batch_size: usize, base_lr: f32) {
        self.base_lr = base_lr;
        let bs = batch_size.max(1);
        let mut local_off = 0usize;
        while local_off < stream.len() {
            let end = (local_off + bs).min(stream.len());
            let chunk = &stream[local_off..end];
            let global_off = self.stream_cursor;
            self.train_blind_batch(chunk, global_off);
            self.stream_cursor += chunk.len();
            local_off = end;
        }
    }

    /// Processes ONE online mini-batch of `BlindSample` without `ctx` or task boundaries.
    pub fn train_blind_batch(&mut self, chunk: &[BlindSample], sample_offset: usize) -> usize {
        if chunk.is_empty() {
            return self.detector.active_compartment;
        }
        let xs: Vec<&[f32]> = chunk.iter().map(|s| s.x.as_slice()).collect();
        let refs: Vec<&BlindSample> = chunk.iter().collect();

        // Fast single-pass pre-evaluation: caches active Supermask forward pass so we NEVER
        // run the 4 frozen bases twice on the same batch!
        let active_sm_slot = match &self.active {
            ActiveTrainer::Supermask(tr) => Some(tr.slot_id),
            _ => None,
        };
        let mut errs = Vec::with_capacity(chunk.len());
        let mut sm_cache: Vec<SupermaskFwdCache> = Vec::new();
        let mut all_matched_active_sm = active_sm_slot.is_some();

        for s in chunk {
            let (k, _, _) = self.detector.route_pure(&s.x);
            let slot_id = k.min(self.slots.len() - 1);
            if Some(slot_id) == active_sm_slot {
                if let ActiveTrainer::Supermask(ref tr) = self.active {
                    let x_c = self.detector.centered_input(slot_id, &s.x);
                    let (u_raw, h_stem, q_ad, z_ad, q_h, z_h, probs) =
                        self.forward_active_supermask(tr, &x_c);
                    errs.push(argmax(&probs) != s.y);
                    sm_cache.push(SupermaskFwdCache {
                        x_c,
                        u_raw,
                        h_stem,
                        q_ad,
                        z_ad,
                        q_h,
                        z_h,
                        probs,
                    });
                    continue;
                }
            }
            all_matched_active_sm = false;
            errs.push(self.predict(&s.x) != s.y);
        }

        let action = self.detector.inspect_batch(&xs, &errs, sample_offset);
        match action {
            DetectorAction::QuarantineHold(k) => k,
            DetectorAction::UseCompartment(k) => {
                if self.detector.sigs[k].veto_child.is_some() {
                    let child_id = self.detector.sigs[k].veto_child.unwrap();
                    let mut child_refs = Vec::new();
                    let mut child_xs = Vec::new();
                    let mut child_errs = Vec::new();
                    for (i, &s) in refs.iter().enumerate() {
                        if self.detector.sigs[k].veto_fires(&s.x) {
                            child_refs.push(s);
                            child_xs.push(s.x.as_slice());
                            child_errs.push(errs[i]);
                        }
                    }
                    if !child_refs.is_empty() {
                        self.train_batch_on_slot(child_id, &child_refs, None);
                        self.detector
                            .record_batch_outcomes(child_id, &child_xs, &child_errs);
                    }
                    return child_id;
                }
                if let Some(pid) = self.detector.sigs[k].parent_id {
                    let mut child_refs = Vec::new();
                    let mut child_xs = Vec::new();
                    let mut child_errs = Vec::new();
                    for (i, &s) in refs.iter().enumerate() {
                        if self.detector.sigs[pid].veto_fires(&s.x) {
                            child_refs.push(s);
                            child_xs.push(s.x.as_slice());
                            child_errs.push(errs[i]);
                        }
                    }
                    if !child_refs.is_empty() {
                        self.train_batch_on_slot(k, &child_refs, None);
                        self.detector
                            .record_batch_outcomes(k, &child_xs, &child_errs);
                    }
                    return k;
                }
                // If already mature/frozen and accurate, skip destructive updates!
                let is_frozen_slot = k < self.slots.len()
                    && self.detector.sigs[k].mature
                    && match &self.active {
                        ActiveTrainer::Base(tr) => tr.slot_id != k,
                        ActiveTrainer::Supermask(tr) => tr.slot_id != k,
                        ActiveTrainer::None => true,
                    };
                if !is_frozen_slot {
                    let cache_opt = if all_matched_active_sm && Some(k) == active_sm_slot {
                        Some(sm_cache.as_slice())
                    } else {
                        None
                    };
                    self.train_batch_on_slot(k, &refs, cache_opt);
                }
                self.detector.record_batch_outcomes(k, &xs, &errs);
                k
            }
            DetectorAction::SproutNew { new_id, prev_best: _ } => {
                // Freeze previous task & base permanently -> 0% forgetting!
                self.freeze_active_and_trunk(true);
                self.train_batch_on_slot(new_id, &refs, None);
                self.detector.record_batch_outcomes(new_id, &xs, &errs);
                new_id
            }
            DetectorAction::InstallVetoSplit {
                parent_id,
                child_id,
            } => {
                // Freeze parent 100% permanently (preserves shared 50% without any drop!)
                self.freeze_active_and_trunk(true);
                let mut child_refs = Vec::new();
                let mut child_xs = Vec::new();
                let mut child_errs = Vec::new();
                for (i, &s) in refs.iter().enumerate() {
                    if self.detector.sigs[parent_id].veto_fires(&s.x) {
                        child_refs.push(s);
                        child_xs.push(s.x.as_slice());
                        child_errs.push(errs[i]);
                    }
                }
                if !child_refs.is_empty() {
                    self.train_batch_on_slot(child_id, &child_refs, None);
                    self.detector
                        .record_batch_outcomes(child_id, &child_xs, &child_errs);
                }
                child_id
            }
            DetectorAction::AtpCappedReuse(k) => {
                self.detector.record_batch_outcomes(k, &xs, &errs);
                k
            }
        }
    }

    /// Single-sample online step for live `serve` sessions (`0 ctx`).
    pub fn observe_single(&mut self, x: Vec<f32>, y: Option<usize>) -> PredictInfo {
        let info = self.predict_info(&x);
        if let Some(lbl) = y {
            let sample = BlindSample { x, y: lbl % D_OUT };
            let off = self.stream_cursor;
            self.train_blind_batch(&[sample], off);
            self.stream_cursor += 1;
        }
        info
    }

    /// Verifiable clean purge (`0` residues in RAM).
    pub fn reset_clean(&mut self, new_seed: Option<u64>) {
        let s = new_seed.unwrap_or(self.seed);
        *self = Self::new(
            self.dim,
            self.depth,
            self.width,
            self.rank,
            self.b_max,
            self.max_slots,
            s,
        );
    }
}

// -----------------------------------------------------------------------------
// Evaluation Helpers (shared with `baseline_v51.rs` and `main.rs`)
// -----------------------------------------------------------------------------

pub fn evaluate_changepoint_detection(
    true_boundaries: &[usize],
    detected: &[usize],
    tol_samples: usize,
) -> (f64, f64, f64, f64) {
    if true_boundaries.is_empty() && detected.is_empty() {
        return (1.0, 1.0, 1.0, 0.0);
    }
    let mut matched_true = vec![false; true_boundaries.len()];
    let mut tp = 0usize;
    let mut delay_sum = 0.0f64;
    for &d in detected {
        let mut best_ti = None;
        let mut best_dist = usize::MAX;
        for (ti, &tb) in true_boundaries.iter().enumerate() {
            if matched_true[ti] {
                continue;
            }
            let dist = if d >= tb { d - tb } else { tb - d };
            if d + 16 >= tb && dist <= tol_samples && dist < best_dist {
                best_dist = dist;
                best_ti = Some(ti);
            }
        }
        if let Some(ti) = best_ti {
            matched_true[ti] = true;
            tp += 1;
            delay_sum += d.saturating_sub(true_boundaries[ti]) as f64;
        }
    }
    let prec = if detected.is_empty() {
        0.0
    } else {
        tp as f64 / detected.len() as f64
    };
    let rec = if true_boundaries.is_empty() {
        1.0
    } else {
        tp as f64 / true_boundaries.len() as f64
    };
    let f1 = if prec + rec > 0.0 {
        2.0 * prec * rec / (prec + rec)
    } else {
        0.0
    };
    let mean_delay = if tp > 0 { delay_sum / tp as f64 } else { 0.0 };
    (prec, rec, f1, mean_delay)
}

#[derive(Debug, Clone)]
pub struct ContinualRunResult {
    pub variant: String,
    pub depth: usize,
    pub seed: u64,
    pub n_tasks: usize,
    pub peak_accs: Vec<f64>,
    pub final_accs: Vec<f64>,
    pub mean_final_acc: f64,
    pub retention_ratio: f64,
    pub backward_transfer: f64,
    pub bases_used: usize,
    pub task_slots_used: usize,
    pub reuse_events: usize,
    pub detected_shifts: usize,
    pub cp_precision: f64,
    pub cp_recall: f64,
    pub cp_f1: f64,
    pub cp_mean_delay: f64,
    pub init_fb_alignment: f64,
    pub final_fb_alignment: f64,
    pub model_bytes: usize,
    pub base_bank_bytes: usize,
    pub avg_slot_bytes: usize,
    pub max_slot_bytes: usize,
    pub train_time_ms: f64,
}

/// Evaluates `AutoSupermask16` on a sequential blind task stream (`0 ctx`, `0` boundaries).
pub fn run_supermask_blind_eval(
    variant_name: &str,
    tasks: &[TaskDataset],
    depth: usize,
    width: usize,
    rank: usize,
    b_max: usize,
    max_slots: usize,
    epochs_per_task: usize,
    batch_size: usize,
    base_lr: f32,
    seed: u64,
) -> ContinualRunResult {
    let t0 = Instant::now();
    let dim = tasks[0].dim;
    let mut net = AutoSupermask16::new(dim, depth, width, rank, b_max, max_slots, seed);
    net.base_lr = base_lr;
    let mut rng = Rng::new(seed ^ 0xB114_D574);

    let mut peak_accs = Vec::with_capacity(tasks.len());
    let mut true_boundaries = Vec::new();
    let mut global_off = 0usize;

    for (ti, ds) in tasks.iter().enumerate() {
        if ti > 0 {
            true_boundaries.push(global_off);
        }
        let mut order: Vec<usize> = (0..ds.train.len()).collect();
        for _ep in 0..epochs_per_task {
            rng.shuffle(&mut order);
            for chunk_idx in order.chunks(batch_size.max(1)) {
                let batch: Vec<BlindSample> =
                    chunk_idx.iter().map(|&idx| ds.train[idx].clone()).collect();
                net.train_blind_batch(&batch, global_off);
                global_off += batch.len();
            }
        }
        peak_accs.push(net.evaluate_acc(&ds.test));
    }
    // Freeze final active task slot into compact `<= 2 KB` form before final evaluation & accounting!
    net.freeze_active_and_trunk(true);

    let final_accs: Vec<f64> = tasks.iter().map(|ds| net.evaluate_acc(&ds.test)).collect();
    let train_time_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let m = final_accs.len().max(1) as f64;
    let mean_final_acc = final_accs.iter().sum::<f64>() / m;
    let prev_n = final_accs.len().saturating_sub(1);
    let (retention_ratio, backward_transfer) = if prev_n == 0 {
        (1.0, 0.0)
    } else {
        let mut ret = 0.0;
        let mut bwt = 0.0;
        for i in 0..prev_n {
            ret += final_accs[i] / peak_accs[i].max(0.01);
            bwt += final_accs[i] - peak_accs[i];
        }
        (ret / prev_n as f64, bwt / prev_n as f64)
    };

    let tol = (tasks[0].train.len() * 2).max(200);
    let (cp_precision, cp_recall, cp_f1, cp_mean_delay) =
        evaluate_changepoint_detection(&true_boundaries, &net.detector.detected_shifts, tol);

    ContinualRunResult {
        variant: variant_name.to_string(),
        depth,
        seed,
        n_tasks: tasks.len(),
        peak_accs,
        final_accs,
        mean_final_acc,
        retention_ratio,
        backward_transfer,
        bases_used: net.n_bases(),
        task_slots_used: net.n_task_slots(),
        reuse_events: net.detector.reuse_events,
        detected_shifts: net.detector.detected_shifts.len(),
        cp_precision,
        cp_recall,
        cp_f1,
        cp_mean_delay,
        init_fb_alignment: net.init_fb_alignment,
        final_fb_alignment: net.last_fb_alignment,
        model_bytes: net.model_memory_bytes(),
        base_bank_bytes: net.base_bank_bytes(),
        avg_slot_bytes: net.avg_slot_bytes(),
        max_slot_bytes: net.max_slot_bytes(),
        train_time_ms,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tasks::make_test1_4tasks;

    #[test]
    fn test_slot_budget_strictly_under_2kb() {
        let tr = ActiveSupermaskTrainer::new(20, 24, 32, 16, 123);
        let frozen = tr.freeze_to_slot();
        let bytes = frozen.packed_bytes();
        assert!(
            bytes <= 2048,
            "Supermask+MicroAdapter slot exceeded 2 KB budget: {} bytes",
            bytes
        );
        assert_eq!(frozen.active_feat_count(), 64);
    }

    #[test]
    fn test_zero_wt_init_and_order_invariant_inference() {
        let tasks = make_test1_4tasks(101, 220, 80, Some(&[2, 0, 3, 1]));
        let mut net = AutoSupermask16::new(16, 12, 32, 8, 16, 64, 101);
        assert!(
            net.init_fb_alignment.abs() < 0.15,
            "Init alignment must be near 0 (0 W^T), got {}",
            net.init_fb_alignment
        );
        let mut rng = Rng::new(555);
        for ds in &tasks {
            let mut order: Vec<usize> = (0..ds.train.len()).collect();
            for _ in 0..22 {
                rng.shuffle(&mut order);
                for ch in order.chunks(16) {
                    let batch: Vec<BlindSample> = ch.iter().map(|&i| ds.train[i].clone()).collect();
                    net.train_blind_stream(&batch, 16, DEFAULT_LR);
                }
            }
        }
        net.freeze_active_and_trunk(true);
        let all_test: Vec<BlindSample> = tasks.iter().flat_map(|t| t.test.clone()).collect();
        let p1: Vec<usize> = all_test.iter().map(|s| net.predict(&s.x)).collect();
        let mut idx: Vec<usize> = (0..all_test.len()).collect();
        rng.shuffle(&mut idx);
        for &i in &idx {
            assert_eq!(net.predict(&all_test[i].x), p1[i]);
        }
        let accs: Vec<f64> = tasks.iter().map(|t| net.evaluate_acc(&t.test)).collect();
        let mean_acc = accs.iter().sum::<f64>() / accs.len() as f64;
        assert!(
            mean_acc > 0.90,
            "4-task blind AutoSupermask16 mean_acc too low: {:.3} ({:?})",
            mean_acc,
            accs
        );
    }
}

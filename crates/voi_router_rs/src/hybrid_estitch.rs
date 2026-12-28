//! Glypton 5.2 · HybridDendron (`lr = 0.024`, 0 Backprop, 0 `W^T`)
//! + REAL Physical E-Stitch Inference Acceleration (`16 -> 4` actual hops in memory!)
//! + Zero-allocation boundary state export for direct `E-Stitch -> μPC` Warm-Start
//!   and lightweight prototype OOD statistics for Epistemic vs. Aleatoric VoI gating.

use std::hint::black_box;
use std::time::Instant;

use crate::rng::{
    argmax, argmax_and_margin, cosine_wt_y, dendron_act, dendron_act_deriv, normalized_entropy,
    sigmoid, softmax_inplace, total_variation_dist, Rng,
};
use crate::tasks::{Dataset, Sample, D_IN, D_OUT};

#[derive(Debug, Clone)]
struct AdamParam {
    w: Vec<f32>,
    m: Vec<f32>,
    v: Vec<f32>,
}

impl AdamParam {
    fn new(w: Vec<f32>) -> Self {
        let len = w.len();
        Self {
            w,
            m: vec![0.0; len],
            v: vec![0.0; len],
        }
    }

    fn apply_ascent(&mut self, grad: &[f32], inv_bs: f32, lr: f32, wd: f32, bc1: f32, bc2: f32) {
        let b1 = 0.9f32;
        let b2 = 0.999f32;
        let eps = 1e-8f32;
        for i in 0..self.w.len() {
            let g_raw = (grad[i] * inv_bs).clamp(-5.0, 5.0);
            if g_raw == 0.0 {
                continue;
            }
            let gi = g_raw - wd * self.w[i];
            self.m[i] = b1 * self.m[i] + (1.0 - b1) * gi;
            self.v[i] = b2 * self.v[i] + (1.0 - b2) * gi * gi;
            self.w[i] += lr * (self.m[i] / bc1) / ((self.v[i] / bc2).sqrt() + eps);
        }
    }
}

#[derive(Debug, Clone)]
struct HybridLayer {
    w_fwd: AdamParam, // [N * N]
    b_fwd: AdamParam, // [N]
    y_fb: Vec<f32>,   // [N * N] strictly separate feedback matrix (0 W^T!)
}

#[derive(Debug, Clone)]
struct AuxHead {
    layer_idx: usize,
    w_cls: AdamParam, // [D_OUT * N]
    b_cls: AdamParam, // [D_OUT]
    y_cls: Vec<f32>,  // [N * D_OUT] strictly separate!
}

#[derive(Debug, Clone)]
struct EStitchShortcut {
    start_idx: usize,
    end_idx: usize,
    mid_dim: usize,
    w1: AdamParam, // [mid_dim * N]
    b1: AdamParam, // [mid_dim]
    w2: AdamParam, // [N * mid_dim]
    b2: AdamParam, // [N]
    y2: Vec<f32>,  // [mid_dim * N] strictly separate!
    ema_norm_mse: f32,
    gate: f32,
}

/// Zero-allocation inference workspace shared fairly by full-depth, E-Stitch, and VoI Router.
#[derive(Debug, Clone)]
pub struct InferWorkspace {
    pub h_cur: Vec<f32>,
    pub h_next: Vec<f32>,
    pub mid: Vec<f32>,
    pub logits: [f32; D_OUT],
    pub aux_logits: [f32; D_OUT],
    pub aux_probs: [f32; D_OUT],
    /// Preallocated buffer capturing E-Stitch hop boundary states (`(max_hops + 1) * width`)
    /// so `E-Stitch -> μPC` warm-start requires ZERO extra forward passes and ZERO allocations!
    pub hop_states: Vec<Vec<f32>>,
}

impl InferWorkspace {
    pub fn new(width: usize) -> Self {
        Self::with_max_hops(width, 16)
    }

    pub fn with_max_hops(width: usize, max_hops: usize) -> Self {
        Self {
            h_cur: vec![0.0; width],
            h_next: vec![0.0; width],
            mid: vec![0.0; width],
            logits: [0.0; D_OUT],
            aux_logits: [0.0; D_OUT],
            aux_probs: [0.0; D_OUT],
            hop_states: (0..=(max_hops.max(1))).map(|_| vec![0.0; width]).collect(),
        }
    }
}

#[derive(Debug, Clone)]
pub enum CompiledHop {
    /// Physical compressed multi-layer shortcut `h_{end} = h_{start} + W2 * tanh(W1 * h_{start})`.
    Shortcut {
        start_idx: usize,
        end_idx: usize,
        mid_dim: usize,
        w1: Vec<f32>,
        b1: Vec<f32>,
        w2: Vec<f32>,
        b2: Vec<f32>,
    },
    /// Fallback single layer (only used if a shortcut did not pass distillation gate >= 0.40).
    SingleLayer {
        layer_idx: usize,
        w_fwd: Vec<f32>,
        b_fwd: Vec<f32>,
    },
}

impl CompiledHop {
    #[inline]
    pub fn end_layer_idx(&self) -> usize {
        match self {
            CompiledHop::Shortcut { end_idx, .. } => *end_idx,
            CompiledHop::SingleLayer { layer_idx, .. } => *layer_idx + 1,
        }
    }
}

#[derive(Debug, Clone)]
pub struct CompiledAuxCheck {
    pub after_step_idx: usize,
    pub w_cls: Vec<f32>,
    pub b_cls: Vec<f32>,
}

/// Standalone physically compiled E-Stitch network containing ONLY the active compressed hops
/// (`4` real hops for `L=16`, `3` for `L=12`, `2` for `L=8/4`) — zero references to the unrolled layers!
#[derive(Debug, Clone)]
pub struct CompiledEStitch {
    pub original_depth: usize,
    pub width: usize,
    pub w_in: Vec<f32>,
    pub b_in: Vec<f32>,
    pub hops: Vec<CompiledHop>,
    /// Layer indices corresponding to `hop_states[0..=hops.len()]` (e.g., `[0, 4, 8, 12, 16]` for L=16).
    pub boundary_layers: Vec<usize>,
    pub w_cls: Vec<f32>,
    pub b_cls: Vec<f32>,
    pub aux_check: Option<CompiledAuxCheck>,
    /// Class prototypes in `E-Stitch` final state space `h_L` (learned offline from training split ONLY)
    /// for lightweight OOD / Epistemic vs. Aleatoric separation.
    pub estitch_protos: Vec<Vec<f32>>,
    pub estitch_proto_ready: bool,
}

#[derive(Debug, Clone)]
pub struct FastPathOutput {
    pub pred: usize,
    pub probs: [f32; D_OUT],
    pub margin: f32,
    pub entropy: f32,
    pub aux_pred: Option<usize>,
    pub aux_probs: [f32; D_OUT],
    pub basal_apical_agree: bool,
    pub basal_apical_l1: f32,
    pub hops_executed: usize,
}

impl CompiledEStitch {
    pub fn n_hops(&self) -> usize {
        self.hops.len()
    }

    pub fn n_shortcut_hops(&self) -> usize {
        self.hops
            .iter()
            .filter(|h| matches!(h, CompiledHop::Shortcut { .. }))
            .count()
    }

    pub fn all_shortcuts(&self) -> bool {
        !self.hops.is_empty() && self.n_shortcut_hops() == self.hops.len()
    }

    /// Computes training-split class prototypes in `E-Stitch` final hidden state space (offline, 0 test access).
    pub fn fit_estitch_prototypes(&mut self, train_samples: &[Sample]) {
        let n = self.width;
        let mut sums = vec![vec![0.0f64; n]; D_OUT];
        let mut counts = [0usize; D_OUT];
        let mut ws = InferWorkspace::with_max_hops(n, self.hops.len());
        let mut probs = [0.0f32; D_OUT];
        for s in train_samples {
            let _ = self.predict_probs_into(&s.x, &mut ws, &mut probs);
            let y = s.y;
            if y < D_OUT {
                counts[y] += 1;
                for j in 0..n {
                    sums[y][j] += ws.h_cur[j] as f64;
                }
            }
        }
        let mut protos = vec![vec![0.0f32; n]; D_OUT];
        let mut all_ok = true;
        for c in 0..D_OUT {
            if counts[c] == 0 {
                all_ok = false;
            } else {
                let inv = 1.0 / (counts[c] as f64);
                for j in 0..n {
                    protos[c][j] = (sums[c][j] * inv) as f32;
                }
            }
        }
        self.estitch_protos = protos;
        self.estitch_proto_ready = all_ok;
    }

    /// Returns `(min_proto_dist_norm, proto_dist_gap)` for the current final state `h_last`.
    /// - High `min_proto_dist_norm` -> OOD / Epistemic distortion.
    /// - Low `min_proto_dist_norm` + small `proto_dist_gap` -> In-manifold Aleatoric overlap!
    #[inline]
    pub fn prototype_ood_and_gap(&self, h_last: &[f32]) -> (f32, f32) {
        if !self.estitch_proto_ready {
            return (0.0, 0.0);
        }
        let n = self.width.max(1);
        let inv_n = 1.0f32 / (n as f32);
        let mut d1 = f32::INFINITY;
        let mut d2 = f32::INFINITY;
        for c in 0..D_OUT {
            let mut sq = 0.0f32;
            let pc = &self.estitch_protos[c];
            for j in 0..n {
                let diff = h_last[j] - pc[j];
                sq += diff * diff;
            }
            let d = sq * inv_n;
            if d < d1 {
                d2 = d1;
                d1 = d;
            } else if d < d2 {
                d2 = d;
            }
        }
        let gap = if d2.is_finite() { (d2 - d1).max(0.0) } else { 0.0 };
        (d1, gap)
    }

    /// Pure physical E-Stitch inference (ZERO heap allocations, executes ONLY `self.hops.len()` hops!).
    #[inline]
    pub fn predict_probs_into(
        &self,
        x: &[f32; D_IN],
        ws: &mut InferWorkspace,
        probs_out: &mut [f32; D_OUT],
    ) -> usize {
        let n = self.width;
        let s_in = 1.0f32 / (D_IN as f32).sqrt();
        let s_n = 1.0f32 / (n as f32).sqrt();
        let s_l = 1.0f32 / (self.original_depth as f32).sqrt();

        for r in 0..n {
            let row = &self.w_in[r * D_IN..(r + 1) * D_IN];
            let mut acc = self.b_in[r];
            for c in 0..D_IN {
                acc += row[c] * x[c];
            }
            ws.h_cur[r] = (acc * s_in).tanh();
        }

        for hop in &self.hops {
            match hop {
                CompiledHop::Shortcut {
                    mid_dim,
                    w1,
                    b1,
                    w2,
                    b2,
                    ..
                } => {
                    let m = *mid_dim;
                    let s_m = 1.0f32 / (m as f32).sqrt();
                    for r in 0..m {
                        let row = &w1[r * n..(r + 1) * n];
                        let mut acc = b1[r];
                        for c in 0..n {
                            acc += row[c] * ws.h_cur[c];
                        }
                        ws.mid[r] = (acc * s_n).tanh();
                    }
                    for r in 0..n {
                        let row = &w2[r * m..(r + 1) * m];
                        let mut acc = b2[r];
                        for c in 0..m {
                            acc += row[c] * ws.mid[c];
                        }
                        ws.h_cur[r] += acc * s_m;
                    }
                }
                CompiledHop::SingleLayer { w_fwd, b_fwd, .. } => {
                    ws.h_next.copy_from_slice(&ws.h_cur);
                    for r in 0..n {
                        let row = &w_fwd[r * n..(r + 1) * n];
                        let mut acc = b_fwd[r];
                        for c in 0..n {
                            acc += row[c] * ws.h_cur[c];
                        }
                        ws.h_next[r] += s_l * dendron_act(acc * s_n);
                    }
                    std::mem::swap(&mut ws.h_cur, &mut ws.h_next);
                }
            }
        }

        for c in 0..D_OUT {
            let row = &self.w_cls[c * n..(c + 1) * n];
            let mut acc = self.b_cls[c];
            for j in 0..n {
                acc += row[j] * ws.h_cur[j];
            }
            ws.logits[c] = acc * s_n;
        }
        softmax_inplace(&ws.logits, probs_out);
        argmax(probs_out)
    }

    /// Physical E-Stitch inference + basal-apical checkpoint + zero-alloc capture of hop boundary states
    /// (`ws.hop_states[0..=n_hops]`) for direct Warm-Start into `MuPcMonotono`!
    /// ZERO heap allocations, ZERO label access.
    #[inline]
    pub fn predict_with_confidence(
        &self,
        x: &[f32; D_IN],
        ws: &mut InferWorkspace,
        record_hops: bool,
    ) -> FastPathOutput {
        let n = self.width;
        let s_in = 1.0f32 / (D_IN as f32).sqrt();
        let s_n = 1.0f32 / (n as f32).sqrt();
        let s_l = 1.0f32 / (self.original_depth as f32).sqrt();

        for r in 0..n {
            let row = &self.w_in[r * D_IN..(r + 1) * D_IN];
            let mut acc = self.b_in[r];
            for c in 0..D_IN {
                acc += row[c] * x[c];
            }
            ws.h_cur[r] = (acc * s_in).tanh();
        }
        if record_hops && !ws.hop_states.is_empty() {
            ws.hop_states[0].copy_from_slice(&ws.h_cur);
        }

        let mut aux_pred: Option<usize> = None;
        let mut aux_probs = [0.25f32; D_OUT];
        for (si, hop) in self.hops.iter().enumerate() {
            match hop {
                CompiledHop::Shortcut {
                    mid_dim,
                    w1,
                    b1,
                    w2,
                    b2,
                    ..
                } => {
                    let m = *mid_dim;
                    let s_m = 1.0f32 / (m as f32).sqrt();
                    for r in 0..m {
                        let row = &w1[r * n..(r + 1) * n];
                        let mut acc = b1[r];
                        for c in 0..n {
                            acc += row[c] * ws.h_cur[c];
                        }
                        ws.mid[r] = (acc * s_n).tanh();
                    }
                    for r in 0..n {
                        let row = &w2[r * m..(r + 1) * m];
                        let mut acc = b2[r];
                        for c in 0..m {
                            acc += row[c] * ws.mid[c];
                        }
                        ws.h_cur[r] += acc * s_m;
                    }
                }
                CompiledHop::SingleLayer { w_fwd, b_fwd, .. } => {
                    ws.h_next.copy_from_slice(&ws.h_cur);
                    for r in 0..n {
                        let row = &w_fwd[r * n..(r + 1) * n];
                        let mut acc = b_fwd[r];
                        for c in 0..n {
                            acc += row[c] * ws.h_cur[c];
                        }
                        ws.h_next[r] += s_l * dendron_act(acc * s_n);
                    }
                    std::mem::swap(&mut ws.h_cur, &mut ws.h_next);
                }
            }

            if record_hops && si + 1 < ws.hop_states.len() {
                ws.hop_states[si + 1].copy_from_slice(&ws.h_cur);
            }

            if let Some(ref aux) = self.aux_check {
                if si == aux.after_step_idx {
                    for c in 0..D_OUT {
                        let row = &aux.w_cls[c * n..(c + 1) * n];
                        let mut acc = aux.b_cls[c];
                        for j in 0..n {
                            acc += row[j] * ws.h_cur[j];
                        }
                        ws.aux_logits[c] = acc * s_n;
                    }
                    softmax_inplace(&ws.aux_logits, &mut ws.aux_probs);
                    aux_probs = ws.aux_probs;
                    aux_pred = Some(argmax(&ws.aux_probs));
                }
            }
        }

        let mut probs = [0.0f32; D_OUT];
        for c in 0..D_OUT {
            let row = &self.w_cls[c * n..(c + 1) * n];
            let mut acc = self.b_cls[c];
            for j in 0..n {
                acc += row[j] * ws.h_cur[j];
            }
            ws.logits[c] = acc * s_n;
        }
        softmax_inplace(&ws.logits, &mut probs);
        let (pred, margin) = argmax_and_margin(&probs);
        let entropy = normalized_entropy(&probs);
        let (agree, ba_l1) = match aux_pred {
            Some(ap) => (ap == pred, total_variation_dist(&probs, &aux_probs)),
            None => (true, 0.0),
        };
        FastPathOutput {
            pred,
            probs,
            margin,
            entropy,
            aux_pred,
            aux_probs,
            basal_apical_agree: agree,
            basal_apical_l1: ba_l1,
            hops_executed: self.hops.len(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct EStitchBenchResult {
    pub task: String,
    pub depth: usize,
    pub width: usize,
    pub seed: u64,
    pub n_inferences: usize,
    pub full_hops: usize,
    pub estitch_hops: usize,
    pub all_shortcuts_active: bool,
    pub full_test_acc: f64,
    pub estitch_test_acc: f64,
    pub acc_delta_pp: f64,
    pub full_time_ms: f64,
    pub estitch_time_ms: f64,
    pub speedup_ratio: f64,
    pub full_us_per_inf: f64,
    pub estitch_us_per_inf: f64,
    pub init_fb_alignment: f64,
    pub final_fb_alignment: f64,
}

#[derive(Debug, Clone)]
pub struct HybridEStitch {
    pub depth: usize,
    pub width: usize,
    w_in: AdamParam,
    b_in: AdamParam,
    layers: Vec<HybridLayer>,
    w_cls: AdamParam,
    b_cls: AdamParam,
    y_cls: Vec<f32>,
    aux_heads: Vec<AuxHead>,
    estitches: Vec<EStitchShortcut>,
    step_cnt: u32,
    pub init_alignment: f64,
}

impl HybridEStitch {
    pub fn new(depth: usize, width: usize, seed: u64) -> Self {
        let mut rng_fwd = Rng::new(seed ^ 0x47B4_1D00);
        let mut rng_fb = Rng::new(seed ^ 0xFB11_47B4_CC99);

        let w_in = AdamParam::new((0..(width * D_IN)).map(|_| rng_fwd.normal(1.0)).collect());
        let b_in = AdamParam::new(vec![0.0; width]);

        let mut layers = Vec::with_capacity(depth);
        for _ in 0..depth {
            layers.push(HybridLayer {
                w_fwd: AdamParam::new((0..(width * width)).map(|_| rng_fwd.normal(0.9)).collect()),
                b_fwd: AdamParam::new(vec![0.0; width]),
                y_fb: (0..(width * width)).map(|_| rng_fb.normal(0.9)).collect(),
            });
        }

        let w_cls = AdamParam::new((0..(D_OUT * width)).map(|_| rng_fwd.normal(0.8)).collect());
        let b_cls = AdamParam::new(vec![0.0; D_OUT]);
        let y_cls = (0..(width * D_OUT)).map(|_| rng_fb.normal(0.8)).collect();

        // Stride = 4 for L >= 8 (16->4, 12->3, 8->2), Stride = 2 for L = 4 (4->2)
        let stride = if depth >= 8 { 4 } else { 2 };
        let mut aux_heads = Vec::new();
        let mut estitches = Vec::new();
        let mut pos = 0usize;
        while pos < depth {
            let next_pos = (pos + stride).min(depth);
            if next_pos < depth {
                aux_heads.push(AuxHead {
                    layer_idx: next_pos,
                    w_cls: AdamParam::new((0..(D_OUT * width)).map(|_| rng_fwd.normal(0.75)).collect()),
                    b_cls: AdamParam::new(vec![0.0; D_OUT]),
                    y_cls: (0..(width * D_OUT)).map(|_| rng_fb.normal(0.75)).collect(),
                });
            }
            if next_pos - pos >= 2 {
                let mid = ((width * 5) / 8).max(16);
                estitches.push(EStitchShortcut {
                    start_idx: pos,
                    end_idx: next_pos,
                    mid_dim: mid,
                    w1: AdamParam::new((0..(mid * width)).map(|_| rng_fwd.normal(0.9)).collect()),
                    b1: AdamParam::new(vec![0.0; mid]),
                    w2: AdamParam::new((0..(width * mid)).map(|_| rng_fwd.normal(0.5)).collect()),
                    b2: AdamParam::new(vec![0.0; width]),
                    y2: (0..(mid * width)).map(|_| rng_fb.normal(0.5)).collect(),
                    ema_norm_mse: 1.0,
                    gate: 0.0,
                });
            }
            pos = next_pos;
        }

        let mut net = Self {
            depth,
            width,
            w_in,
            b_in,
            layers,
            w_cls,
            b_cls,
            y_cls,
            aux_heads,
            estitches,
            step_cnt: 0,
            init_alignment: 0.0,
        };
        net.init_alignment = net.mean_feedback_alignment();
        net
    }

    pub fn mean_feedback_alignment(&self) -> f64 {
        let n = self.width;
        let mut sum = cosine_wt_y(&self.w_cls.w, &self.y_cls, D_OUT, n) as f64;
        let mut cnt = 1usize;
        for lay in &self.layers {
            sum += cosine_wt_y(&lay.w_fwd.w, &lay.y_fb, n, n) as f64;
            cnt += 1;
        }
        for aux in &self.aux_heads {
            sum += cosine_wt_y(&aux.w_cls.w, &aux.y_cls, D_OUT, n) as f64;
            cnt += 1;
        }
        sum / cnt.max(1) as f64
    }

    /// Purely forward local Weight Mirroring (ZERO `W^T` access!).
    fn weight_mirroring_step(&mut self, rng: &mut Rng, n_probes: usize, lr_wm: f32) {
        let n = self.width;
        let s_n = 1.0 / (n as f32).sqrt();
        let sigma = 0.25f32;
        let inv_n = (n as f32).sqrt() / (sigma * sigma * (n_probes.max(1) as f32));
        let mut xi = vec![0.0f32; n];
        let mut dr = vec![0.0f32; n];

        for lay in &mut self.layers {
            let mut acc_y = vec![0.0f32; n * n];
            for _ in 0..n_probes {
                for v in &mut xi {
                    *v = rng.normal(sigma);
                }
                for r in 0..n {
                    let row = &lay.w_fwd.w[r * n..(r + 1) * n];
                    let mut sp = lay.b_fwd.w[r];
                    let mut sn = lay.b_fwd.w[r];
                    for c in 0..n {
                        let d = row[c] * xi[c] * s_n;
                        sp += d;
                        sn -= d;
                    }
                    dr[r] = 0.5 * (dendron_act(sp) - dendron_act(sn));
                }
                for c in 0..n {
                    let xc = xi[c];
                    let yoff = c * n;
                    for r in 0..n {
                        acc_y[yoff + r] += xc * dr[r];
                    }
                }
            }
            for i in 0..(n * n) {
                lay.y_fb[i] = (1.0 - lr_wm) * lay.y_fb[i] + lr_wm * (acc_y[i] * inv_n);
            }
        }

        let mut dz = [0.0f32; D_OUT];
        let mut acc_yc = vec![0.0f32; n * D_OUT];
        for _ in 0..n_probes {
            for v in &mut xi {
                *v = rng.normal(sigma);
            }
            for c in 0..D_OUT {
                let row = &self.w_cls.w[c * n..(c + 1) * n];
                let mut acc = 0.0f32;
                for j in 0..n {
                    acc += row[j] * xi[j];
                }
                dz[c] = acc * s_n;
            }
            for j in 0..n {
                let xj = xi[j];
                let yoff = j * D_OUT;
                for c in 0..D_OUT {
                    acc_yc[yoff + c] += xj * dz[c];
                }
            }
        }
        for i in 0..(n * D_OUT) {
            self.y_cls[i] = (1.0 - lr_wm) * self.y_cls[i] + lr_wm * (acc_yc[i] * inv_n);
        }

        for aux in &mut self.aux_heads {
            let mut acc_ya = vec![0.0f32; n * D_OUT];
            for _ in 0..n_probes {
                for v in &mut xi {
                    *v = rng.normal(sigma);
                }
                for c in 0..D_OUT {
                    let row = &aux.w_cls.w[c * n..(c + 1) * n];
                    let mut acc = 0.0f32;
                    for j in 0..n {
                        acc += row[j] * xi[j];
                    }
                    dz[c] = acc * s_n;
                }
                for j in 0..n {
                    let xj = xi[j];
                    let yoff = j * D_OUT;
                    for c in 0..D_OUT {
                        acc_ya[yoff + c] += xj * dz[c];
                    }
                }
            }
            for i in 0..(n * D_OUT) {
                aux.y_cls[i] = (1.0 - lr_wm) * aux.y_cls[i] + lr_wm * (acc_ya[i] * inv_n);
            }
        }

        for st in &mut self.estitches {
            let m = st.mid_dim;
            let s_m = 1.0 / (m as f32).sqrt();
            let inv_m = (m as f32).sqrt() / (sigma * sigma * (n_probes.max(1) as f32));
            let mut xi_m = vec![0.0f32; m];
            let mut dy_n = vec![0.0f32; n];
            let mut acc_y2 = vec![0.0f32; m * n];
            for _ in 0..n_probes {
                for v in &mut xi_m {
                    *v = rng.normal(sigma);
                }
                for r in 0..n {
                    let row = &st.w2.w[r * m..(r + 1) * m];
                    let mut acc = 0.0f32;
                    for c in 0..m {
                        acc += row[c] * xi_m[c];
                    }
                    dy_n[r] = acc * s_m;
                }
                for c in 0..m {
                    let xc = xi_m[c];
                    let yoff = c * n;
                    for r in 0..n {
                        acc_y2[yoff + r] += xc * dy_n[r];
                    }
                }
            }
            for i in 0..(m * n) {
                st.y2[i] = (1.0 - lr_wm) * st.y2[i] + lr_wm * (acc_y2[i] * inv_m);
            }
        }
    }

    /// Zero-allocation full-depth inference (`1.00×` baseline).
    #[inline]
    pub fn predict_full_probs_into(
        &self,
        x: &[f32; D_IN],
        ws: &mut InferWorkspace,
        probs_out: &mut [f32; D_OUT],
    ) -> usize {
        let n = self.width;
        let s_in = 1.0f32 / (D_IN as f32).sqrt();
        let s_n = 1.0f32 / (n as f32).sqrt();
        let s_l = 1.0f32 / (self.depth as f32).sqrt();

        for r in 0..n {
            let row = &self.w_in.w[r * D_IN..(r + 1) * D_IN];
            let mut acc = self.b_in.w[r];
            for c in 0..D_IN {
                acc += row[c] * x[c];
            }
            ws.h_cur[r] = (acc * s_in).tanh();
        }

        for lay in &self.layers {
            ws.h_next.copy_from_slice(&ws.h_cur);
            for r in 0..n {
                let row = &lay.w_fwd.w[r * n..(r + 1) * n];
                let mut acc = lay.b_fwd.w[r];
                for c in 0..n {
                    acc += row[c] * ws.h_cur[c];
                }
                ws.h_next[r] += s_l * dendron_act(acc * s_n);
            }
            std::mem::swap(&mut ws.h_cur, &mut ws.h_next);
        }

        for c in 0..D_OUT {
            let row = &self.w_cls.w[c * n..(c + 1) * n];
            let mut acc = self.b_cls.w[c];
            for j in 0..n {
                acc += row[j] * ws.h_cur[j];
            }
            ws.logits[c] = acc * s_n;
        }
        softmax_inplace(&ws.logits, probs_out);
        argmax(probs_out)
    }

    /// Compiles active E-Stitch shortcuts into a standalone physical `CompiledEStitch` plan
    /// (`16 -> 4` real hops in memory!).
    pub fn compile_estitch(&self) -> CompiledEStitch {
        let mut hops = Vec::new();
        let mut boundary_layers = vec![0usize];
        let mut pos = 0usize;
        let last_aux = self.aux_heads.last();
        let mut aux_check: Option<CompiledAuxCheck> = None;

        while pos < self.depth {
            let step_idx = hops.len();
            if let Some(st) = self.estitches.iter().find(|e| e.start_idx == pos && e.gate >= 0.40) {
                hops.push(CompiledHop::Shortcut {
                    start_idx: st.start_idx,
                    end_idx: st.end_idx,
                    mid_dim: st.mid_dim,
                    w1: st.w1.w.clone(),
                    b1: st.b1.w.clone(),
                    w2: st.w2.w.clone(),
                    b2: st.b2.w.clone(),
                });
                pos = st.end_idx;
            } else {
                hops.push(CompiledHop::SingleLayer {
                    layer_idx: pos,
                    w_fwd: self.layers[pos].w_fwd.w.clone(),
                    b_fwd: self.layers[pos].b_fwd.w.clone(),
                });
                pos += 1;
            }
            boundary_layers.push(pos);
            if let Some(aux) = last_aux {
                if pos == aux.layer_idx {
                    aux_check = Some(CompiledAuxCheck {
                        after_step_idx: step_idx,
                        w_cls: aux.w_cls.w.clone(),
                        b_cls: aux.b_cls.w.clone(),
                    });
                }
            }
        }

        CompiledEStitch {
            original_depth: self.depth,
            width: self.width,
            w_in: self.w_in.w.clone(),
            b_in: self.b_in.w.clone(),
            hops,
            boundary_layers,
            w_cls: self.w_cls.w.clone(),
            b_cls: self.b_cls.w.clone(),
            aux_check,
            estitch_protos: vec![vec![0.0; self.width]; D_OUT],
            estitch_proto_ready: false,
        }
    }

    pub fn evaluate_full_acc(&self, samples: &[Sample]) -> f64 {
        let mut ws = InferWorkspace::new(self.width);
        let mut probs = [0.0f32; D_OUT];
        let mut ok = 0usize;
        for s in samples {
            if self.predict_full_probs_into(&s.x, &mut ws, &mut probs) == s.y {
                ok += 1;
            }
        }
        ok as f64 / samples.len().max(1) as f64
    }

    pub fn evaluate_compiled_estitch_acc(&self, compiled: &CompiledEStitch, samples: &[Sample]) -> f64 {
        let mut ws = InferWorkspace::with_max_hops(self.width, compiled.n_hops());
        let mut probs = [0.0f32; D_OUT];
        let mut ok = 0usize;
        for s in samples {
            if compiled.predict_probs_into(&s.x, &mut ws, &mut probs) == s.y {
                ok += 1;
            }
        }
        ok as f64 / samples.len().max(1) as f64
    }

    pub fn train_samples(
        &mut self,
        train_samples: &[Sample],
        epochs: usize,
        batch_size: usize,
        base_lr: f32,
        seed: u64,
    ) -> f64 {
        let t0 = Instant::now();
        let n = self.width;
        let l = self.depth;
        let s_in = 1.0 / (D_IN as f32).sqrt();
        let s_n = 1.0 / (n as f32).sqrt();
        let s_l = 1.0 / (l as f32).sqrt();
        let beta_burst = 1.2f32;

        let mut rng = Rng::new(seed ^ 0x47B4_57AA);
        if self.step_cnt == 0 {
            for _ in 0..18 {
                self.weight_mirroring_step(&mut rng, 14, 0.22);
            }
        }

        let mut order: Vec<usize> = (0..train_samples.len()).collect();
        let mut g_in = vec![0.0f32; n * D_IN];
        let mut g_bin = vec![0.0f32; n];
        let mut g_cls = vec![0.0f32; D_OUT * n];
        let mut g_bcls = vec![0.0f32; D_OUT];
        let mut g_ycls = vec![0.0f32; n * D_OUT];

        let mut g_wfwd: Vec<Vec<f32>> = (0..l).map(|_| vec![0.0; n * n]).collect();
        let mut g_bfwd: Vec<Vec<f32>> = (0..l).map(|_| vec![0.0; n]).collect();
        let mut g_yfb: Vec<Vec<f32>> = (0..l).map(|_| vec![0.0; n * n]).collect();

        let n_aux = self.aux_heads.len();
        let mut g_aux_w: Vec<Vec<f32>> = (0..n_aux).map(|_| vec![0.0; D_OUT * n]).collect();
        let mut g_aux_b: Vec<Vec<f32>> = (0..n_aux).map(|_| vec![0.0; D_OUT]).collect();
        let mut g_aux_y: Vec<Vec<f32>> = (0..n_aux).map(|_| vec![0.0; n * D_OUT]).collect();

        let n_st = self.estitches.len();
        let mut g_st_w1: Vec<Vec<f32>> = self.estitches.iter().map(|st| vec![0.0; st.mid_dim * n]).collect();
        let mut g_st_b1: Vec<Vec<f32>> = self.estitches.iter().map(|st| vec![0.0; st.mid_dim]).collect();
        let mut g_st_w2: Vec<Vec<f32>> = self.estitches.iter().map(|st| vec![0.0; n * st.mid_dim]).collect();
        let mut g_st_b2: Vec<Vec<f32>> = (0..n_st).map(|_| vec![0.0; n]).collect();
        let mut g_st_y2: Vec<Vec<f32>> = self.estitches.iter().map(|st| vec![0.0; st.mid_dim * n]).collect();

        let mut u_apical = vec![0.0f32; n];
        let mut u_next = vec![0.0f32; n];
        let mut delta_l = vec![0.0f32; n];
        let mut h_all: Vec<Vec<f32>> = (0..=l).map(|_| vec![0.0; n]).collect();
        let mut a_all: Vec<Vec<f32>> = (0..l).map(|_| vec![0.0; n]).collect();

        for ep in 0..epochs {
            rng.shuffle(&mut order);
            let frac = (ep as f32) / (epochs.max(1) as f32);
            let lr = base_lr * (0.20 + 0.80 * 0.5 * (1.0 + (std::f32::consts::PI * frac).cos()));
            let train_estitch = ep >= (epochs / 2);
            let aux_weight = 0.12f32 * (1.0 - 0.5 * frac);

            for (bi, chunk) in order.chunks(batch_size).enumerate() {
                g_in.fill(0.0);
                g_bin.fill(0.0);
                g_cls.fill(0.0);
                g_bcls.fill(0.0);
                g_ycls.fill(0.0);
                for li in 0..l {
                    g_wfwd[li].fill(0.0);
                    g_bfwd[li].fill(0.0);
                    g_yfb[li].fill(0.0);
                }
                for k in 0..n_aux {
                    g_aux_w[k].fill(0.0);
                    g_aux_b[k].fill(0.0);
                    g_aux_y[k].fill(0.0);
                }
                if train_estitch {
                    for k in 0..n_st {
                        g_st_w1[k].fill(0.0);
                        g_st_b1[k].fill(0.0);
                        g_st_w2[k].fill(0.0);
                        g_st_b2[k].fill(0.0);
                        g_st_y2[k].fill(0.0);
                    }
                }

                for &idx in chunk {
                    let s = &train_samples[idx];
                    for r in 0..n {
                        let row = &self.w_in.w[r * D_IN..(r + 1) * D_IN];
                        let mut acc = self.b_in.w[r];
                        for c in 0..D_IN {
                            acc += row[c] * s.x[c];
                        }
                        h_all[0][r] = (acc * s_in).tanh();
                    }
                    for li in 0..l {
                        let lay = &self.layers[li];
                        for r in 0..n {
                            let row = &lay.w_fwd.w[r * n..(r + 1) * n];
                            let mut acc = lay.b_fwd.w[r];
                            for c in 0..n {
                                acc += row[c] * h_all[li][c];
                            }
                            let ar = acc * s_n;
                            a_all[li][r] = ar;
                            h_all[li + 1][r] = h_all[li][r] + s_l * dendron_act(ar);
                        }
                    }
                    let mut logits = [0.0f32; D_OUT];
                    for c in 0..D_OUT {
                        let row = &self.w_cls.w[c * n..(c + 1) * n];
                        let mut acc = self.b_cls.w[c];
                        for j in 0..n {
                            acc += row[j] * h_all[l][j];
                        }
                        logits[c] = acc * s_n;
                    }
                    let mut probs = [0.0f32; D_OUT];
                    softmax_inplace(&logits, &mut probs);

                    let mut e_out = [0.0f32; D_OUT];
                    for c in 0..D_OUT {
                        e_out[c] = (if c == s.y { 1.0 } else { 0.0 }) - probs[c];
                        let ec = e_out[c] * s_n;
                        g_bcls[c] += ec;
                        let off = c * n;
                        for j in 0..n {
                            g_cls[off + j] += ec * h_all[l][j];
                        }
                    }

                    u_apical.fill(0.0);
                    for j in 0..n {
                        let hj = h_all[l][j] * s_n;
                        let yoff = j * D_OUT;
                        let mut acc = 0.0f32;
                        for c in 0..D_OUT {
                            g_ycls[yoff + c] += hj * e_out[c];
                            acc += self.y_cls[yoff + c] * e_out[c] * s_n;
                        }
                        u_apical[j] = acc;
                    }

                    let mut aux_pulses: Vec<Option<Vec<f32>>> = vec![None; l + 1];
                    for (ki, aux) in self.aux_heads.iter().enumerate() {
                        let h_ck = &h_all[aux.layer_idx];
                        let mut a_logits = [0.0f32; D_OUT];
                        for c in 0..D_OUT {
                            let row = &aux.w_cls.w[c * n..(c + 1) * n];
                            let mut acc = aux.b_cls.w[c];
                            for j in 0..n {
                                acc += row[j] * h_ck[j];
                            }
                            a_logits[c] = acc * s_n;
                        }
                        let mut a_probs = [0.0f32; D_OUT];
                        softmax_inplace(&a_logits, &mut a_probs);
                        let mut a_err = [0.0f32; D_OUT];
                        for c in 0..D_OUT {
                            a_err[c] = (if c == s.y { 1.0 } else { 0.0 }) - a_probs[c];
                            g_aux_b[ki][c] += a_err[c] * s_n;
                            let off = c * n;
                            for j in 0..n {
                                g_aux_w[ki][off + j] += a_err[c] * s_n * h_ck[j];
                            }
                        }
                        let mut pulse = vec![0.0f32; n];
                        for j in 0..n {
                            let yoff = j * D_OUT;
                            let mut acc = 0.0f32;
                            for c in 0..D_OUT {
                                g_aux_y[ki][yoff + c] += h_ck[j] * s_n * a_err[c];
                                acc += aux.y_cls[yoff + c] * a_err[c] * s_n;
                            }
                            pulse[j] = aux_weight * acc;
                        }
                        aux_pulses[aux.layer_idx] = Some(pulse);
                    }

                    for li in (0..l).rev() {
                        if let Some(ref pulse) = aux_pulses[li + 1] {
                            for j in 0..n {
                                u_apical[j] += pulse[j];
                            }
                        }
                        let lay = &self.layers[li];
                        let h_prev = &h_all[li];
                        let a_l = &a_all[li];
                        for r in 0..n {
                            let pb = sigmoid(beta_burst * u_apical[r]);
                            let burst = (4.0 / beta_burst) * (pb - 0.5);
                            let dr = burst * s_l * dendron_act_deriv(a_l[r]) * s_n;
                            delta_l[r] = dr;
                            g_bfwd[li][r] += dr;
                            let off = r * n;
                            for c in 0..n {
                                g_wfwd[li][off + c] += dr * h_prev[c];
                            }
                        }
                        u_next.copy_from_slice(&u_apical);
                        for c in 0..n {
                            let hc = h_prev[c];
                            let yoff = c * n;
                            let mut acc = 0.0f32;
                            for r in 0..n {
                                let dr = delta_l[r];
                                g_yfb[li][yoff + r] += hc * dr;
                                acc += lay.y_fb[yoff + r] * dr;
                            }
                            u_next[c] += acc;
                        }
                        std::mem::swap(&mut u_apical, &mut u_next);
                    }

                    for r in 0..n {
                        let pb = sigmoid(beta_burst * u_apical[r]);
                        let b0 = (4.0 / beta_burst) * (pb - 0.5);
                        let d0 = b0 * (1.0 - h_all[0][r] * h_all[0][r]) * s_in;
                        g_bin[r] += d0;
                        let off = r * D_IN;
                        for c in 0..D_IN {
                            g_in[off + c] += d0 * s.x[c];
                        }
                    }

                    if train_estitch {
                        for (ki, st) in self.estitches.iter_mut().enumerate() {
                            let hs = &h_all[st.start_idx];
                            let he = &h_all[st.end_idx];
                            let m = st.mid_dim;
                            let s_m = 1.0 / (m as f32).sqrt();

                            let mut mid = vec![0.0f32; m];
                            for r in 0..m {
                                let row = &st.w1.w[r * n..(r + 1) * n];
                                let mut acc = st.b1.w[r];
                                for c in 0..n {
                                    acc += row[c] * hs[c];
                                }
                                mid[r] = (acc * s_n).tanh();
                            }
                            let mut err_d = vec![0.0f32; n];
                            let mut mse = 0.0f32;
                            let mut ref_sq = 0.0f32;
                            for r in 0..n {
                                let row = &st.w2.w[r * m..(r + 1) * m];
                                let mut acc = st.b2.w[r];
                                for c in 0..m {
                                    acc += row[c] * mid[c];
                                }
                                let pred_d = acc * s_m;
                                let true_d = he[r] - hs[r];
                                let e = true_d - pred_d;
                                err_d[r] = e;
                                mse += e * e;
                                ref_sq += true_d * true_d;
                                g_st_b2[ki][r] += e * s_m;
                                let off = r * m;
                                for c in 0..m {
                                    g_st_w2[ki][off + c] += e * s_m * mid[c];
                                }
                            }
                            let norm_mse = mse / ref_sq.max(1e-4);
                            st.ema_norm_mse = 0.97 * st.ema_norm_mse + 0.03 * norm_mse;
                            st.gate = (1.0 - st.ema_norm_mse / 0.35).clamp(0.0, 1.0);

                            for c in 0..m {
                                let yoff = c * n;
                                let mut acc = 0.0f32;
                                for r in 0..n {
                                    let er = err_d[r] * s_m;
                                    g_st_y2[ki][yoff + r] += mid[c] * er;
                                    acc += st.y2[yoff + r] * er;
                                }
                                let d1 = acc * (1.0 - mid[c] * mid[c]) * s_n;
                                g_st_b1[ki][c] += d1;
                                let off = c * n;
                                for j in 0..n {
                                    g_st_w1[ki][off + j] += d1 * hs[j];
                                }
                            }
                        }
                    }
                }

                self.step_cnt += 1;
                let inv_bs = 1.0 / (chunk.len() as f32);
                let b1 = 0.9f32;
                let b2 = 0.999f32;
                let bc1 = 1.0 - b1.powi(self.step_cnt as i32);
                let bc2 = 1.0 - b2.powi(self.step_cnt as i32);
                let wd = 4e-4f32;

                self.w_in.apply_ascent(&g_in, inv_bs, lr, wd, bc1, bc2);
                self.b_in.apply_ascent(&g_bin, inv_bs, lr, 0.0, bc1, bc2);
                self.w_cls.apply_ascent(&g_cls, inv_bs, lr * 1.25, wd, bc1, bc2);
                self.b_cls.apply_ascent(&g_bcls, inv_bs, lr * 1.25, 0.0, bc1, bc2);
                let lr_kp = lr * 1.6;
                for i in 0..self.y_cls.len() {
                    let gy = (g_ycls[i] * inv_bs).clamp(-5.0, 5.0) - wd * self.y_cls[i];
                    self.y_cls[i] += lr_kp * gy;
                }

                for li in 0..l {
                    let lay = &mut self.layers[li];
                    lay.w_fwd.apply_ascent(&g_wfwd[li], inv_bs, lr, wd, bc1, bc2);
                    lay.b_fwd.apply_ascent(&g_bfwd[li], inv_bs, lr, 0.0, bc1, bc2);
                    let lr_kp_l = lr * 1.5;
                    for i in 0..lay.y_fb.len() {
                        let gy = (g_yfb[li][i] * inv_bs).clamp(-5.0, 5.0) - wd * lay.y_fb[i];
                        lay.y_fb[i] += lr_kp_l * gy;
                    }
                }

                for (ki, aux) in self.aux_heads.iter_mut().enumerate() {
                    aux.w_cls.apply_ascent(&g_aux_w[ki], inv_bs, lr * 1.1, wd, bc1, bc2);
                    aux.b_cls.apply_ascent(&g_aux_b[ki], inv_bs, lr * 1.1, 0.0, bc1, bc2);
                    let lr_kp_a = lr * 1.4;
                    for i in 0..aux.y_cls.len() {
                        let gy = (g_aux_y[ki][i] * inv_bs).clamp(-5.0, 5.0) - wd * aux.y_cls[i];
                        aux.y_cls[i] += lr_kp_a * gy;
                    }
                }

                if train_estitch {
                    let lr_st = base_lr * 1.6;
                    for (ki, st) in self.estitches.iter_mut().enumerate() {
                        st.w1.apply_ascent(&g_st_w1[ki], inv_bs, lr_st, wd, bc1, bc2);
                        st.b1.apply_ascent(&g_st_b1[ki], inv_bs, lr_st, 0.0, bc1, bc2);
                        st.w2.apply_ascent(&g_st_w2[ki], inv_bs, lr_st, wd, bc1, bc2);
                        st.b2.apply_ascent(&g_st_b2[ki], inv_bs, lr_st, 0.0, bc1, bc2);
                        for i in 0..st.y2.len() {
                            let gy = (g_st_y2[ki][i] * inv_bs).clamp(-5.0, 5.0) - wd * st.y2[i];
                            st.y2[i] += lr_st * gy;
                        }
                    }
                }

                if bi % 8 == 0 {
                    self.weight_mirroring_step(&mut rng, 4, 0.08);
                }
            }
        }
        t0.elapsed().as_secs_f64() * 1000.0
    }

    pub fn train_dataset(
        &mut self,
        ds: &Dataset,
        epochs: usize,
        batch_size: usize,
        base_lr: f32,
        seed: u64,
    ) -> f64 {
        self.train_samples(&ds.train, epochs, batch_size, base_lr, seed)
    }

    pub fn benchmark_estitch_wallclock(
        &self,
        task_name: &str,
        test_samples: &[Sample],
        n_inferences: usize,
        seed: u64,
    ) -> EStitchBenchResult {
        let compiled = self.compile_estitch();
        let full_test_acc = self.evaluate_full_acc(test_samples);
        let estitch_test_acc = self.evaluate_compiled_estitch_acc(&compiled, test_samples);

        let m = test_samples.len().max(1);
        let inputs: Vec<[f32; D_IN]> = (0..n_inferences).map(|i| test_samples[i % m].x).collect();

        let mut ws_full = InferWorkspace::new(self.width);
        let mut ws_est = InferWorkspace::with_max_hops(self.width, compiled.n_hops());
        let mut probs = [0.0f32; D_OUT];

        let warm = 500.min(n_inferences);
        let mut sink = 0usize;
        for x in &inputs[..warm] {
            sink ^= self.predict_full_probs_into(black_box(x), &mut ws_full, &mut probs);
            sink ^= compiled.predict_probs_into(black_box(x), &mut ws_est, &mut probs);
        }
        black_box(sink);

        let rounds = 5usize;
        let per_round = n_inferences / rounds;
        let rem = n_inferences % rounds;
        let mut full_ns = 0u128;
        let mut est_ns = 0u128;
        let mut sink_f = 0usize;
        let mut sink_e = 0usize;

        for r in 0..rounds {
            let start = r * per_round;
            let end = if r + 1 == rounds {
                start + per_round + rem
            } else {
                start + per_round
            };
            let slice = &inputs[start..end];
            if r % 2 == 0 {
                let t0 = Instant::now();
                for x in slice {
                    sink_f = sink_f.wrapping_add(
                        self.predict_full_probs_into(black_box(x), &mut ws_full, &mut probs),
                    );
                }
                full_ns += t0.elapsed().as_nanos();

                let t1 = Instant::now();
                for x in slice {
                    sink_e = sink_e.wrapping_add(
                        compiled.predict_probs_into(black_box(x), &mut ws_est, &mut probs),
                    );
                }
                est_ns += t1.elapsed().as_nanos();
            } else {
                let t1 = Instant::now();
                for x in slice {
                    sink_e = sink_e.wrapping_add(
                        compiled.predict_probs_into(black_box(x), &mut ws_est, &mut probs),
                    );
                }
                est_ns += t1.elapsed().as_nanos();

                let t0 = Instant::now();
                for x in slice {
                    sink_f = sink_f.wrapping_add(
                        self.predict_full_probs_into(black_box(x), &mut ws_full, &mut probs),
                    );
                }
                full_ns += t0.elapsed().as_nanos();
            }
        }
        black_box((sink_f, sink_e));

        let full_time_ms = (full_ns as f64) / 1_000_000.0;
        let estitch_time_ms = (est_ns as f64) / 1_000_000.0;
        let speedup_ratio = full_time_ms / estitch_time_ms.max(1e-9);

        EStitchBenchResult {
            task: task_name.to_string(),
            depth: self.depth,
            width: self.width,
            seed,
            n_inferences,
            full_hops: self.depth,
            estitch_hops: compiled.n_hops(),
            all_shortcuts_active: compiled.all_shortcuts(),
            full_test_acc,
            estitch_test_acc,
            acc_delta_pp: (estitch_test_acc - full_test_acc) * 100.0,
            full_time_ms,
            estitch_time_ms,
            speedup_ratio,
            full_us_per_inf: (full_time_ms * 1000.0) / (n_inferences.max(1) as f64),
            estitch_us_per_inf: (estitch_time_ms * 1000.0) / (n_inferences.max(1) as f64),
            init_fb_alignment: self.init_alignment,
            final_fb_alignment: self.mean_feedback_alignment(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tasks::make_hier_parity_dataset;

    #[test]
    fn test_estitch_real_physical_4_hops_and_genuine_speedup_at_l16() {
        let ds = make_hier_parity_dataset(101, 640, 240);
        let mut net = HybridEStitch::new(16, 32, 101);
        assert!(net.init_alignment.abs() < 0.15);
        let _ = net.train_dataset(&ds, 36, 16, 0.024, 101);
        let res = net.benchmark_estitch_wallclock("hier_parity", &ds.test, 10_000, 101);

        assert_eq!(res.full_hops, 16);
        assert_eq!(res.estitch_hops, 4);
        assert!(res.all_shortcuts_active);
        assert!(res.full_test_acc > 0.95 && res.estitch_test_acc > 0.94);
        assert!(res.speedup_ratio > 2.5, "got {:.2}x", res.speedup_ratio);
    }
}

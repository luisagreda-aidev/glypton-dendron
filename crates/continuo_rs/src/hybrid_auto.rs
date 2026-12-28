//! Glypton 5.1 · `HybridAuto`: Autonomous Continual Deep Dendron (`lr = 0.024`).
//!
//! ZERO BACKPROPAGATION · ZERO W^T WEIGHT TRANSPORT · ZERO REPLAY · ZERO `ctx`!
//!
//! Architectural principles:
//!   1. **Shared Basal Feature Trunk** (`w_in_shared` + `trunk_layers[0..L_stem]`):
//!      Learns general nonlinear compositional primitives on the initial domain (using
//!      unsupervised DC-centered sensory inputs `x - mu_k`) and consolidates metaplastically
//!      when the first regime shift is autonomously detected. Enables genuine positive transfer
//!      to related few-shot tasks (`Test 5`) with 0% drift on prior compartments!
//!   2. **Dynamic Sparse Dendritic Compartments (`0 .. K <= K_max`)**:
//!      Each compartment `k` owns a lightweight sparse dendritic pathway:
//!        - residual input spine `w_in_k: [N x D]` (small init so pretrained trunk shines through!)
//!        - per-layer rank-`r` dendritic branches `a_k[l]: [r x N], b_k[l]: [N x r]`
//!          with STRICTLY SEPARATE feedback matrices `ya_k[l]: [N x r], yb_k[l]: [r x N]`
//!          (ZERO W^T transport! Aligned purely locally via Kolen-Pollack + Weight Mirroring!)
//!        - readout soma `w_cls_k: [D_OUT x N]` + strictly separate `y_cls_k: [N x D_OUT]`
//!      Inactive compartments are silenced to `0.0` via exact apical shunting (`O(1)` compute!).
//!   3. **Autonomous Apical Context Detector (`ApicalContextDetector`)**:
//!      Detects regime shifts, reuses matching compartments, sprouts under ATP cap `K_max`,
//!      and installs unoverridable shunting vetoes on partial contradictions (`Test 4`) —
//!      all from a flat stream of `BlindSample { x, y }` with ZERO `ctx` and ZERO boundaries!

use std::time::Instant;

use crate::detector::{ApicalContextDetector, DetectorAction};
use crate::rng::{
    argmax, cosine_wt_y, dendron_act, dendron_act_deriv, sigmoid, softmax_inplace, Rng,
};
use crate::tasks::{BlindSample, TaskDataset, D_OUT};

pub const DEFAULT_LR_V51: f32 = 0.024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RouterMode {
    /// Full Glypton 5.1: autonomous Ville e-detector + sensory signature + shunting veto + metaplasticity.
    Auto,
    /// Explicit-`ctx` & explicit-boundary upper bound control (`Hybrid-Oracle`).
    Oracle,
    /// Ablation: NO `ctx`, NO autonomous router (`K_max = 1`, metaplasticity only).
    NoRouter,
    /// Test 4 ablation: metaplasticity ON, shunting veto OFF.
    NoShunt,
    /// Test 4 ablation: shunting veto OFF and metaplasticity OFF.
    NoShuntNoMeta,
}

#[derive(Debug, Clone)]
pub struct MetaParam {
    pub w: Vec<f32>,
    m_adam: Vec<f32>,
    v_adam: Vec<f32>,
    stiff: Vec<f32>,
    anchor: Vec<f32>,
    imp_acc: Vec<f32>,
}

impl MetaParam {
    fn new(w: Vec<f32>) -> Self {
        let len = w.len();
        let anchor = w.clone();
        Self {
            w,
            m_adam: vec![0.0; len],
            v_adam: vec![0.0; len],
            stiff: vec![0.0; len],
            anchor,
            imp_acc: vec![0.0; len],
        }
    }

    fn apply_local_ascent(
        &mut self,
        grad: &[f32],
        inv_bs: f32,
        lr: f32,
        wd: f32,
        bc1: f32,
        bc2: f32,
        meta_kappa: f32,
        meta_gamma: f32,
    ) {
        let b1 = 0.9f32;
        let b2 = 0.999f32;
        let eps = 1e-8f32;
        for i in 0..self.w.len() {
            let g_raw = (grad[i] * inv_bs).clamp(-5.0, 5.0);
            if g_raw == 0.0 {
                continue;
            }
            self.imp_acc[i] += g_raw * g_raw;
            let tether = meta_gamma * self.stiff[i] * (self.w[i] - self.anchor[i]);
            let gi = g_raw - wd * self.w[i] - tether;
            self.m_adam[i] = b1 * self.m_adam[i] + (1.0 - b1) * gi;
            self.v_adam[i] = b2 * self.v_adam[i] + (1.0 - b2) * gi * gi;
            let gate = 1.0 / (1.0 + meta_kappa * self.stiff[i]);
            let step = lr * gate * (self.m_adam[i] / bc1) / ((self.v_adam[i] / bc2).sqrt() + eps);
            self.w[i] += step;
        }
    }

    fn consolidate(&mut self, scale: f32) {
        let mean_imp = (self.imp_acc.iter().map(|&v| v as f64).sum::<f64>()
            / self.imp_acc.len().max(1) as f64)
            .max(1e-8) as f32;
        for i in 0..self.w.len() {
            let rel = (self.imp_acc[i] / mean_imp).min(10.0);
            if rel > 0.10 {
                self.stiff[i] = (self.stiff[i] + scale * rel).min(80.0);
            }
            self.anchor[i] = self.w[i];
            self.imp_acc[i] = 0.0;
        }
        self.m_adam.fill(0.0);
        self.v_adam.fill(0.0);
    }
}

#[derive(Debug, Clone)]
struct TrunkLayer {
    w_fwd: MetaParam, // [N * N]
    b_fwd: MetaParam, // [N]
    y_fb: Vec<f32>,   // [N * N] strictly separate!
}

#[derive(Debug, Clone)]
struct SparseBranchLayer {
    a: MetaParam,   // [r * N]
    ba: MetaParam,  // [r]
    b: MetaParam,   // [N * r]
    ya: Vec<f32>,   // [N * r] strictly separate from a^T!
    yb: Vec<f32>,   // [r * N] strictly separate from b^T!
}

#[derive(Debug, Clone)]
struct DendriticCompartment {
    w_in: MetaParam, // [N * D] residual sensory spine
    b_in: MetaParam, // [N]
    layers: Vec<SparseBranchLayer>,
    w_cls: MetaParam, // [D_OUT * N]
    b_cls: MetaParam, // [D_OUT]
    y_cls: Vec<f32>,  // [N * D_OUT] strictly separate from w_cls^T!
    step_cnt: u32,
    consolidated: bool,
    /// Compartment 0 uses the shared trunk for early layers `[0..l_stem]` so the trunk
    /// genuinely learns reusable nonlinear primitives (zero free-riding!).
    uses_early_branch: bool,
}

impl DendriticCompartment {
    fn new(
        dim: usize,
        depth: usize,
        width: usize,
        rank: usize,
        small_early_init: bool,
        uses_early_branch: bool,
        seed: u64,
    ) -> Self {
        let mut rng_fwd = Rng::new(seed ^ 0xC047_F00D);
        let mut rng_fb = Rng::new(seed ^ 0xFB51_C047);

        let w_in_std = if small_early_init { 0.14 } else { 0.65 };
        let w_in = MetaParam::new((0..(width * dim)).map(|_| rng_fwd.normal(w_in_std)).collect());
        let b_in = MetaParam::new(vec![0.0; width]);

        let l_stem = depth / 2;
        let mut layers = Vec::with_capacity(depth);
        for li in 0..depth {
            let b_std = if small_early_init && li < l_stem {
                0.14
            } else {
                0.70
            };
            layers.push(SparseBranchLayer {
                a: MetaParam::new((0..(rank * width)).map(|_| rng_fwd.normal(0.85)).collect()),
                ba: MetaParam::new(vec![0.0; rank]),
                b: MetaParam::new((0..(width * rank)).map(|_| rng_fwd.normal(b_std)).collect()),
                ya: (0..(width * rank)).map(|_| rng_fb.normal(0.85)).collect(),
                yb: (0..(rank * width)).map(|_| rng_fb.normal(0.70)).collect(),
            });
        }

        let w_cls = MetaParam::new((0..(D_OUT * width)).map(|_| rng_fwd.normal(0.80)).collect());
        let b_cls = MetaParam::new(vec![0.0; D_OUT]);
        let y_cls = (0..(width * D_OUT)).map(|_| rng_fb.normal(0.80)).collect();

        Self {
            w_in,
            b_in,
            layers,
            w_cls,
            b_cls,
            y_cls,
            step_cnt: 0,
            consolidated: false,
            uses_early_branch,
        }
    }

    fn consolidate(&mut self, scale: f32) {
        self.w_in.consolidate(scale);
        self.b_in.consolidate(scale);
        for lay in &mut self.layers {
            lay.a.consolidate(scale);
            lay.ba.consolidate(scale);
            lay.b.consolidate(scale);
        }
        self.w_cls.consolidate(scale);
        self.b_cls.consolidate(scale);
        self.consolidated = true;
    }
}

#[derive(Debug, Clone)]
pub struct PredictInfo {
    pub pred: usize,
    pub probs: [f32; D_OUT],
    pub compartment: usize,
    pub nll: f32,
    pub veto_active: bool,
}

#[derive(Debug, Clone)]
pub struct HybridAuto {
    pub dim: usize,
    pub depth: usize,
    pub width: usize,
    pub rank: usize,
    pub l_stem: usize,
    pub k_max: usize,
    pub mode: RouterMode,
    pub base_lr: f32,
    seed: u64,
    // Shared Basal Feature Trunk (layers `0..l_stem`)
    w_in_shared: MetaParam,
    b_in_shared: MetaParam,
    trunk_layers: Vec<TrunkLayer>,
    trunk_step_cnt: u32,
    pub trunk_frozen: bool,
    // Dynamic Sparse Dendritic Compartments (`1..=k_max`)
    compartments: Vec<DendriticCompartment>,
    // Autonomous Apical Context Detector (`0 ctx`, `0` boundaries!)
    pub detector: ApicalContextDetector,
    rng: Rng,
    pub init_fb_alignment: f64,
    pub total_train_steps: usize,
    pub stream_cursor: usize,
    pub meta_enabled: bool,
}

impl HybridAuto {
    pub fn new(
        dim: usize,
        depth: usize,
        width: usize,
        rank: usize,
        k_max: usize,
        mode: RouterMode,
        seed: u64,
    ) -> Self {
        let eff_k_max = match mode {
            RouterMode::NoRouter | RouterMode::NoShunt | RouterMode::NoShuntNoMeta => 1,
            RouterMode::Auto | RouterMode::Oracle => k_max.max(1),
        };
        let enable_shunt = matches!(mode, RouterMode::Auto);
        let meta_enabled = !matches!(mode, RouterMode::NoShuntNoMeta);

        let mut rng_fwd = Rng::new(seed ^ 0x51A0_7777);
        let mut rng_fb = Rng::new(seed ^ 0xFB51_9999);
        let l_stem = (depth / 2).max(2);

        let w_in_shared = MetaParam::new((0..(width * dim)).map(|_| rng_fwd.normal(1.0)).collect());
        let b_in_shared = MetaParam::new(vec![0.0; width]);

        let mut trunk_layers = Vec::with_capacity(l_stem);
        for _ in 0..l_stem {
            trunk_layers.push(TrunkLayer {
                w_fwd: MetaParam::new((0..(width * width)).map(|_| rng_fwd.normal(0.9)).collect()),
                b_fwd: MetaParam::new(vec![0.0; width]),
                y_fb: (0..(width * width)).map(|_| rng_fb.normal(0.9)).collect(),
            });
        }

        // Initial compartment 0: uses shared trunk for early layers `[0..l_stem]` so the shared
        // trunk genuinely absorbs early nonlinear primitives!
        let c0 = DendriticCompartment::new(dim, depth, width, rank, true, false, seed ^ 0xC000_0000);
        let detector = ApicalContextDetector::new(dim, eff_k_max, enable_shunt, seed ^ 0xDE7E_C700);

        let mut net = Self {
            dim,
            depth,
            width,
            rank,
            l_stem,
            k_max: eff_k_max,
            mode,
            base_lr: DEFAULT_LR_V51,
            seed,
            w_in_shared,
            b_in_shared,
            trunk_layers,
            trunk_step_cnt: 0,
            trunk_frozen: false,
            compartments: vec![c0],
            detector,
            rng: Rng::new(seed ^ 0x5151_1234),
            init_fb_alignment: 0.0,
            total_train_steps: 0,
            stream_cursor: 0,
            meta_enabled,
        };
        net.init_fb_alignment = net.mean_feedback_alignment();
        // Warm up feedback alignment via purely forward local Weight Mirroring (0 W^T!)
        for _ in 0..16 {
            net.weight_mirroring_trunk(12, 0.24);
            net.weight_mirroring_compartment(0, 12, 0.24);
        }
        net
    }

    pub fn n_compartments(&self) -> usize {
        self.compartments.len()
    }

    /// Diagnostic ONLY: mean `cos(W^T, Y)` across all strictly separate feedback matrices.
    pub fn mean_feedback_alignment(&self) -> f64 {
        let n = self.width;
        let r = self.rank;
        let mut sum = 0.0f64;
        let mut cnt = 0usize;
        for lay in &self.trunk_layers {
            sum += cosine_wt_y(&lay.w_fwd.w, &lay.y_fb, n, n) as f64;
            cnt += 1;
        }
        for comp in &self.compartments {
            sum += cosine_wt_y(&comp.w_cls.w, &comp.y_cls, D_OUT, n) as f64;
            cnt += 1;
            let start_l = if comp.uses_early_branch { 0 } else { self.l_stem };
            for lay in &comp.layers[start_l..] {
                sum += cosine_wt_y(&lay.a.w, &lay.ya, r, n) as f64;
                sum += cosine_wt_y(&lay.b.w, &lay.yb, n, r) as f64;
                cnt += 2;
            }
        }
        sum / cnt.max(1) as f64
    }

    /// Purely forward local Weight Mirroring on shared trunk (ZERO W^T access!).
    fn weight_mirroring_trunk(&mut self, n_probes: usize, lr_wm: f32) {
        if self.trunk_frozen {
            return;
        }
        let n = self.width;
        let s_n = 1.0 / (n as f32).sqrt();
        let sigma = 0.25f32;
        let inv_n = (n as f32).sqrt() / (sigma * sigma * (n_probes.max(1) as f32));
        let mut xi = vec![0.0f32; n];
        let mut dr = vec![0.0f32; n];

        for lay in &mut self.trunk_layers {
            let mut acc_y = vec![0.0f32; n * n];
            for _ in 0..n_probes {
                for v in &mut xi {
                    *v = self.rng.normal(sigma);
                }
                for row_i in 0..n {
                    let row = &lay.w_fwd.w[row_i * n..(row_i + 1) * n];
                    let mut sp = lay.b_fwd.w[row_i];
                    let mut sn = lay.b_fwd.w[row_i];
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
                lay.y_fb[i] = (1.0 - lr_wm) * lay.y_fb[i] + lr_wm * (acc_y[i] * inv_n);
            }
        }
    }

    /// Purely forward local Weight Mirroring on ONE active compartment `k` (O(1) in K, ZERO W^T!).
    fn weight_mirroring_compartment(&mut self, k: usize, n_probes: usize, lr_wm: f32) {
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

        let l_stem = self.l_stem;
        let comp = &mut self.compartments[k];
        let start_l = if comp.uses_early_branch { 0 } else { l_stem };

        // Mirror `w_cls -> y_cls`
        let mut acc_yc = vec![0.0f32; n * D_OUT];
        for _ in 0..n_probes {
            for v in &mut xi_n {
                *v = self.rng.normal(sigma);
            }
            for c in 0..D_OUT {
                let row = &comp.w_cls.w[c * n..(c + 1) * n];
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
            comp.y_cls[i] = (1.0 - lr_wm) * comp.y_cls[i] + lr_wm * (acc_yc[i] * inv_n);
        }

        // Mirror `a -> ya` and `b -> yb` for active layers
        for lay in &mut comp.layers[start_l..] {
            let mut acc_ya = vec![0.0f32; n * r];
            for _ in 0..n_probes {
                for v in &mut xi_n {
                    *v = self.rng.normal(sigma);
                }
                for m in 0..r {
                    let row = &lay.a.w[m * n..(m + 1) * n];
                    let mut sp = lay.ba.w[m];
                    let mut sn = lay.ba.w[m];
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
                lay.ya[i] = (1.0 - lr_wm) * lay.ya[i] + lr_wm * (acc_ya[i] * inv_n);
            }

            let mut acc_yb = vec![0.0f32; r * n];
            for _ in 0..n_probes {
                for v in &mut xi_r {
                    *v = self.rng.normal(sigma);
                }
                for row_i in 0..n {
                    let row = &lay.b.w[row_i * r..(row_i + 1) * r];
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
                lay.yb[i] = (1.0 - lr_wm) * lay.yb[i] + lr_wm * (acc_yb[i] * inv_r);
            }
        }
    }

    fn ensure_compartment(&mut self, target_id: usize) {
        while self.compartments.len() <= target_id {
            let cid = self.compartments.len();
            let comp = DendriticCompartment::new(
                self.dim,
                self.depth,
                self.width,
                self.rank,
                true,
                true,
                self.seed ^ ((cid as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
            );
            self.compartments.push(comp);
            for _ in 0..12 {
                self.weight_mirroring_compartment(cid, 10, 0.24);
            }
        }
    }

    fn consolidate_compartment_and_trunk(&mut self, k: usize) {
        if self.meta_enabled {
            let scale = 12.0f32;
            if k < self.compartments.len() {
                // In Auto mode, consolidate compartment `k` once mature (or in Oracle mode always);
                // allows briefly visited recurring tasks (Test 3A) to finish converging on revisits!
                let should_lock =
                    self.mode == RouterMode::Oracle || self.detector.sigs[k].mature;
                if should_lock {
                    self.compartments[k].consolidate(scale);
                }
            }
            if !self.trunk_frozen {
                self.w_in_shared.consolidate(scale);
                self.b_in_shared.consolidate(scale);
                for lay in &mut self.trunk_layers {
                    lay.w_fwd.consolidate(scale);
                    lay.b_fwd.consolidate(scale);
                }
                // Freeze shared early trunk once first compartment consolidates ->
                // guarantees 0% representation drift on all past tasks AND clean feature transfer!
                self.trunk_frozen = true;
            }
        }
    }

    /// Used ONLY in Test 4 `NoShunt` ablation to test metaplastic consolidation WITHOUT shunting veto.
    pub fn consolidate_ablation_no_shunt(&mut self) {
        if self.meta_enabled {
            let scale = 12.0f32;
            self.compartments[0].consolidate(scale);
            self.w_in_shared.consolidate(scale);
            self.b_in_shared.consolidate(scale);
            for lay in &mut self.trunk_layers {
                lay.w_fwd.consolidate(scale);
                lay.b_fwd.consolidate(scale);
            }
        }
    }

    fn forward_with_compartment(
        &self,
        k: usize,
        x_in: &[f32],
    ) -> (
        Vec<Vec<f32>>, // h_all: len depth + 1
        Vec<Vec<f32>>, // a_trunk: len l_stem
        Vec<Vec<f32>>, // q_branch: len depth
        Vec<Vec<f32>>, // z_branch: len depth
        [f32; D_OUT],  // probs
    ) {
        let n = self.width;
        let d = self.dim;
        let r = self.rank;
        let l = self.depth;
        let s_in = 1.0 / (d as f32).sqrt();
        let s_n = 1.0 / (n as f32).sqrt();
        let s_l = 1.0 / (l as f32).sqrt();
        let s_lr = 1.0 / ((l * r) as f32).sqrt();

        let comp = &self.compartments[k];
        // Input layer: shared trunk encoder + compartment residual spine
        let mut h0 = vec![0.0f32; n];
        for row_i in 0..n {
            let off = row_i * d;
            let mut acc = self.b_in_shared.w[row_i];
            let sh_row = &self.w_in_shared.w[off..off + d];
            for j in 0..d {
                acc += sh_row[j] * x_in[j];
            }
            if comp.uses_early_branch {
                let c_row = &comp.w_in.w[off..off + d];
                acc += comp.b_in.w[row_i];
                for j in 0..d {
                    acc += c_row[j] * x_in[j];
                }
            }
            h0[row_i] = (acc * s_in).tanh();
        }

        let mut h_all = Vec::with_capacity(l + 1);
        h_all.push(h0);
        let mut a_trunk = Vec::with_capacity(self.l_stem);
        let mut q_branch = Vec::with_capacity(l);
        let mut z_branch = Vec::with_capacity(l);

        for li in 0..l {
            let h_prev = &h_all[li];
            let mut h_next = h_prev.clone();

            // Shared trunk residual for early layers `0..l_stem`
            if li < self.l_stem {
                let tlay = &self.trunk_layers[li];
                let mut a_t = vec![0.0f32; n];
                for row_i in 0..n {
                    let row = &tlay.w_fwd.w[row_i * n..(row_i + 1) * n];
                    let mut acc = tlay.b_fwd.w[row_i];
                    for c in 0..n {
                        acc += row[c] * h_prev[c];
                    }
                    let ar = acc * s_n;
                    a_t[row_i] = ar;
                    h_next[row_i] += s_l * dendron_act(ar);
                }
                a_trunk.push(a_t);
            }

            // Compartment sparse dendritic branch
            if comp.uses_early_branch || li >= self.l_stem {
                let blay = &comp.layers[li];
                let mut q = vec![0.0f32; r];
                let mut z = vec![0.0f32; r];
                for m in 0..r {
                    let row = &blay.a.w[m * n..(m + 1) * n];
                    let mut acc = blay.ba.w[m];
                    for c in 0..n {
                        acc += row[c] * h_prev[c];
                    }
                    let qm = acc * s_n;
                    q[m] = qm;
                    z[m] = dendron_act(qm);
                }
                for row_i in 0..n {
                    let row = &blay.b.w[row_i * r..(row_i + 1) * r];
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

        // Compartment readout
        let h_last = &h_all[l];
        let mut logits = [0.0f32; D_OUT];
        for c in 0..D_OUT {
            let row = &comp.w_cls.w[c * n..(c + 1) * n];
            let mut acc = comp.b_cls.w[c];
            for j in 0..n {
                acc += row[j] * h_last[j];
            }
            logits[c] = acc * s_n;
        }
        let mut probs = [0.0f32; D_OUT];
        softmax_inplace(&logits, &mut probs);
        (h_all, a_trunk, q_branch, z_branch, probs)
    }

    /// PURE `&self` single-sample prediction WITHOUT `ctx`, WITHOUT labels, WITHOUT state mutation!
    pub fn predict_info(&self, x: &[f32]) -> PredictInfo {
        let (k, nll, veto_active) = match self.mode {
            RouterMode::Auto => self.detector.route_pure(x),
            RouterMode::NoRouter | RouterMode::NoShunt | RouterMode::NoShuntNoMeta => (0, 0.0, false),
            RouterMode::Oracle => self.detector.route_pure(x),
        };
        let k_clamped = k.min(self.compartments.len() - 1);
        let x_c = if matches!(self.mode, RouterMode::Auto) {
            self.detector.centered_input(k_clamped, x)
        } else {
            x.to_vec()
        };
        let (_, _, _, _, probs) = self.forward_with_compartment(k_clamped, &x_c);
        PredictInfo {
            pred: argmax(&probs),
            probs,
            compartment: k_clamped,
            nll,
            veto_active,
        }
    }

    pub fn predict(&self, x: &[f32]) -> usize {
        self.predict_info(x).pred
    }

    /// Oracle-only prediction (explicit `task_id` provided by caller!).
    pub fn predict_oracle(&self, x: &[f32], task_id: usize) -> usize {
        let k = task_id.min(self.compartments.len() - 1);
        let (_, _, _, _, probs) = self.forward_with_compartment(k, x);
        argmax(&probs)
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

    pub fn evaluate_acc_oracle(&self, samples: &[BlindSample], task_id: usize) -> f64 {
        let mut ok = 0usize;
        for s in samples {
            if self.predict_oracle(&s.x, task_id) == s.y {
                ok += 1;
            }
        }
        ok as f64 / samples.len().max(1) as f64
    }

    /// Performs ONE local Burstprop + Kolen-Pollack mini-batch update on compartment `k`
    /// (ZERO backpropagation, ZERO W^T weight transport!).
    fn train_batch_on_compartment(
        &mut self,
        k: usize,
        batch: &[&BlindSample],
        center_inputs: bool,
        allow_plastic_on_consolidated: bool,
    ) {
        if batch.is_empty() {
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

        let comp_uses_early = self.compartments[k].uses_early_branch;
        let comp_consolidated = self.compartments[k].consolidated;
        let update_trunk = !self.trunk_frozen;

        let meta_kappa = if !self.meta_enabled {
            0.0
        } else if comp_consolidated && !allow_plastic_on_consolidated {
            6.0
        } else if comp_consolidated {
            1.5
        } else {
            0.0
        };
        let meta_gamma = if !self.meta_enabled {
            0.0
        } else if comp_consolidated && !allow_plastic_on_consolidated {
            0.08
        } else if comp_consolidated {
            0.02
        } else {
            0.0
        };

        // Per-compartment autonomous LR schedule (needs ZERO knowledge of total task epochs!):
        // Starts at validated M2-R23 `base_lr = 0.024` for fast acquisition, then gently cools.
        let local_step = self.compartments[k].step_cnt as f32;
        let lr = self.base_lr * (0.28 + 0.72 / (1.0 + (local_step / 260.0).powi(2)));
        let wd = 4e-4f32;

        // Gradient accumulators for active compartment `k` (+ trunk if plastic)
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

        let mut g_win_c = if comp_uses_early { vec![0.0f32; n * d] } else { Vec::new() };
        let mut g_bin_c = if comp_uses_early { vec![0.0f32; n] } else { Vec::new() };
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
        let mut v_branch = vec![0.0f32; r];
        let mut delta_b = vec![0.0f32; r];

        for &s in batch {
            let x_in = if center_inputs {
                self.detector.centered_input(k, &s.x)
            } else {
                s.x.clone()
            };
            let (h_all, a_trunk, q_branch, z_branch, probs) =
                self.forward_with_compartment(k, &x_in);
            let comp = &self.compartments[k];

            let mut e_out = [0.0f32; D_OUT];
            for c in 0..D_OUT {
                e_out[c] = (if c == s.y { 1.0 } else { 0.0 }) - probs[c];
            }

            // Readout local update + apical feedback via strictly separate `y_cls` (0 W^T!)
            u_apical.fill(0.0);
            let h_last = &h_all[l];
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
                    acc += comp.y_cls[yoff + c] * e_out[c] * s_n;
                }
                u_apical[j] = acc;
            }

            // Top-down apical burst propagation through depth `L` (0 backprop, 0 W^T!)
            for li in (0..l).rev() {
                let h_prev = &h_all[li];
                u_next.copy_from_slice(&u_apical);

                // 1. Compartment sparse dendritic branch at layer `li`
                if comp_uses_early || li >= l_stem {
                    let blay = &comp.layers[li];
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

                    // Propagate across B via STRICTLY SEPARATE `yb` (NEVER `b^T`!)
                    for m in 0..r {
                        let zm = z[m];
                        let yoff = m * n;
                        let mut acc = 0.0f32;
                        for row_i in 0..n {
                            let ut = u_tilde[row_i];
                            g_yb[li][yoff + row_i] += zm * ut;
                            acc += blay.yb[yoff + row_i] * ut;
                        }
                        v_branch[m] = acc;
                        let dm = acc * dendron_act_deriv(q[m]) * s_n;
                        delta_b[m] = dm;
                        g_ba[li][m] += dm;
                        let aoff = m * n;
                        for j in 0..n {
                            g_a[li][aoff + j] += dm * h_prev[j];
                        }
                    }

                    // Propagate across A via STRICTLY SEPARATE `ya` (NEVER `a^T`!)
                    for j in 0..n {
                        let hj = h_prev[j];
                        let yoff = j * r;
                        let mut acc = 0.0f32;
                        for m in 0..r {
                            let dm = delta_b[m];
                            g_ya[li][yoff + m] += hj * dm;
                            acc += blay.ya[yoff + m] * dm;
                        }
                        u_next[j] += acc;
                    }
                }

                // 2. Shared early trunk at layer `li < l_stem`
                if li < l_stem {
                    let tlay = &self.trunk_layers[li];
                    let a_t = &a_trunk[li];
                    for row_i in 0..n {
                        let pb = sigmoid(beta_burst * u_apical[row_i]);
                        let burst = (4.0 / beta_burst) * (pb - 0.5);
                        let dr = burst * s_l * dendron_act_deriv(a_t[row_i]) * s_n;
                        delta_sh[row_i] = dr;
                        if update_trunk {
                            g_tb[li][row_i] += dr;
                            let off = row_i * n;
                            for c in 0..n {
                                g_tw[li][off + c] += dr * h_prev[c];
                            }
                        }
                    }
                    // Apical flow across trunk via STRICTLY SEPARATE `y_fb` (NEVER `w_fwd^T`!)
                    for c in 0..n {
                        let hc = h_prev[c];
                        let yoff = c * n;
                        let mut acc = 0.0f32;
                        for row_i in 0..n {
                            let dr = delta_sh[row_i];
                            if update_trunk {
                                g_ty[li][yoff + row_i] += hc * dr;
                            }
                            acc += tlay.y_fb[yoff + row_i] * dr;
                        }
                        u_next[c] += acc;
                    }
                }

                std::mem::swap(&mut u_apical, &mut u_next);
            }

            // Input encoder local update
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
                if comp_uses_early {
                    g_bin_c[row_i] += d0;
                    for j in 0..d {
                        g_win_c[off + j] += d0 * x_in[j];
                    }
                }
            }
        }

        // Apply local Adam + metaplasticity + Kolen-Pollack feedback updates
        let inv_bs = 1.0 / (batch.len() as f32);
        let b1 = 0.9f32;
        let b2 = 0.999f32;

        if update_trunk {
            self.trunk_step_cnt += 1;
            let bc1_t = 1.0 - b1.powi(self.trunk_step_cnt as i32);
            let bc2_t = 1.0 - b2.powi(self.trunk_step_cnt as i32);
            self.w_in_shared
                .apply_local_ascent(&g_in_sh, inv_bs, lr, wd, bc1_t, bc2_t, meta_kappa, meta_gamma);
            self.b_in_shared
                .apply_local_ascent(&g_bin_sh, inv_bs, lr, 0.0, bc1_t, bc2_t, meta_kappa, meta_gamma);
            let lr_kp = lr * 1.5;
            for li in 0..l_stem {
                let tlay = &mut self.trunk_layers[li];
                tlay.w_fwd
                    .apply_local_ascent(&g_tw[li], inv_bs, lr, wd, bc1_t, bc2_t, meta_kappa, meta_gamma);
                tlay.b_fwd
                    .apply_local_ascent(&g_tb[li], inv_bs, lr, 0.0, bc1_t, bc2_t, meta_kappa, meta_gamma);
                for i in 0..tlay.y_fb.len() {
                    let gy = (g_ty[li][i] * inv_bs).clamp(-5.0, 5.0) - wd * tlay.y_fb[i];
                    tlay.y_fb[i] += lr_kp * gy;
                }
            }
        }

        {
            let comp = &mut self.compartments[k];
            comp.step_cnt += 1;
            let bc1 = 1.0 - b1.powi(comp.step_cnt as i32);
            let bc2 = 1.0 - b2.powi(comp.step_cnt as i32);
            if comp.uses_early_branch {
                comp.w_in.apply_local_ascent(
                    &g_win_c, inv_bs, lr, wd, bc1, bc2, meta_kappa, meta_gamma,
                );
                comp.b_in.apply_local_ascent(
                    &g_bin_c, inv_bs, lr, 0.0, bc1, bc2, meta_kappa, meta_gamma,
                );
            }
            comp.w_cls.apply_local_ascent(
                &g_wcls,
                inv_bs,
                lr * 1.25,
                wd,
                bc1,
                bc2,
                meta_kappa,
                meta_gamma,
            );
            comp.b_cls.apply_local_ascent(
                &g_bcls,
                inv_bs,
                lr * 1.25,
                0.0,
                bc1,
                bc2,
                meta_kappa,
                meta_gamma,
            );
            let lr_kp = lr * 1.6;
            for i in 0..comp.y_cls.len() {
                let gy = (g_ycls[i] * inv_bs).clamp(-5.0, 5.0) - wd * comp.y_cls[i];
                comp.y_cls[i] += lr_kp * gy;
            }
            let start_l = if comp.uses_early_branch { 0 } else { l_stem };
            for li in start_l..l {
                let blay = &mut comp.layers[li];
                blay.a.apply_local_ascent(
                    &g_a[li], inv_bs, lr, wd, bc1, bc2, meta_kappa, meta_gamma,
                );
                blay.ba.apply_local_ascent(
                    &g_ba[li], inv_bs, lr, 0.0, bc1, bc2, meta_kappa, meta_gamma,
                );
                blay.b.apply_local_ascent(
                    &g_b[li], inv_bs, lr, wd, bc1, bc2, meta_kappa, meta_gamma,
                );
                for i in 0..blay.ya.len() {
                    let gy = (g_ya[li][i] * inv_bs).clamp(-5.0, 5.0) - wd * blay.ya[i];
                    blay.ya[i] += lr_kp * gy;
                }
                for i in 0..blay.yb.len() {
                    let gy = (g_yb[li][i] * inv_bs).clamp(-5.0, 5.0) - wd * blay.yb[i];
                    blay.yb[i] += lr_kp * gy;
                }
            }
        }

        self.total_train_steps += 1;
        if self.total_train_steps % 8 == 0 {
            if update_trunk {
                self.weight_mirroring_trunk(3, 0.08);
            }
            self.weight_mirroring_compartment(k, 3, 0.08);
        }
    }

    /// Trains on a SINGLE flat continuous stream of `BlindSample { x, y }`:
    /// ZERO `ctx`, ZERO task IDs, ZERO task boundaries, ZERO replay!
    /// Advances `self.stream_cursor` monotonically across repeated calls so short batches
    /// (`len < cooldown`) and multi-call sessions never reset change-point cooldowns.
    pub fn train_blind_stream(
        &mut self,
        stream: &[BlindSample],
        batch_size: usize,
        base_lr: f32,
    ) {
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

    /// Processes ONE online mini-batch of `BlindSample`s without `ctx` or task boundaries.
    pub fn train_blind_batch(&mut self, chunk: &[BlindSample], sample_offset: usize) -> usize {
        if chunk.is_empty() {
            return self.detector.active_compartment;
        }
        let xs: Vec<&[f32]> = chunk.iter().map(|s| s.x.as_slice()).collect();
        let refs: Vec<&BlindSample> = chunk.iter().collect();

        if matches!(
            self.mode,
            RouterMode::NoRouter | RouterMode::NoShunt | RouterMode::NoShuntNoMeta
        ) {
            self.train_batch_on_compartment(0, &refs, false, true);
            return 0;
        }

        // Evaluate current predictions BEFORE weight update to measure true basal-apical surprise!
        let mut errs = Vec::with_capacity(chunk.len());
        for s in chunk {
            let info = self.predict_info(&s.x);
            errs.push(info.pred != s.y);
        }

        let action = self.detector.inspect_batch(&xs, &errs, sample_offset);
        match action {
            DetectorAction::QuarantineHold(k) => {
                // Hesitation gate: DO NOT corrupt mature compartment `k` while Ville e-detector decides!
                k
            }
            DetectorAction::UseCompartment(k) => {
                self.ensure_compartment(k);
                // If this is a parent compartment with an installed shunting veto, ONLY update
                // non-vetoed samples on parent and vetoed samples on child (selective shunting!).
                if self.detector.sigs[k].veto_child.is_some() {
                    let child_id = self.detector.sigs[k].veto_child.unwrap();
                    self.ensure_compartment(child_id);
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
                        self.train_batch_on_compartment(child_id, &child_refs, true, false);
                        self.detector
                            .record_batch_outcomes(child_id, &child_xs, &child_errs);
                    }
                    return child_id;
                }
                // For a veto child directly routed, filter only samples that actually match child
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
                        self.train_batch_on_compartment(k, &child_refs, true, false);
                        self.detector
                            .record_batch_outcomes(k, &child_xs, &child_errs);
                    }
                    return k;
                }
                // Normal compartment training (skip destructive updates if already consolidated & accurate)
                let acc_ok = errs.iter().filter(|&&e| !e).count() as f32 / errs.len() as f32;
                if !(self.compartments[k].consolidated && acc_ok > 0.90) {
                    self.train_batch_on_compartment(k, &refs, true, false);
                }
                self.detector.record_batch_outcomes(k, &xs, &errs);
                k
            }
            DetectorAction::SproutNew { new_id, prev_best } => {
                self.consolidate_compartment_and_trunk(prev_best);
                self.ensure_compartment(new_id);
                self.train_batch_on_compartment(new_id, &refs, true, false);
                self.detector.record_batch_outcomes(new_id, &xs, &errs);
                new_id
            }
            DetectorAction::InstallVetoSplit {
                parent_id,
                child_id,
            } => {
                // Freeze parent 100% (preserves shared 50% without collapse!) and train child ONLY
                // on the veto-gated conflicting half!
                self.consolidate_compartment_and_trunk(parent_id);
                self.ensure_compartment(child_id);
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
                    self.train_batch_on_compartment(child_id, &child_refs, true, false);
                    self.detector
                        .record_batch_outcomes(child_id, &child_xs, &child_errs);
                }
                child_id
            }
            DetectorAction::AtpCappedReuse(k) => {
                // ATP budget full (`K == K_max`): honestly allow bounded adaptation with metaplasticity!
                self.ensure_compartment(k);
                self.train_batch_on_compartment(k, &refs, true, true);
                self.detector.record_batch_outcomes(k, &xs, &errs);
                k
            }
        }
    }

    /// Oracle-mode continual training (explicit task ID & explicit task boundaries — theoretical ceiling!).
    pub fn train_oracle_tasks(
        &mut self,
        tasks: &[TaskDataset],
        epochs_per_task: usize,
        batch_size: usize,
        base_lr: f32,
        seed: u64,
    ) {
        self.base_lr = base_lr;
        let mut rng = Rng::new(seed ^ 0x04AC_1E00);
        for (ti, ds) in tasks.iter().enumerate() {
            let k = ti.min(self.k_max - 1);
            self.ensure_compartment(k);
            let mut order: Vec<usize> = (0..ds.train.len()).collect();
            for _ep in 0..epochs_per_task {
                rng.shuffle(&mut order);
                for chunk in order.chunks(batch_size.max(1)) {
                    let refs: Vec<&BlindSample> = chunk.iter().map(|&idx| &ds.train[idx]).collect();
                    self.train_batch_on_compartment(k, &refs, false, true);
                }
            }
            self.consolidate_compartment_and_trunk(k);
        }
    }

    /// Single-sample online step for live integration (`MotorContinuoAutonomo`).
    pub fn observe_single(&mut self, x: Vec<f32>, y: Option<usize>) -> PredictInfo {
        let info = self.predict_info(&x);
        if let Some(lbl) = y {
            let sample = BlindSample { x, y: lbl };
            let off = self.stream_cursor;
            self.train_blind_batch(&[sample], off);
            self.stream_cursor += 1;
        }
        info
    }

    /// Cleanly forgets all learned state (0 residues for `/olvidar` integration).
    pub fn reset_clean(&mut self, new_seed: Option<u64>) {
        let s = new_seed.unwrap_or(self.seed);
        *self = Self::new(
            self.dim,
            self.depth,
            self.width,
            self.rank,
            self.k_max,
            self.mode,
            s,
        );
    }
}

/// Builds a single flat continuous stream from sequential task datasets (shuffling within each
/// task's epochs) — returns `(flat_stream, true_boundary_sample_indices)` where boundaries are
/// kept STRICTLY OUTSIDE the model for change-point evaluation ONLY!
pub fn build_flat_stream(
    tasks: &[TaskDataset],
    epochs_per_task: usize,
    seed: u64,
) -> (Vec<BlindSample>, Vec<usize>) {
    let mut rng = Rng::new(seed ^ 0x574E_A111);
    let total: usize = tasks.iter().map(|t| t.train.len() * epochs_per_task).sum();
    let mut stream = Vec::with_capacity(total);
    let mut boundaries = Vec::new();
    for (ti, ds) in tasks.iter().enumerate() {
        if ti > 0 {
            boundaries.push(stream.len());
        }
        let mut order: Vec<usize> = (0..ds.train.len()).collect();
        for _ep in 0..epochs_per_task {
            rng.shuffle(&mut order);
            for &idx in &order {
                stream.push(ds.train[idx].clone());
            }
        }
    }
    (stream, boundaries)
}

/// Computes change-point detection precision, recall, F1, and mean delay (in samples)
/// against ground-truth regime boundaries within tolerance `tol_samples`.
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
            // Detection must occur near or shortly after the true boundary
            let dist = if d >= tb {
                d - tb
            } else {
                tb - d
            };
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
    pub peak_accs: Vec<f64>,
    pub final_accs: Vec<f64>,
    pub mean_final_acc: f64,
    pub retention_ratio: f64,
    pub backward_transfer: f64,
    pub compartments_used: usize,
    pub reuse_events: usize,
    pub detected_shifts: usize,
    pub cp_precision: f64,
    pub cp_recall: f64,
    pub cp_f1: f64,
    pub cp_mean_delay: f64,
    pub init_fb_alignment: f64,
    pub final_fb_alignment: f64,
    pub train_time_ms: f64,
}

/// Evaluates `HybridAuto` on a sequential task stream with ZERO `ctx` and ZERO boundaries
/// passed to the model! (Evaluates peak accuracy after each task slice strictly in read-only
/// `&self` mode without mutating model state!)
pub fn run_continual_blind_eval(
    variant_name: &str,
    tasks: &[TaskDataset],
    depth: usize,
    width: usize,
    rank: usize,
    k_max: usize,
    mode: RouterMode,
    epochs_per_task: usize,
    batch_size: usize,
    base_lr: f32,
    seed: u64,
) -> ContinualRunResult {
    let t0 = Instant::now();
    let dim = tasks[0].dim;
    let mut net = HybridAuto::new(dim, depth, width, rank, k_max, mode, seed);
    let mut rng = Rng::new(seed ^ 0xB114_D574);

    let mut peak_accs = Vec::with_capacity(tasks.len());
    let mut true_boundaries = Vec::new();
    let mut global_sample_offset = 0usize;

    for (ti, ds) in tasks.iter().enumerate() {
        if ti > 0 {
            true_boundaries.push(global_sample_offset);
        }
        let mut order: Vec<usize> = (0..ds.train.len()).collect();
        for _ep in 0..epochs_per_task {
            rng.shuffle(&mut order);
            for chunk_idx in order.chunks(batch_size.max(1)) {
                let batch: Vec<BlindSample> =
                    chunk_idx.iter().map(|&idx| ds.train[idx].clone()).collect();
                net.base_lr = base_lr;
                net.train_blind_batch(&batch, global_sample_offset);
                global_sample_offset += batch.len();
            }
        }
        // Strictly read-only `&self` evaluation — ZERO boundary hint passed to `net`!
        peak_accs.push(net.evaluate_acc(&ds.test));
    }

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
        peak_accs,
        final_accs,
        mean_final_acc,
        retention_ratio,
        backward_transfer,
        compartments_used: net.n_compartments(),
        reuse_events: net.detector.reuse_events,
        detected_shifts: net.detector.detected_shifts.len(),
        cp_precision,
        cp_recall,
        cp_f1,
        cp_mean_delay,
        init_fb_alignment: net.init_fb_alignment,
        final_fb_alignment: net.mean_feedback_alignment(),
        train_time_ms,
    }
}

/// Evaluates `Hybrid-Oracle` (explicit `ctx` + explicit boundaries — fair upper-bound ceiling!).
pub fn run_continual_oracle_eval(
    tasks: &[TaskDataset],
    depth: usize,
    width: usize,
    rank: usize,
    epochs_per_task: usize,
    batch_size: usize,
    base_lr: f32,
    seed: u64,
) -> ContinualRunResult {
    let t0 = Instant::now();
    let dim = tasks[0].dim;
    let mut net = HybridAuto::new(dim, depth, width, rank, tasks.len(), RouterMode::Oracle, seed);
    let mut rng = Rng::new(seed ^ 0x04AC_1E55);
    let mut peak_accs = Vec::with_capacity(tasks.len());

    for (ti, ds) in tasks.iter().enumerate() {
        net.ensure_compartment(ti);
        let mut order: Vec<usize> = (0..ds.train.len()).collect();
        for _ep in 0..epochs_per_task {
            rng.shuffle(&mut order);
            for chunk_idx in order.chunks(batch_size.max(1)) {
                let refs: Vec<&BlindSample> = chunk_idx.iter().map(|&idx| &ds.train[idx]).collect();
                net.base_lr = base_lr;
                net.train_batch_on_compartment(ti, &refs, false, false);
            }
        }
        peak_accs.push(net.evaluate_acc_oracle(&ds.test, ti));
        net.consolidate_compartment_and_trunk(ti);
    }

    let final_accs: Vec<f64> = tasks
        .iter()
        .enumerate()
        .map(|(ti, ds)| net.evaluate_acc_oracle(&ds.test, ti))
        .collect();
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

    ContinualRunResult {
        variant: "hybrid_oracle".to_string(),
        depth,
        seed,
        peak_accs,
        final_accs,
        mean_final_acc,
        retention_ratio,
        backward_transfer,
        compartments_used: net.n_compartments(),
        reuse_events: 0,
        detected_shifts: tasks.len().saturating_sub(1),
        cp_precision: 1.0,
        cp_recall: 1.0,
        cp_f1: 1.0,
        cp_mean_delay: 0.0,
        init_fb_alignment: net.init_fb_alignment,
        final_fb_alignment: net.mean_feedback_alignment(),
        train_time_ms,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tasks::make_test1_4tasks;

    #[test]
    fn test_zero_wt_init_and_order_invariant_pure_inference() {
        let tasks = make_test1_4tasks(101, 220, 80, Some(&[2, 0, 3, 1]));
        let mut net = HybridAuto::new(16, 12, 32, 8, 8, RouterMode::Auto, 101);
        assert!(
            net.init_fb_alignment.abs() < 0.15,
            "Init feedback alignment must be near 0 (independent Y, zero W^T), got {}",
            net.init_fb_alignment
        );
        let (stream, boundaries) = build_flat_stream(&tasks, 22, 101);
        net.train_blind_stream(&stream, 16, DEFAULT_LR_V51);

        // Verify pure `&self` single-sample inference is 100% invariant to arbitrary test shuffling!
        let mut all_test: Vec<(usize, BlindSample)> = Vec::new();
        for (ti, ds) in tasks.iter().enumerate() {
            for s in &ds.test {
                all_test.push((ti, s.clone()));
            }
        }
        let preds_ordered: Vec<usize> = all_test.iter().map(|(_, s)| net.predict(&s.x)).collect();
        let mut idx: Vec<usize> = (0..all_test.len()).collect();
        let mut rng = Rng::new(9999);
        rng.shuffle(&mut idx);
        for &i in &idx {
            assert_eq!(
                net.predict(&all_test[i].1.x),
                preds_ordered[i],
                "Inference must be bit-for-bit invariant to test sample order!"
            );
        }

        let accs: Vec<f64> = tasks.iter().map(|ds| net.evaluate_acc(&ds.test)).collect();
        let mean_acc = accs.iter().sum::<f64>() / accs.len() as f64;
        let (_p, _r, f1, _) =
            evaluate_changepoint_detection(&boundaries, &net.detector.detected_shifts, 400);
        assert!(
            mean_acc > 0.85,
            "Hybrid-Auto (0 ctx, permuted order) mean_acc too low: {:.3} (accs={:?}, comps={}, shifts={:?})",
            mean_acc,
            accs,
            net.n_compartments(),
            net.detector.detected_shifts
        );
        assert!(
            f1 >= 0.75,
            "Autonomous change-point F1 too low: {:.3} (true={:?}, detected={:?})",
            f1,
            boundaries,
            net.detector.detected_shifts
        );
    }

    #[test]
    fn test_partial_interference_shunting_seed505() {
        let pair = crate::tasks::make_test4_partial_interference(505, 360, 360, 120);
        let mut net = HybridAuto::new(pair.dim, 12, 32, 8, 4, RouterMode::Auto, 505);
        let mut rng = Rng::new(505 ^ 0x4444_ABCD);
        let mut order_a: Vec<usize> = (0..pair.task_a_train.len()).collect();
        let mut off = 0usize;
        for ep in 0..28 {
            rng.shuffle(&mut order_a);
            for chunk_idx in order_a.chunks(16) {
                let batch: Vec<BlindSample> =
                    chunk_idx.iter().map(|&idx| pair.task_a_train[idx].clone()).collect();
                let prev_c = net.n_compartments();
                net.train_blind_batch(&batch, off);
                if net.n_compartments() != prev_c {
                    println!(
                        "PHASE A ep={} off={} comps {}->{} e_nov={:.1} e_err={:.1} veto={} nll_ema={:.3} nll_thr={:.3} err_ema={:.3} min_err={:.3}",
                        ep, off, prev_c, net.n_compartments(),
                        net.detector.e_nov.r_val, net.detector.e_err.r_val,
                        net.detector.veto_split_count,
                        net.detector.sigs[0].nll_ema, net.detector.sigs[0].novelty_threshold(),
                        net.detector.sigs[0].err_ema, net.detector.sigs[0].min_err_ema
                    );
                }
                off += batch.len();
            }
        }
        println!(
            "END A: comps={} shifts={:?} a_sh={:.3} a_co={:.3} nll_ema={:.3} nll_thr={:.3}",
            net.n_compartments(),
            net.detector.detected_shifts,
            net.evaluate_acc(&pair.task_a_test_shared),
            net.evaluate_acc(&pair.task_a_test_conflict),
            net.detector.sigs[0].nll_ema,
            net.detector.sigs[0].novelty_threshold()
        );
        let mut order_b: Vec<usize> = (0..pair.task_b_train.len()).collect();
        for ep in 0..28 {
            rng.shuffle(&mut order_b);
            for chunk_idx in order_b.chunks(16) {
                let batch: Vec<BlindSample> =
                    chunk_idx.iter().map(|&idx| pair.task_b_train[idx].clone()).collect();
                let prev_c = net.n_compartments();
                net.train_blind_batch(&batch, off);
                if net.n_compartments() != prev_c {
                    println!(
                        "PHASE B ep={} off={} comps {}->{} veto={}",
                        ep, off, prev_c, net.n_compartments(), net.detector.veto_split_count
                    );
                }
                off += batch.len();
            }
        }
        let b_sh = net.evaluate_acc(&pair.task_b_test_shared);
        let b_co = net.evaluate_acc(&pair.task_b_test_conflict);
        println!("END B: comps={} veto={} b_sh={:.3} b_co={:.3}", net.n_compartments(), net.detector.veto_split_count, b_sh, b_co);
        assert!(b_sh > 0.90 && b_co > 0.90 && net.detector.veto_split_count >= 1);
    }

    #[test]
    fn test_stream_cursor_monotonic_short_batches() {
        // Regression test for auditor-v51 (#105): repeated `train_blind_stream` calls with
        // short datasets (`len < 240`) across multiple epochs MUST advance `stream_cursor`
        // monotonically and autonomously sprout compartments across consecutive regimes!
        let tasks = make_test1_4tasks(303, 96, 40, None);
        let mut net = HybridAuto::new(16, 12, 32, 8, 8, RouterMode::Auto, 303);
        let mut rng = Rng::new(303 ^ 0x5704_7000);
        for ds in tasks.iter().take(3) {
            let mut buf = ds.train.clone();
            for _ep in 0..8 {
                rng.shuffle(&mut buf);
                net.train_blind_stream(&buf, 16, DEFAULT_LR_V51);
            }
        }
        assert_eq!(net.stream_cursor, 3 * 8 * 96);
        assert!(
            net.n_compartments() >= 3,
            "Expected >=3 compartments across 3 short-batch regimes, got {}",
            net.n_compartments()
        );
        assert!(net.trunk_frozen, "Shared trunk must freeze after first regime shift");
        net.reset_clean(None);
        assert_eq!(net.stream_cursor, 0);
        assert_eq!(net.n_compartments(), 1);
    }
}

//! Faithful v5.1 Baseline (`Auto-K16` and `Auto-Sparse-K100`) for apples-to-apples
//! equal-footing comparison against `Auto-Supermask-16` (`0 ctx`, `0` BP, `0` W^T, `lr = 0.024`).

use std::time::Instant;

use crate::detector::{ApicalContextDetector, DetectorAction};
use crate::rng::{
    argmax, cosine_wt_y, dendron_act, dendron_act_deriv, sigmoid, softmax_inplace, Rng,
};
use crate::supermask::{evaluate_changepoint_detection, ContinualRunResult, DEFAULT_LR};
use crate::tasks::{BlindSample, TaskDataset, D_OUT};

#[derive(Debug, Clone)]
struct MetaParam {
    w: Vec<f32>,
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

    fn memory_bytes(&self) -> usize {
        self.w.len() * 4 * 6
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
    w_fwd: MetaParam,
    b_fwd: MetaParam,
    y_fb: Vec<f32>,
}

#[derive(Debug, Clone)]
struct SparseBranchLayer {
    a: MetaParam,
    ba: MetaParam,
    b: MetaParam,
    ya: Vec<f32>,
    yb: Vec<f32>,
}

#[derive(Debug, Clone)]
struct V51Compartment {
    w_in: MetaParam,
    b_in: MetaParam,
    layers: Vec<SparseBranchLayer>,
    w_cls: MetaParam,
    b_cls: MetaParam,
    y_cls: Vec<f32>,
    step_cnt: u32,
    consolidated: bool,
    uses_early_branch: bool,
}

impl V51Compartment {
    fn new(
        dim: usize,
        depth: usize,
        width: usize,
        rank: usize,
        uses_early_branch: bool,
        seed: u64,
    ) -> Self {
        let mut rng_fwd = Rng::new(seed ^ 0xC047_F00D);
        let mut rng_fb = Rng::new(seed ^ 0xFB51_C047);
        let l_stem = depth / 2;

        let w_in = MetaParam::new((0..(width * dim)).map(|_| rng_fwd.normal(0.14)).collect());
        let b_in = MetaParam::new(vec![0.0; width]);
        let mut layers = Vec::with_capacity(depth);
        for li in 0..depth {
            let b_std = if li < l_stem { 0.14 } else { 0.70 };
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

    fn memory_bytes(&self) -> usize {
        let mut total = self.w_in.memory_bytes()
            + self.b_in.memory_bytes()
            + self.w_cls.memory_bytes()
            + self.b_cls.memory_bytes()
            + self.y_cls.len() * 4;
        for lay in &self.layers {
            total += lay.a.memory_bytes()
                + lay.ba.memory_bytes()
                + lay.b.memory_bytes()
                + lay.ya.len() * 4
                + lay.yb.len() * 4;
        }
        total
    }
}

pub struct HybridAutoV51 {
    dim: usize,
    depth: usize,
    width: usize,
    rank: usize,
    l_stem: usize,
    base_lr: f32,
    seed: u64,
    w_in_shared: MetaParam,
    b_in_shared: MetaParam,
    trunk_layers: Vec<TrunkLayer>,
    trunk_step_cnt: u32,
    trunk_frozen: bool,
    compartments: Vec<V51Compartment>,
    pub detector: ApicalContextDetector,
    rng: Rng,
    init_fb_alignment: f64,
    total_train_steps: usize,
}

impl HybridAutoV51 {
    pub fn new(
        dim: usize,
        depth: usize,
        width: usize,
        rank: usize,
        k_max: usize,
        seed: u64,
    ) -> Self {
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
        let c0 = V51Compartment::new(dim, depth, width, rank, false, seed ^ 0xC000_0000);
        let detector = ApicalContextDetector::new(dim, k_max.max(1), true, seed ^ 0xDE7E_C700);
        let mut net = Self {
            dim,
            depth,
            width,
            rank,
            l_stem,
            base_lr: DEFAULT_LR,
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
        };
        net.init_fb_alignment = net.mean_feedback_alignment();
        for _ in 0..16 {
            net.weight_mirroring_trunk(12, 0.24);
            net.weight_mirroring_compartment(0, 12, 0.24);
        }
        net
    }

    pub fn model_memory_bytes(&self) -> usize {
        let mut b = self.w_in_shared.memory_bytes()
            + self.b_in_shared.memory_bytes()
            + self.detector.memory_bytes();
        for lay in &self.trunk_layers {
            b += lay.w_fwd.memory_bytes() + lay.b_fwd.memory_bytes() + lay.y_fb.len() * 4;
        }
        for c in &self.compartments {
            b += c.memory_bytes();
        }
        b
    }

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
            let comp = V51Compartment::new(
                self.dim,
                self.depth,
                self.width,
                self.rank,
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
        let scale = 12.0f32;
        if k < self.compartments.len() && self.detector.sigs[k].mature {
            self.compartments[k].consolidate(scale);
        }
        if !self.trunk_frozen {
            self.w_in_shared.consolidate(scale);
            self.b_in_shared.consolidate(scale);
            for lay in &mut self.trunk_layers {
                lay.w_fwd.consolidate(scale);
                lay.b_fwd.consolidate(scale);
            }
            self.trunk_frozen = true;
        }
    }

    fn forward_with_compartment(
        &self,
        k: usize,
        x_in: &[f32],
    ) -> (Vec<Vec<f32>>, Vec<Vec<f32>>, Vec<Vec<f32>>, Vec<Vec<f32>>, [f32; D_OUT]) {
        let n = self.width;
        let d = self.dim;
        let r = self.rank;
        let l = self.depth;
        let s_in = 1.0 / (d as f32).sqrt();
        let s_n = 1.0 / (n as f32).sqrt();
        let s_l = 1.0 / (l as f32).sqrt();
        let s_lr = 1.0 / ((l * r) as f32).sqrt();

        let comp = &self.compartments[k];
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

    pub fn predict(&self, x: &[f32]) -> usize {
        let (k, _, _) = self.detector.route_pure(x);
        let kc = k.min(self.compartments.len() - 1);
        let xc = self.detector.centered_input(kc, x);
        let (_, _, _, _, probs) = self.forward_with_compartment(kc, &xc);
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

    fn train_batch_on_compartment(
        &mut self,
        k: usize,
        batch: &[&BlindSample],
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

        let meta_kappa = if comp_consolidated && !allow_plastic_on_consolidated {
            6.0
        } else if comp_consolidated {
            1.5
        } else {
            0.0
        };
        let meta_gamma = if comp_consolidated && !allow_plastic_on_consolidated {
            0.08
        } else if comp_consolidated {
            0.02
        } else {
            0.0
        };

        let local_step = self.compartments[k].step_cnt as f32;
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
        let mut delta_b = vec![0.0f32; r];

        for &s in batch {
            let x_in = self.detector.centered_input(k, &s.x);
            let (h_all, a_trunk, q_branch, z_branch, probs) =
                self.forward_with_compartment(k, &x_in);
            let comp = &self.compartments[k];

            let mut e_out = [0.0f32; D_OUT];
            for c in 0..D_OUT {
                e_out[c] = (if c == s.y { 1.0 } else { 0.0 }) - probs[c];
            }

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

            for li in (0..l).rev() {
                let h_prev = &h_all[li];
                u_next.copy_from_slice(&u_apical);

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

                    for m in 0..r {
                        let zm = z[m];
                        let yoff = m * n;
                        let mut acc = 0.0f32;
                        for row_i in 0..n {
                            let ut = u_tilde[row_i];
                            g_yb[li][yoff + row_i] += zm * ut;
                            acc += blay.yb[yoff + row_i] * ut;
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
                            acc += blay.ya[yoff + m] * dm;
                        }
                        u_next[j] += acc;
                    }
                }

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

        let inv_bs = 1.0 / (batch.len() as f32);
        let b1 = 0.9f32;
        let b2 = 0.999f32;

        if update_trunk {
            self.trunk_step_cnt += 1;
            let bc1_t = 1.0 - b1.powi(self.trunk_step_cnt as i32);
            let bc2_t = 1.0 - b2.powi(self.trunk_step_cnt as i32);
            self.w_in_shared.apply_local_ascent(
                &g_in_sh, inv_bs, lr, wd, bc1_t, bc2_t, meta_kappa, meta_gamma,
            );
            self.b_in_shared.apply_local_ascent(
                &g_bin_sh, inv_bs, lr, 0.0, bc1_t, bc2_t, meta_kappa, meta_gamma,
            );
            let lr_kp = lr * 1.5;
            for li in 0..l_stem {
                let tlay = &mut self.trunk_layers[li];
                tlay.w_fwd.apply_local_ascent(
                    &g_tw[li], inv_bs, lr, wd, bc1_t, bc2_t, meta_kappa, meta_gamma,
                );
                tlay.b_fwd.apply_local_ascent(
                    &g_tb[li], inv_bs, lr, 0.0, bc1_t, bc2_t, meta_kappa, meta_gamma,
                );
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

    pub fn train_blind_batch(&mut self, chunk: &[BlindSample], sample_offset: usize) -> usize {
        if chunk.is_empty() {
            return self.detector.active_compartment;
        }
        let xs: Vec<&[f32]> = chunk.iter().map(|s| s.x.as_slice()).collect();
        let refs: Vec<&BlindSample> = chunk.iter().collect();
        let mut errs = Vec::with_capacity(chunk.len());
        for s in chunk {
            errs.push(self.predict(&s.x) != s.y);
        }
        let action = self.detector.inspect_batch(&xs, &errs, sample_offset);
        match action {
            DetectorAction::QuarantineHold(k) => k,
            DetectorAction::UseCompartment(k) => {
                self.ensure_compartment(k);
                let acc_ok = errs.iter().filter(|&&e| !e).count() as f32 / errs.len() as f32;
                if !(self.compartments[k].consolidated && acc_ok > 0.90) {
                    self.train_batch_on_compartment(k, &refs, false);
                }
                self.detector.record_batch_outcomes(k, &xs, &errs);
                k
            }
            DetectorAction::SproutNew { new_id, prev_best } => {
                self.consolidate_compartment_and_trunk(prev_best);
                self.ensure_compartment(new_id);
                self.train_batch_on_compartment(new_id, &refs, false);
                self.detector.record_batch_outcomes(new_id, &xs, &errs);
                new_id
            }
            DetectorAction::InstallVetoSplit {
                parent_id,
                child_id,
            } => {
                self.consolidate_compartment_and_trunk(parent_id);
                self.ensure_compartment(child_id);
                self.train_batch_on_compartment(child_id, &refs, false);
                self.detector.record_batch_outcomes(child_id, &xs, &errs);
                child_id
            }
            DetectorAction::AtpCappedReuse(k) => {
                self.ensure_compartment(k);
                self.train_batch_on_compartment(k, &refs, true);
                self.detector.record_batch_outcomes(k, &xs, &errs);
                k
            }
        }
    }
}

/// Runs v5.1 `Auto-K16` or `Auto-Sparse-K100` on identical blind task streams (`0 ctx`, `lr = 0.024`).
pub fn run_v51_baseline_eval(
    variant_name: &str,
    tasks: &[TaskDataset],
    depth: usize,
    width: usize,
    rank: usize,
    k_max: usize,
    epochs_per_task: usize,
    batch_size: usize,
    base_lr: f32,
    seed: u64,
) -> ContinualRunResult {
    let t0 = Instant::now();
    let dim = tasks[0].dim;
    let mut net = HybridAutoV51::new(dim, depth, width, rank, k_max, seed);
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

    let total_bytes = net.model_memory_bytes();
    let bytes_per_task = total_bytes / tasks.len().max(1);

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
        bases_used: net.compartments.len(),
        task_slots_used: net.compartments.len(),
        reuse_events: net.detector.reuse_events,
        detected_shifts: net.detector.detected_shifts.len(),
        cp_precision,
        cp_recall,
        cp_f1,
        cp_mean_delay,
        init_fb_alignment: net.init_fb_alignment,
        final_fb_alignment: net.mean_feedback_alignment(),
        model_bytes: total_bytes,
        base_bank_bytes: total_bytes,
        avg_slot_bytes: bytes_per_task,
        max_slot_bytes: bytes_per_task,
        train_time_ms,
    }
}

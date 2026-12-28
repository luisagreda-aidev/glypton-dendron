//! Variant C: Hybrid Dendron (muPC + Burstprop + Local Intermediate Predictive Supervision
//! + E-Stitch Multi-Hop Compression Shortcuts + Dendritic Apical Shunting & Metaplasticity).
//!
//! ZERO BACKPROPAGATION & ZERO W^T WEIGHT TRANSPORT:
//!   1. Multi-Branch Dendritic Compartments (`B = 4` dendritic branches on sensory/readout somas +
//!      single partitioned `[N x N]` hidden residual matrix per layer — STILL ~40% FEWER total
//!      forward parameters than ResNet-L!):
//!      - Single-task mode: full `N`-width collaboration across all hidden compartments (`g = [1,1,1,1]`).
//!      - Continual mode (ZERO replay!): unsupervised local competitive apical prototypes
//!        (`apical_protos`, learned online from arbitrary unit-norm context vectors — works identically
//!        on one-hot, rotated Hadamard, or arbitrary orthogonal contexts with ZERO hardcoded axes!)
//!        enforce sharp lateral apical shunting (`0.0` on silenced branches, matching `Dendron50.lean`
//!        Bloque 3) + local synaptic metaplasticity `(stiff, anchor)`.
//!   2. Burstprop basal/apical multiplexing with STRICTLY SEPARATE feedback matrices (`y_fb`, `y_cls`,
//!      `y_aux`, `estitch.y2`) learned purely locally via Kolen-Pollack + Weight Mirroring (0 W^T!).
//!   3. Intermediate Local Predictive Supervision at checkpoints (every 4 layers for L>=8, else 2),
//!      using ONLY the final label `y` (ZERO intermediate labels!).
//!   4. E-Stitch Compression Shortcuts `S_{a->b}(h_a) ~ (h_b - h_a)` trained purely locally via
//!      residual distillation, collapsing 12-layer chains into 3 direct hops (16 -> 4 hops).

use std::time::Instant;

use crate::backprop::{build_continual_metrics, compute_evpe_stats, ContinualMetrics, TrainMetrics};
use crate::rng::{
    argmax, cosine_wt_y, dendron_act, dendron_act_deriv, mean_sq, sigmoid, softmax_inplace, Rng,
};
use crate::tasks::{Dataset, Sample, D_CTX, D_IN, D_OUT};

const N_BRANCHES: usize = 4;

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
                // Shunted / inactive synapse: skip completely (prevents Adam L1-collapse from -wd*w!)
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
            let rel = (self.imp_acc[i] / mean_imp).min(8.0);
            if rel > 0.15 {
                self.stiff[i] = (self.stiff[i] + scale * rel).min(50.0);
            }
            self.anchor[i] = self.w[i];
            self.imp_acc[i] = 0.0;
        }
        self.m_adam.fill(0.0);
        self.v_adam.fill(0.0);
    }
}

#[derive(Debug, Clone)]
struct HybridLayer {
    // Single partitioned dendritic matrix `[N * N]` (4 groups of `N/4` rows)
    w_fwd: MetaParam,
    b_fwd: MetaParam,
    // Strictly separate apical feedback matrix `[N * N]` (NEVER reads w_fwd^T!)
    y_fb: Vec<f32>,
}

#[derive(Debug, Clone)]
struct AuxHead {
    layer_idx: usize,
    w_cls: MetaParam, // [D_OUT * N]
    b_cls: MetaParam, // [D_OUT]
    y_cls: Vec<f32>,  // [N * D_OUT] strictly separate!
}

#[derive(Debug, Clone)]
struct EStitchShortcut {
    start_idx: usize,
    end_idx: usize,
    mid_dim: usize,
    w1: MetaParam, // [mid_dim * N]
    b1: MetaParam, // [mid_dim]
    w2: MetaParam, // [N * mid_dim]
    b2: MetaParam, // [N]
    y2: Vec<f32>,  // [mid_dim * N] strictly separate!
    ema_norm_mse: f32,
    gate: f32,
}

#[derive(Debug, Clone)]
pub struct HybridDendron {
    pub depth: usize,
    pub width: usize,
    // 4-branch dendritic sensory input & readout (still ~40% fewer total params than ResNet-L!)
    w_in: Vec<MetaParam>,
    b_in: Vec<MetaParam>,
    layers: Vec<HybridLayer>,
    w_cls: Vec<MetaParam>,
    b_cls: Vec<MetaParam>,
    y_cls: Vec<Vec<f32>>,
    // Unsupervised local competitive apical prototypes (ZERO hardcoded one-hot axes!)
    apical_protos: [[f32; D_CTX]; N_BRANCHES],
    proto_used: [bool; N_BRANCHES],
    aux_heads: Vec<AuxHead>,
    estitches: Vec<EStitchShortcut>,
    step_cnt: u32,
    continual_mode: bool,
    pub init_alignment: f64,
}

#[inline]
fn normalize_ctx(ctx: &[f32; D_CTX]) -> [f32; D_CTX] {
    let mut sq = 0.0f32;
    for &v in ctx {
        sq += v * v;
    }
    let inv = 1.0 / sq.sqrt().max(1e-6);
    let mut out = [0.0f32; D_CTX];
    for i in 0..D_CTX {
        out[i] = ctx[i] * inv;
    }
    out
}

impl HybridDendron {
    pub fn new(depth: usize, width: usize, seed: u64) -> Self {
        let mut rng_fwd = Rng::new(seed ^ 0x47B4_1D00);
        let mut rng_fb = Rng::new(seed ^ 0xFB11_47B4_CC99);

        let mut w_in = Vec::with_capacity(N_BRANCHES);
        let mut b_in = Vec::with_capacity(N_BRANCHES);
        for _ in 0..N_BRANCHES {
            w_in.push(MetaParam::new((0..(width * D_IN)).map(|_| rng_fwd.normal(1.0)).collect()));
            b_in.push(MetaParam::new(vec![0.0; width]));
        }

        let mut layers = Vec::with_capacity(depth);
        for _ in 0..depth {
            layers.push(HybridLayer {
                w_fwd: MetaParam::new((0..(width * width)).map(|_| rng_fwd.normal(0.9)).collect()),
                b_fwd: MetaParam::new(vec![0.0; width]),
                y_fb: (0..(width * width)).map(|_| rng_fb.normal(0.9)).collect(),
            });
        }

        let mut w_cls = Vec::with_capacity(N_BRANCHES);
        let mut b_cls = Vec::with_capacity(N_BRANCHES);
        let mut y_cls = Vec::with_capacity(N_BRANCHES);
        for _ in 0..N_BRANCHES {
            w_cls.push(MetaParam::new((0..(D_OUT * width)).map(|_| rng_fwd.normal(0.8)).collect()));
            b_cls.push(MetaParam::new(vec![0.0; D_OUT]));
            y_cls.push((0..(width * D_OUT)).map(|_| rng_fb.normal(0.8)).collect());
        }

        let stride = if depth >= 8 { 4 } else { 2 };
        let mut aux_heads = Vec::new();
        let mut estitches = Vec::new();
        let mut pos = 0usize;
        while pos < depth {
            let next_pos = (pos + stride).min(depth);
            if next_pos < depth {
                aux_heads.push(AuxHead {
                    layer_idx: next_pos,
                    w_cls: MetaParam::new((0..(D_OUT * width)).map(|_| rng_fwd.normal(0.75)).collect()),
                    b_cls: MetaParam::new(vec![0.0; D_OUT]),
                    y_cls: (0..(width * D_OUT)).map(|_| rng_fb.normal(0.75)).collect(),
                });
            }
            if next_pos - pos >= 2 {
                let mid = (width * 3 / 4).max(16);
                estitches.push(EStitchShortcut {
                    start_idx: pos,
                    end_idx: next_pos,
                    mid_dim: mid,
                    w1: MetaParam::new((0..(mid * width)).map(|_| rng_fwd.normal(0.9)).collect()),
                    b1: MetaParam::new(vec![0.0; mid]),
                    w2: MetaParam::new((0..(width * mid)).map(|_| rng_fwd.normal(0.5)).collect()),
                    b2: MetaParam::new(vec![0.0; width]),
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
            apical_protos: [[0.0; D_CTX]; N_BRANCHES],
            proto_used: [false; N_BRANCHES],
            aux_heads,
            estitches,
            step_cnt: 0,
            continual_mode: false,
            init_alignment: 0.0,
        };
        net.init_alignment = net.mean_feedback_alignment();
        net
    }

    pub fn set_continual_mode(&mut self, enabled: bool) {
        self.continual_mode = enabled;
    }

    /// Unsupervised local 1-shot Hebbian imprinting of a novel apical context vector onto an
    /// uncommitted dendritic compartment (works on ANY unit-norm context: one-hot, rotated Hadamard, etc.).
    fn register_apical_context(&mut self, ctx: &[f32; D_CTX]) {
        if !self.continual_mode {
            return;
        }
        let c_hat = normalize_ctx(ctx);
        let mut best_sim = f32::NEG_INFINITY;
        for b in 0..N_BRANCHES {
            if self.proto_used[b] {
                let mut dot = 0.0f32;
                for k in 0..D_CTX {
                    dot += self.apical_protos[b][k] * c_hat[k];
                }
                if dot > best_sim {
                    best_sim = dot;
                }
            }
        }
        if best_sim < 0.70 {
            if let Some(free_b) = self.proto_used.iter().position(|&u| !u) {
                self.apical_protos[free_b] = c_hat;
                self.proto_used[free_b] = true;
            }
        }
    }

    #[inline]
    fn io_gates(&self, ctx: &[f32; D_CTX]) -> [f32; N_BRANCHES] {
        if !self.continual_mode {
            return [1.0, 0.0, 0.0, 0.0];
        }
        self.competitive_shunt(ctx)
    }

    #[inline]
    fn layer_group_gates(&self, ctx: &[f32; D_CTX]) -> [f32; N_BRANCHES] {
        if !self.continual_mode {
            return [1.0, 1.0, 1.0, 1.0];
        }
        let g = self.competitive_shunt(ctx);
        [g[0] * 2.0, g[1] * 2.0, g[2] * 2.0, g[3] * 2.0]
    }

    #[inline]
    fn competitive_shunt(&self, ctx: &[f32; D_CTX]) -> [f32; N_BRANCHES] {
        let c_hat = normalize_ctx(ctx);
        let mut raw = [-30.0f32; N_BRANCHES];
        let mut max_r = f32::NEG_INFINITY;
        let mut any = false;
        for b in 0..N_BRANCHES {
            if self.proto_used[b] {
                any = true;
                let mut dot = 0.0f32;
                for k in 0..D_CTX {
                    dot += self.apical_protos[b][k] * c_hat[k];
                }
                raw[b] = dot * 12.0;
                if raw[b] > max_r {
                    max_r = raw[b];
                }
            }
        }
        if !any {
            return [1.0, 0.0, 0.0, 0.0];
        }
        let mut g = [0.0f32; N_BRANCHES];
        let mut z = 0.0f32;
        for b in 0..N_BRANCHES {
            if self.proto_used[b] {
                let e = (raw[b] - max_r).clamp(-30.0, 0.0).exp();
                g[b] = e;
                z += e;
            }
        }
        let inv = 1.0 / z.max(1e-12);
        let mut kept_sum = 0.0f32;
        for b in 0..N_BRANCHES {
            let gb = g[b] * inv;
            g[b] = if gb < 0.05 { 0.0 } else { gb };
            kept_sum += g[b];
        }
        if kept_sum > 0.0 {
            let renorm = 1.0 / kept_sum;
            for gb in &mut g {
                *gb *= renorm;
            }
        }
        g
    }

    /// Diagnostic ONLY: mean `cos(W^T, Y)` across all separate feedback matrices.
    pub fn mean_feedback_alignment(&self) -> f64 {
        let n = self.width;
        let mut sum = 0.0f64;
        let mut cnt = 0usize;
        let n_cls_check = if self.continual_mode { N_BRANCHES } else { 1 };
        for b in 0..n_cls_check {
            sum += cosine_wt_y(&self.w_cls[b].w, &self.y_cls[b], D_OUT, n) as f64;
            cnt += 1;
        }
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

    /// Purely forward local Weight Mirroring (ZERO W^T access!).
    pub fn weight_mirroring_step(&mut self, rng: &mut Rng, n_probes: usize, lr_wm: f32) {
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
        let n_cls = if self.continual_mode { N_BRANCHES } else { 1 };
        for b in 0..n_cls {
            let mut acc_yc = vec![0.0f32; n * D_OUT];
            for _ in 0..n_probes {
                for v in &mut xi {
                    *v = rng.normal(sigma);
                }
                for c in 0..D_OUT {
                    let row = &self.w_cls[b].w[c * n..(c + 1) * n];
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
                self.y_cls[b][i] = (1.0 - lr_wm) * self.y_cls[b][i] + lr_wm * (acc_yc[i] * inv_n);
            }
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

    fn eval_estitch(&self, st: &EStitchShortcut, h_start: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let n = self.width;
        let m = st.mid_dim;
        let s_n = 1.0 / (n as f32).sqrt();
        let s_m = 1.0 / (m as f32).sqrt();
        let mut mid = vec![0.0f32; m];
        for r in 0..m {
            let row = &st.w1.w[r * n..(r + 1) * n];
            let mut acc = st.b1.w[r];
            for c in 0..n {
                acc += row[c] * h_start[c];
            }
            mid[r] = (acc * s_n).tanh();
        }
        let mut delta = vec![0.0f32; n];
        for r in 0..n {
            let row = &st.w2.w[r * m..(r + 1) * m];
            let mut acc = st.b2.w[r];
            for c in 0..m {
                acc += row[c] * mid[c];
            }
            delta[r] = acc * s_m;
        }
        (mid, delta)
    }

    fn forward_input(&self, s: &Sample) -> (Vec<f32>, [f32; N_BRANCHES], Vec<Vec<f32>>) {
        let n = self.width;
        let s_in = 1.0 / (D_IN as f32).sqrt();
        let gates = self.io_gates(&s.ctx);
        let mut h0 = vec![0.0f32; n];
        let mut branch_h0 = Vec::with_capacity(N_BRANCHES);
        for b in 0..N_BRANCHES {
            if gates[b] <= 0.0 {
                branch_h0.push(Vec::new());
                continue;
            }
            let mut hb = vec![0.0f32; n];
            for r in 0..n {
                let row = &self.w_in[b].w[r * D_IN..(r + 1) * D_IN];
                let mut acc = self.b_in[b].w[r];
                for c in 0..D_IN {
                    acc += row[c] * s.x[c];
                }
                hb[r] = (acc * s_in).tanh();
                h0[r] += gates[b] * hb[r];
            }
            branch_h0.push(hb);
        }
        (h0, gates, branch_h0)
    }

    fn forward_layer(
        &self,
        li: usize,
        h_prev: &[f32],
        ctx: &[f32; D_CTX],
    ) -> (Vec<f32>, Vec<f32>, [f32; N_BRANCHES]) {
        let n = self.width;
        let l = self.depth;
        let s_n = 1.0 / (n as f32).sqrt();
        let s_l = 1.0 / (l as f32).sqrt();
        let lay = &self.layers[li];
        let gates = self.layer_group_gates(ctx);

        let mut a = vec![0.0f32; n];
        let mut h_next = h_prev.to_vec();
        for r in 0..n {
            let grp = (r * N_BRANCHES) / n;
            let gr = gates[grp];
            if gr <= 0.0 {
                continue;
            }
            let row = &lay.w_fwd.w[r * n..(r + 1) * n];
            let mut acc = lay.b_fwd.w[r];
            for c in 0..n {
                acc += row[c] * h_prev[c];
            }
            let ar = acc * s_n;
            a[r] = ar;
            h_next[r] += s_l * gr * dendron_act(ar);
        }
        (h_next, a, gates)
    }

    fn forward_readout(&self, h_last: &[f32], ctx: &[f32; D_CTX]) -> ([f32; D_OUT], [f32; N_BRANCHES]) {
        let n = self.width;
        let s_n = 1.0 / (n as f32).sqrt();
        let gates = self.io_gates(ctx);
        let mut logits = [0.0f32; D_OUT];
        for b in 0..N_BRANCHES {
            if gates[b] <= 0.0 {
                continue;
            }
            let gb = gates[b];
            for c in 0..D_OUT {
                let row = &self.w_cls[b].w[c * n..(c + 1) * n];
                let mut acc = self.b_cls[b].w[c];
                for j in 0..n {
                    acc += row[j] * h_last[j];
                }
                logits[c] += gb * acc * s_n;
            }
        }
        let mut probs = [0.0f32; D_OUT];
        softmax_inplace(&logits, &mut probs);
        (probs, gates)
    }

    pub fn predict_full(&self, s: &Sample) -> usize {
        let (mut h, _, _) = self.forward_input(s);
        for li in 0..self.depth {
            let (hn, _, _) = self.forward_layer(li, &h, &s.ctx);
            h = hn;
        }
        let (probs, _) = self.forward_readout(&h, &s.ctx);
        argmax(&probs)
    }

    pub fn predict_estitch_compressed(&self, s: &Sample) -> (usize, usize) {
        let (mut h, _, _) = self.forward_input(s);
        let mut pos = 0usize;
        let mut hops = 0usize;
        while pos < self.depth {
            if let Some(st) = self.estitches.iter().find(|e| e.start_idx == pos && e.gate >= 0.40) {
                let (_, delta) = self.eval_estitch(st, &h);
                for j in 0..self.width {
                    h[j] += delta[j];
                }
                pos = st.end_idx;
                hops += 1;
            } else {
                let (hn, _, _) = self.forward_layer(pos, &h, &s.ctx);
                h = hn;
                pos += 1;
                hops += 1;
            }
        }
        let (probs, _) = self.forward_readout(&h, &s.ctx);
        (argmax(&probs), hops)
    }

    pub fn evaluate_acc(&self, samples: &[Sample]) -> f64 {
        let mut ok = 0usize;
        for s in samples {
            if self.predict_full(s) == s.y {
                ok += 1;
            }
        }
        ok as f64 / samples.len().max(1) as f64
    }

    pub fn evaluate_estitch_compressed(&self, samples: &[Sample]) -> (f64, f64, f64) {
        let mut ok = 0usize;
        let mut hop_sum = 0usize;
        for s in samples {
            let (pred, hops) = self.predict_estitch_compressed(s);
            if pred == s.y {
                ok += 1;
            }
            hop_sum += hops;
        }
        let acc = ok as f64 / samples.len().max(1) as f64;
        let eff_depth = hop_sum as f64 / samples.len().max(1) as f64;
        let active_frac = if self.estitches.is_empty() {
            0.0
        } else {
            self.estitches.iter().filter(|e| e.gate >= 0.40).count() as f64
                / self.estitches.len() as f64
        };
        (acc, eff_depth, active_frac)
    }

    pub fn consolidate_task(&mut self) {
        let scale = 8.0f32;
        for b in 0..N_BRANCHES {
            self.w_in[b].consolidate(scale);
            self.b_in[b].consolidate(scale);
            self.w_cls[b].consolidate(scale);
            self.b_cls[b].consolidate(scale);
        }
        for lay in &mut self.layers {
            lay.w_fwd.consolidate(scale);
            lay.b_fwd.consolidate(scale);
        }
        for aux in &mut self.aux_heads {
            aux.w_cls.consolidate(scale);
            aux.b_cls.consolidate(scale);
        }
        for st in &mut self.estitches {
            st.w1.consolidate(scale);
            st.b1.consolidate(scale);
            st.w2.consolidate(scale);
            st.b2.consolidate(scale);
        }
    }

    pub fn train_dataset(
        &mut self,
        ds: &Dataset,
        epochs: usize,
        batch_size: usize,
        base_lr: f32,
        seed: u64,
    ) -> TrainMetrics {
        let t0 = Instant::now();
        let n = self.width;
        let l = self.depth;
        let s_in = 1.0 / (D_IN as f32).sqrt();
        let s_n = 1.0 / (n as f32).sqrt();
        let s_l = 1.0 / (l as f32).sqrt();
        let beta_burst = 1.2f32;
        let meta_kappa = if self.continual_mode { 2.0 } else { 0.0 };
        let meta_gamma = if self.continual_mode { 0.05 } else { 0.0 };

        // Unsupervised online apical context prototype imprinting (0 task IDs, 0 hardcoded axes!)
        if self.continual_mode {
            for s in &ds.train {
                self.register_apical_context(&s.ctx);
            }
        }

        let mut rng = Rng::new(seed ^ 0x47B4_57AA);
        if self.step_cnt == 0 {
            for _ in 0..18 {
                self.weight_mirroring_step(&mut rng, 14, 0.22);
            }
        }

        let mut order: Vec<usize> = (0..ds.train.len()).collect();
        let mut layer_var_acc = vec![0.0f64; l];
        let mut var_count = 0usize;

        let mut g_in: Vec<Vec<f32>> = (0..N_BRANCHES).map(|_| vec![0.0; n * D_IN]).collect();
        let mut g_bin: Vec<Vec<f32>> = (0..N_BRANCHES).map(|_| vec![0.0; n]).collect();
        let mut g_cls: Vec<Vec<f32>> = (0..N_BRANCHES).map(|_| vec![0.0; D_OUT * n]).collect();
        let mut g_bcls: Vec<Vec<f32>> = (0..N_BRANCHES).map(|_| vec![0.0; D_OUT]).collect();
        let mut g_ycls: Vec<Vec<f32>> = (0..N_BRANCHES).map(|_| vec![0.0; n * D_OUT]).collect();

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

        for ep in 0..epochs {
            rng.shuffle(&mut order);
            let frac = (ep as f32) / (epochs.max(1) as f32);
            let lr = base_lr * (0.20 + 0.80 * 0.5 * (1.0 + (std::f32::consts::PI * frac).cos()));
            let measure_this = ep == epochs - 1;
            if measure_this {
                layer_var_acc.fill(0.0);
                var_count = 0;
            }
            let train_estitch = !self.continual_mode && ep >= (epochs / 2);
            let aux_weight = if self.continual_mode {
                0.0f32
            } else {
                0.10f32 * (1.0 - 0.6 * frac)
            };

            for (bi, chunk) in order.chunks(batch_size).enumerate() {
                for b in 0..N_BRANCHES {
                    g_in[b].fill(0.0);
                    g_bin[b].fill(0.0);
                    g_cls[b].fill(0.0);
                    g_bcls[b].fill(0.0);
                    g_ycls[b].fill(0.0);
                }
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
                    let s = &ds.train[idx];
                    let (h0, in_gates, in_branch_h0) = self.forward_input(s);
                    let mut h_all = Vec::with_capacity(l + 1);
                    h_all.push(h0);
                    let mut a_all = Vec::with_capacity(l);
                    let mut gates_all = Vec::with_capacity(l);
                    for li in 0..l {
                        let (hn, a, gs) = self.forward_layer(li, &h_all[li], &s.ctx);
                        h_all.push(hn);
                        a_all.push(a);
                        gates_all.push(gs);
                    }

                    let (probs, cls_gates) = self.forward_readout(&h_all[l], &s.ctx);
                    let mut e_out = [0.0f32; D_OUT];
                    for c in 0..D_OUT {
                        e_out[c] = (if c == s.y { 1.0 } else { 0.0 }) - probs[c];
                    }

                    u_apical.fill(0.0);
                    let h_last = &h_all[l];
                    for b in 0..N_BRANCHES {
                        let gb = cls_gates[b];
                        if gb <= 0.0 {
                            continue;
                        }
                        for c in 0..D_OUT {
                            let ec = gb * e_out[c] * s_n;
                            g_bcls[b][c] += ec;
                            let off = c * n;
                            for j in 0..n {
                                g_cls[b][off + j] += ec * h_last[j];
                            }
                        }
                        for j in 0..n {
                            let hj = gb * h_last[j] * s_n;
                            let yoff = j * D_OUT;
                            for c in 0..D_OUT {
                                g_ycls[b][yoff + c] += hj * e_out[c];
                                u_apical[j] += gb * self.y_cls[b][yoff + c] * e_out[c] * s_n;
                            }
                        }
                    }

                    let mut aux_pulses: Vec<Option<Vec<f32>>> = vec![None; l + 1];
                    if aux_weight > 0.0 {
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
                    }

                    for li in (0..l).rev() {
                        if let Some(ref pulse) = aux_pulses[li + 1] {
                            for j in 0..n {
                                u_apical[j] += pulse[j];
                            }
                        }
                        if measure_this {
                            layer_var_acc[li] += mean_sq(&u_apical);
                        }

                        let lay = &self.layers[li];
                        let h_prev = &h_all[li];
                        let a_l = &a_all[li];
                        let gates = &gates_all[li];

                        for r in 0..n {
                            let grp = (r * N_BRANCHES) / n;
                            let gr = gates[grp];
                            if gr <= 0.0 {
                                delta_l[r] = 0.0;
                                continue;
                            }
                            let pb = sigmoid(beta_burst * u_apical[r]);
                            let burst = (4.0 / beta_burst) * (pb - 0.5);
                            let dr = burst * s_l * gr * dendron_act_deriv(a_l[r]) * s_n;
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
                                if dr != 0.0 {
                                    g_yfb[li][yoff + r] += hc * dr;
                                    acc += lay.y_fb[yoff + r] * dr;
                                }
                            }
                            u_next[c] += acc;
                        }
                        std::mem::swap(&mut u_apical, &mut u_next);
                    }
                    if measure_this {
                        var_count += 1;
                    }

                    for b in 0..N_BRANCHES {
                        let gb = in_gates[b];
                        if gb <= 0.0 {
                            continue;
                        }
                        let hb = &in_branch_h0[b];
                        for r in 0..n {
                            let pb = sigmoid(beta_burst * u_apical[r]);
                            let b0 = (4.0 / beta_burst) * (pb - 0.5);
                            let d0 = gb * b0 * (1.0 - hb[r] * hb[r]) * s_in;
                            g_bin[b][r] += d0;
                            let off = r * D_IN;
                            for c in 0..D_IN {
                                g_in[b][off + c] += d0 * s.x[c];
                            }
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

                let n_io = if self.continual_mode { N_BRANCHES } else { 1 };
                for b in 0..n_io {
                    self.w_in[b].apply_local_ascent(&g_in[b], inv_bs, lr, wd, bc1, bc2, meta_kappa, meta_gamma);
                    self.b_in[b].apply_local_ascent(&g_bin[b], inv_bs, lr, 0.0, bc1, bc2, meta_kappa, meta_gamma);
                    self.w_cls[b].apply_local_ascent(&g_cls[b], inv_bs, lr * 1.25, wd, bc1, bc2, meta_kappa, meta_gamma);
                    self.b_cls[b].apply_local_ascent(&g_bcls[b], inv_bs, lr * 1.25, 0.0, bc1, bc2, meta_kappa, meta_gamma);
                    let lr_kp = lr * 1.6;
                    for i in 0..self.y_cls[b].len() {
                        let gy = (g_ycls[b][i] * inv_bs).clamp(-5.0, 5.0) - wd * self.y_cls[b][i];
                        self.y_cls[b][i] += lr_kp * gy;
                    }
                }

                for li in 0..l {
                    let lay = &mut self.layers[li];
                    lay.w_fwd.apply_local_ascent(&g_wfwd[li], inv_bs, lr, wd, bc1, bc2, meta_kappa, meta_gamma);
                    lay.b_fwd.apply_local_ascent(&g_bfwd[li], inv_bs, lr, 0.0, bc1, bc2, meta_kappa, meta_gamma);
                    let lr_kp = lr * 1.5;
                    for i in 0..lay.y_fb.len() {
                        let gy = (g_yfb[li][i] * inv_bs).clamp(-5.0, 5.0) - wd * lay.y_fb[i];
                        lay.y_fb[i] += lr_kp * gy;
                    }
                }

                for (ki, aux) in self.aux_heads.iter_mut().enumerate() {
                    aux.w_cls.apply_local_ascent(&g_aux_w[ki], inv_bs, lr * 1.1, wd, bc1, bc2, meta_kappa, meta_gamma);
                    aux.b_cls.apply_local_ascent(&g_aux_b[ki], inv_bs, lr * 1.1, 0.0, bc1, bc2, meta_kappa, meta_gamma);
                    let lr_kp = lr * 1.4;
                    for i in 0..aux.y_cls.len() {
                        let gy = (g_aux_y[ki][i] * inv_bs).clamp(-5.0, 5.0) - wd * aux.y_cls[i];
                        aux.y_cls[i] += lr_kp * gy;
                    }
                }

                if train_estitch {
                    let lr_st = base_lr * 1.8;
                    for (ki, st) in self.estitches.iter_mut().enumerate() {
                        st.w1.apply_local_ascent(&g_st_w1[ki], inv_bs, lr_st, wd, bc1, bc2, 0.0, 0.0);
                        st.b1.apply_local_ascent(&g_st_b1[ki], inv_bs, lr_st, 0.0, bc1, bc2, 0.0, 0.0);
                        st.w2.apply_local_ascent(&g_st_w2[ki], inv_bs, lr_st, wd, bc1, bc2, 0.0, 0.0);
                        st.b2.apply_local_ascent(&g_st_b2[ki], inv_bs, lr_st, 0.0, bc1, bc2, 0.0, 0.0);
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

        let train_time_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let t_inf = Instant::now();
        let test_acc = self.evaluate_acc(&ds.test);
        let infer_time_ms = t_inf.elapsed().as_secs_f64() * 1000.0;
        let train_acc = self.evaluate_acc(&ds.train);
        let (compressed_test_acc, effective_depth, estitch_active_frac) =
            self.evaluate_estitch_compressed(&ds.test);

        let layer_err_var: Vec<f64> = layer_var_acc
            .into_iter()
            .map(|v| v / (var_count.max(1) as f64))
            .collect();
        let (evpe_ratio, evpe_spread) = compute_evpe_stats(&layer_err_var);
        let final_fb_alignment = self.mean_feedback_alignment();

        TrainMetrics {
            variant: "hybrid_dendron".to_string(),
            depth: self.depth,
            width: self.width,
            seed,
            train_acc,
            test_acc,
            compressed_test_acc,
            effective_depth,
            layer_err_var,
            evpe_ratio_l1_to_l_end: evpe_ratio,
            evpe_log10_spread: evpe_spread,
            init_fb_alignment: self.init_alignment,
            final_fb_alignment,
            train_time_ms,
            infer_time_ms,
            estitch_active_frac,
        }
    }

    pub fn train_continual(
        &mut self,
        tasks: &[Dataset],
        epochs_per_task: usize,
        batch_size: usize,
        base_lr: f32,
        seed: u64,
    ) -> ContinualMetrics {
        let t0 = Instant::now();
        self.set_continual_mode(true);
        let mut peak_accs = Vec::with_capacity(tasks.len());
        for (ti, ds) in tasks.iter().enumerate() {
            let _ = self.train_dataset(ds, epochs_per_task, batch_size, base_lr, seed + ti as u64 * 47);
            peak_accs.push(self.evaluate_acc(&ds.test));
            if ti + 1 < tasks.len() {
                self.consolidate_task();
            }
        }
        let final_accs: Vec<f64> = tasks.iter().map(|ds| self.evaluate_acc(&ds.test)).collect();
        let train_time_ms = t0.elapsed().as_secs_f64() * 1000.0;
        build_continual_metrics("hybrid_dendron", self.depth, seed, peak_accs, final_accs, train_time_ms)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tasks::{make_continual_deep_stream, D_BASE};

    #[test]
    fn test_hybrid_zero_wt_and_continual_retention_no_replay() {
        let tasks = make_continual_deep_stream(101, 240, 100);
        let mut net = HybridDendron::new(12, 32, 101);
        assert!(
            net.init_alignment.abs() < 0.15,
            "Hybrid init feedback alignment must be near 0 (independent Y), got {}",
            net.init_alignment
        );
        let cm = net.train_continual(&tasks, 24, 16, 0.008, 101);
        assert!(
            cm.retention_ratio > 0.85,
            "HybridDendron continual retention at L=12 without replay too low: {:.3} (peaks={:?}, finals={:?})",
            cm.retention_ratio,
            cm.peak_accs,
            cm.final_accs
        );
        assert!(
            cm.mean_final_acc > 0.85,
            "HybridDendron continual mean_final_acc too low: {:.3} (finals={:?})",
            cm.mean_final_acc,
            cm.final_accs
        );
    }

    #[test]
    fn test_hybrid_continual_rotated_hadamard_contexts_no_hardcoded_axes() {
        // Adversarial check: rotate one-hot contexts into dense Hadamard vectors so NO axis-aligned
        // hardcoding could ever work!
        let hadamard: [[f32; D_CTX]; 4] = [
            [0.5, 0.5, 0.5, 0.5],
            [0.5, -0.5, 0.5, -0.5],
            [0.5, 0.5, -0.5, -0.5],
            [0.5, -0.5, -0.5, 0.5],
        ];
        let mut tasks = make_continual_deep_stream(202, 240, 100);
        for (ti, ds) in tasks.iter_mut().enumerate() {
            let hctx = hadamard[ti];
            for s in ds.train.iter_mut().chain(ds.test.iter_mut()) {
                s.ctx = hctx;
                s.x[D_BASE..D_IN].copy_from_slice(&hctx);
            }
        }
        let mut net = HybridDendron::new(12, 32, 202);
        let cm = net.train_continual(&tasks, 24, 16, 0.008, 202);
        assert!(
            cm.retention_ratio > 0.85 && cm.mean_final_acc > 0.85,
            "HybridDendron must retain rotated Hadamard contexts without hardcoded axes: ret={:.3}, acc={:.3}, finals={:?}",
            cm.retention_ratio,
            cm.mean_final_acc,
            cm.final_accs
        );
    }
}

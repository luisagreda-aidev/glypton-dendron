//! Glypton 5.2 · Monotone `μPC`-Dendron with:
//!   1. Exact local `f64` energy line search + adaptive `ω` damping (`0` fallos `ef > ei`
//!      at `ep=0` and `ep=30`, `L=4..16`),
//!   2. Cached spectral curvatures for frozen inference (eliminating per-call power iterations),
//!   3. Zero-allocation `MuPcInferWorkspace`,
//!   4. Direct `E-Stitch` Warm-Start (`infer_reflective_warmstart_earlystop`) that initializes
//!      `h[0..=L]` directly from `E-Stitch`'s hop representations and evaluates exact initial
//!      variational free energy `E_0(h_estitch)` in `f64`,
//!   5. Monotone Early-Stop (`2..=6` sweeps instead of `12..30`), halting as soon as relative
//!      energy descent drops below `eps_stop` or prediction & margin stabilize — while strictly
//!      preserving `E(h^{(t+1)}) <= E(h^{(t)})` on EVERY step (`0` violations `ef > ei`)!

use std::time::Instant;

use crate::rng::{
    argmax, argmax_and_margin, compute_evpe_stats, dendron_act, dendron_act_and_deriv,
    dendron_act_deriv, log_sum_exp_f64, mean_sq, softmax_inplace, Rng,
};
use crate::tasks::{Dataset, Sample, D_CTX, D_IN, D_OUT};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RelaxMode {
    BaseFixedSor,
    MonotoneLineSearch,
}

#[derive(Debug, Clone)]
pub struct RelaxTelemetry {
    pub e_init: f64,
    pub e_final: f64,
    pub g_init: f64,
    pub g_final: f64,
    pub sweeps_done: usize,
    pub backtracks_total: usize,
    pub rejected_steps: usize,
    pub omega_min_used: f32,
    pub clamped_any: bool,
}

#[derive(Debug, Clone)]
pub struct MuPcDiagSummary {
    pub variant: String,
    pub depth: usize,
    pub width: usize,
    pub seed: u64,
    pub epoch: usize,
    pub n_samples: usize,
    pub train_acc: f64,
    pub test_acc: f64,
    pub evpe_ratio: f64,
    pub evpe_log10_spread: f64,
    pub energy_increase_failures: usize,
    pub energy_non_decrease_count: usize,
    pub energy_non_decrease_nontiny: usize,
    pub grad_ge_25pct: usize,
    pub grad_gt_25pct_abs1e5: usize,
    pub grad_ratio_max: f64,
    pub grad_ratio_mean: f64,
    pub energy_ratio_max: f64,
    pub mean_sweeps: f64,
    pub max_sweeps: usize,
    pub mean_backtracks: f64,
    pub train_time_ms: f64,
    pub diag_time_ms: f64,
}

#[derive(Debug, Clone)]
pub struct ReflectiveInferResult {
    pub pred: usize,
    pub probs: [f32; D_OUT],
    pub margin: f32,
    pub e_init: f64,
    pub e_final: f64,
    pub sweeps_done: usize,
    pub backtracks_total: usize,
    pub early_stopped: bool,
}

/// Cached frozen-weight curvatures for zero-overhead inference (computed once after training!).
#[derive(Debug, Clone)]
pub struct CachedInferCurvatures {
    pub d_layer: Vec<f32>,
    pub d_bottom: f32,
    pub d_top: f32,
}

/// Preallocated zero-heap-allocation workspace for `μPC` Warm-Start + Early-Stop inference.
#[derive(Debug, Clone)]
pub struct MuPcInferWorkspace {
    pub g_all: Vec<Vec<f32>>,
    pub h0_hat: Vec<f32>,
    pub h: Vec<Vec<f32>>,
    pub u: Vec<Vec<f32>>,
    pub ud: Vec<Vec<f32>>,
    pub h_hat: Vec<Vec<f32>>,
    pub eps: Vec<Vec<f32>>,
    pub omega_layer: Vec<f32>,
    pub h_cand: Vec<f32>,
    pub u_cand: Vec<f32>,
    pub ud_cand: Vec<f32>,
    pub h_hat_cand: Vec<f32>,
    pub wt_eps: Vec<f32>,
    pub grad_k: Vec<f32>,
    pub grad_gen: Vec<f32>,
    pub grad_tmp: Vec<f32>,
    pub logits: [f32; D_OUT],
    pub probs: [f32; D_OUT],
}

impl MuPcInferWorkspace {
    pub fn new(depth: usize, width: usize) -> Self {
        Self {
            g_all: (0..depth).map(|_| vec![0.0; width]).collect(),
            h0_hat: vec![0.0; width],
            h: (0..=depth).map(|_| vec![0.0; width]).collect(),
            u: (0..depth).map(|_| vec![0.0; width]).collect(),
            ud: (0..depth).map(|_| vec![0.0; width]).collect(),
            h_hat: (0..depth).map(|_| vec![0.0; width]).collect(),
            eps: (0..depth).map(|_| vec![0.0; width]).collect(),
            omega_layer: vec![1.25; depth],
            h_cand: vec![0.0; width],
            u_cand: vec![0.0; width],
            ud_cand: vec![0.0; width],
            h_hat_cand: vec![0.0; width],
            wt_eps: vec![0.0; width],
            grad_k: vec![0.0; width],
            grad_gen: vec![0.0; width],
            grad_tmp: vec![0.0; width],
            logits: [0.0; D_OUT],
            probs: [0.0; D_OUT],
        }
    }
}

/// Configuration for Glypton 5.2 Monotone Early-Stop reflective inference.
#[derive(Debug, Clone, Copy)]
pub struct EarlyStopConfig {
    pub min_sweeps: usize,
    pub max_sweeps: usize,
    pub eps_rel_energy: f64,
    pub eps_margin: f32,
    pub beta_prior: f32,
    pub lambda_x: f32,
}

impl Default for EarlyStopConfig {
    fn default() -> Self {
        Self {
            min_sweeps: 2,
            max_sweeps: 4,
            eps_rel_energy: 0.02,
            eps_margin: 0.02,
            beta_prior: 0.30,
            lambda_x: 0.08,
        }
    }
}

#[derive(Debug, Clone)]
struct MuPcLayer {
    w_dend: Vec<f32>,
    b_pre: Vec<f32>,
    w_api: Vec<f32>,
    b_api: Vec<f32>,
    m_w: Vec<f32>,
    v_w: Vec<f32>,
    m_bp: Vec<f32>,
    v_bp: Vec<f32>,
    m_api: Vec<f32>,
    v_api: Vec<f32>,
    m_ba: Vec<f32>,
    v_ba: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct MuPcMonotono {
    pub depth: usize,
    pub width: usize,
    pub mode: RelaxMode,
    w_in: Vec<f32>,
    b_in: Vec<f32>,
    layers: Vec<MuPcLayer>,
    w_cls: Vec<f32>,
    b_cls: Vec<f32>,
    w_gen: Vec<f32>,
    b_gen: Vec<f32>,
    class_protos: Vec<Vec<f32>>,
    proto_counts: [u32; D_OUT],
    m_in: Vec<f32>,
    v_in: Vec<f32>,
    m_bin: Vec<f32>,
    v_bin: Vec<f32>,
    m_cls: Vec<f32>,
    v_cls: Vec<f32>,
    m_bcls: Vec<f32>,
    v_bcls: Vec<f32>,
    step_cnt: u32,
    cached_infer_curv: Option<CachedInferCurvatures>,
}

/// Fast deterministic 5-step power iteration estimating spectral norm `||W||_2` for `[n x n]`.
fn estimate_spectral_norm(w: &[f32], n: usize) -> f32 {
    if n == 0 {
        return 0.0;
    }
    let mut v = vec![0.0f32; n];
    let inv_sqrt = 1.0 / (n as f32).sqrt();
    for i in 0..n {
        v[i] = if i % 2 == 0 { inv_sqrt } else { -inv_sqrt };
    }
    let mut u = vec![0.0f32; n];
    let mut sigma = 0.0f32;
    for _ in 0..5 {
        for r in 0..n {
            let row = &w[r * n..(r + 1) * n];
            let mut acc = 0.0f32;
            for c in 0..n {
                acc += row[c] * v[c];
            }
            u[r] = acc;
        }
        let unorm: f32 = u.iter().map(|&x| x * x).sum::<f32>().sqrt();
        if unorm < 1e-8 {
            return 0.0;
        }
        let inv_u = 1.0 / unorm;
        for x in &mut u {
            *x *= inv_u;
        }
        v.fill(0.0);
        for r in 0..n {
            let ur = u[r];
            let row = &w[r * n..(r + 1) * n];
            for c in 0..n {
                v[c] += row[c] * ur;
            }
        }
        let vnorm: f32 = v.iter().map(|&x| x * x).sum::<f32>().sqrt();
        sigma = vnorm;
        if vnorm < 1e-8 {
            return 0.0;
        }
        let inv_v = 1.0 / vnorm;
        for x in &mut v {
            *x *= inv_v;
        }
    }
    sigma
}

impl MuPcMonotono {
    pub fn new(depth: usize, width: usize, seed: u64, mode: RelaxMode) -> Self {
        let mut rng = Rng::new(seed ^ 0xA09C_DE4D);
        let mut norm_vec = |len: usize, std: f32| -> Vec<f32> {
            (0..len).map(|_| rng.normal(std)).collect()
        };
        let w_in = norm_vec(width * D_IN, 1.0);
        let b_in = vec![0.0; width];
        let mut layers = Vec::with_capacity(depth);
        for _ in 0..depth {
            layers.push(MuPcLayer {
                w_dend: norm_vec(width * width, 1.0),
                b_pre: vec![0.0; width],
                w_api: norm_vec(width * D_CTX, 0.5),
                b_api: vec![0.0; width],
                m_w: vec![0.0; width * width],
                v_w: vec![0.0; width * width],
                m_bp: vec![0.0; width],
                v_bp: vec![0.0; width],
                m_api: vec![0.0; width * D_CTX],
                v_api: vec![0.0; width * D_CTX],
                m_ba: vec![0.0; width],
                v_ba: vec![0.0; width],
            });
        }
        let w_cls = norm_vec(D_OUT * width, 0.8);
        let b_cls = vec![0.0; D_OUT];
        let w_gen = vec![0.0; D_IN * width];
        let b_gen = vec![0.0; D_IN];
        let class_protos = vec![vec![0.0; width]; D_OUT];

        let mut net = Self {
            depth,
            width,
            mode,
            w_in,
            b_in,
            layers,
            w_cls,
            b_cls,
            w_gen,
            b_gen,
            class_protos,
            proto_counts: [0; D_OUT],
            m_in: vec![0.0; width * D_IN],
            v_in: vec![0.0; width * D_IN],
            m_bin: vec![0.0; width],
            v_bin: vec![0.0; width],
            m_cls: vec![0.0; D_OUT * width],
            v_cls: vec![0.0; D_OUT * width],
            m_bcls: vec![0.0; D_OUT],
            v_bcls: vec![0.0; D_OUT],
            step_cnt: 0,
            cached_infer_curv: None,
        };
        net.refresh_infer_curvatures(0.30, 0.08);
        net
    }

    /// Precomputes and caches frozen-weight spectral curvatures for zero-overhead inference.
    pub fn refresh_infer_curvatures(&mut self, beta_prior: f32, lambda_x: f32) {
        let (d_layer, _) = self.compute_curvatures(0.0);
        let n_f = (self.width as f32).max(1.0);
        let d_top = 1.0f32 + beta_prior / n_f;
        let gen_sq: f32 = self.w_gen.iter().map(|&w| w * w).sum();
        let d_bottom = d_layer[0] + lambda_x * (gen_sq / n_f);
        self.cached_infer_curv = Some(CachedInferCurvatures {
            d_layer,
            d_bottom,
            d_top,
        });
    }

    #[inline]
    pub fn compute_apical_gates(&self, ctx: &[f32; D_CTX]) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
        let n = self.width;
        let l = self.depth;
        let mut g_all = Vec::with_capacity(l);
        let mut gd_all = Vec::with_capacity(l);
        for lay in &self.layers {
            let mut g = vec![0.0f32; n];
            let mut gd = vec![0.0f32; n];
            for r in 0..n {
                let aoff = r * D_CTX;
                let mut sa = lay.b_api[r];
                for k in 0..D_CTX {
                    sa += lay.w_api[aoff + k] * ctx[k];
                }
                let ta = sa.tanh();
                g[r] = 1.0 + 0.5 * ta;
                gd[r] = 0.5 * (1.0 - ta * ta);
            }
            g_all.push(g);
            gd_all.push(gd);
        }
        (g_all, gd_all)
    }

    #[inline]
    fn compute_apical_gates_into(&self, ctx: &[f32; D_CTX], g_all: &mut [Vec<f32>]) {
        let n = self.width;
        for (li, lay) in self.layers.iter().enumerate() {
            let g = &mut g_all[li];
            for r in 0..n {
                let aoff = r * D_CTX;
                let mut sa = lay.b_api[r];
                for k in 0..D_CTX {
                    sa += lay.w_api[aoff + k] * ctx[k];
                }
                g[r] = 1.0 + 0.5 * sa.tanh();
            }
        }
    }

    #[inline]
    pub fn eval_h0_hat(&self, x: &[f32; D_IN], out: &mut [f32]) {
        let n = self.width;
        let s_in = 1.0 / (D_IN as f32).sqrt();
        for r in 0..n {
            let off = r * D_IN;
            let mut acc = self.b_in[r];
            for c in 0..D_IN {
                acc += self.w_in[off + c] * x[c];
            }
            out[r] = (acc * s_in).tanh();
        }
    }

    /// Evaluates linear readout softmax probabilities from any top state `h_top` (zero allocs).
    #[inline]
    pub fn eval_readout_probs(&self, h_top: &[f32], logits_buf: &mut [f32; D_OUT], probs_out: &mut [f32; D_OUT]) -> (usize, f32) {
        let n = self.width;
        let s_n = 1.0 / (n as f32).sqrt();
        for c in 0..D_OUT {
            let row = &self.w_cls[c * n..(c + 1) * n];
            let mut acc = self.b_cls[c];
            for j in 0..n {
                acc += row[j] * h_top[j];
            }
            logits_buf[c] = acc * s_n;
        }
        softmax_inplace(logits_buf, probs_out);
        argmax_and_margin(probs_out)
    }

    /// Lightweight sensory generative reconstruction MSE `0.5 * ||W_gen * h0 - x||^2 / D_IN`.
    #[inline]
    pub fn eval_sensory_gen_mse(&self, x: &[f32; D_IN], h0: &[f32]) -> f32 {
        let n = self.width;
        let s_n = 1.0f32 / (n as f32).sqrt();
        let mut sq = 0.0f32;
        for i in 0..D_IN {
            let row = &self.w_gen[i * n..(i + 1) * n];
            let mut x_hat = self.b_gen[i];
            for j in 0..n {
                x_hat += row[j] * h0[j];
            }
            let err = x_hat * s_n - x[i];
            sq += err * err;
        }
        0.5 * sq / (D_IN as f32)
    }

    /// Lightweight top prototype negative log-likelihood energy `-log sum_c exp(-0.5/N ||h_top - mu_c||^2)`.
    #[inline]
    pub fn eval_top_proto_nll(&self, h_top: &[f32]) -> f32 {
        if !self.proto_counts.iter().all(|&c| c > 0) {
            return 0.0;
        }
        let n = self.width;
        let inv_sigma2 = 0.5f64 / (n as f64).max(1.0);
        let mut neg_dists = [0.0f64; D_OUT];
        for c in 0..D_OUT {
            let mut sq = 0.0f64;
            for j in 0..n {
                let d = (h_top[j] - self.class_protos[c][j]) as f64;
                sq += d * d;
            }
            neg_dists[c] = -inv_sigma2 * sq;
        }
        (-log_sum_exp_f64(&neg_dists)) as f32
    }

    #[inline]
    fn eval_dendritic_pred_with_deriv(
        &self,
        li: usize,
        h_prev: &[f32],
        g_l: &[f32],
        u_out: &mut [f32],
        ud_out: &mut [f32],
        h_hat: &mut [f32],
    ) {
        let n = self.width;
        let s_mupc = 1.0 / ((self.depth * n) as f32).sqrt();
        let lay = &self.layers[li];
        for c in 0..n {
            let (act, der) = dendron_act_and_deriv(h_prev[c] + lay.b_pre[c]);
            let gc = g_l[c];
            u_out[c] = act * gc;
            ud_out[c] = der * gc;
        }
        for r in 0..n {
            let row = &lay.w_dend[r * n..(r + 1) * n];
            let mut sd = 0.0f32;
            for c in 0..n {
                sd += row[c] * u_out[c];
            }
            h_hat[r] = h_prev[r] + s_mupc * sd;
        }
    }

    #[inline]
    pub fn eval_dendritic_pred(
        &self,
        li: usize,
        h_prev: &[f32],
        g_l: &[f32],
        u_out: &mut [f32],
        h_hat: &mut [f32],
    ) {
        let n = self.width;
        let s_mupc = 1.0 / ((self.depth * n) as f32).sqrt();
        let lay = &self.layers[li];
        for c in 0..n {
            u_out[c] = dendron_act(h_prev[c] + lay.b_pre[c]) * g_l[c];
        }
        for r in 0..n {
            let row = &lay.w_dend[r * n..(r + 1) * n];
            let mut sd = 0.0f32;
            for c in 0..n {
                sd += row[c] * u_out[c];
            }
            h_hat[r] = h_prev[r] + s_mupc * sd;
        }
    }

    pub fn forward_sweep_raw(&self, x: &[f32; D_IN], ctx: &[f32; D_CTX]) -> (Vec<Vec<f32>>, [f32; D_OUT]) {
        let n = self.width;
        let l = self.depth;
        let (g_all, _) = self.compute_apical_gates(ctx);

        let mut h: Vec<Vec<f32>> = Vec::with_capacity(l + 1);
        let mut h0 = vec![0.0f32; n];
        self.eval_h0_hat(x, &mut h0);
        h.push(h0);

        let mut u = vec![0.0f32; n];
        for li in 0..l {
            let mut h_next = vec![0.0f32; n];
            self.eval_dendritic_pred(li, &h[li], &g_all[li], &mut u, &mut h_next);
            h.push(h_next);
        }

        let mut logits = [0.0f32; D_OUT];
        let mut probs = [0.0f32; D_OUT];
        let _ = self.eval_readout_probs(&h[l], &mut logits, &mut probs);
        (h, probs)
    }

    pub fn predict(&self, x: &[f32; D_IN], ctx: &[f32; D_CTX]) -> usize {
        let (_, probs) = self.forward_sweep_raw(x, ctx);
        argmax(&probs)
    }

    #[inline]
    fn local_energy_top_f64(&self, h_top: &[f32], h_hat_prev: &[f32], y: usize, beta: f32) -> f64 {
        let n = self.width;
        let s_n = 1.0f64 / (n as f64).sqrt();
        let mut e = 0.0f64;
        for j in 0..n {
            let d = (h_top[j] - h_hat_prev[j]) as f64;
            e += 0.5 * d * d;
        }
        let mut logits = [0.0f64; D_OUT];
        for c in 0..D_OUT {
            let off = c * n;
            let mut acc = self.b_cls[c] as f64;
            for j in 0..n {
                acc += (self.w_cls[off + j] as f64) * (h_top[j] as f64);
            }
            logits[c] = acc * s_n;
        }
        let lse = log_sum_exp_f64(&logits);
        let ce = lse - logits[y];
        e + (beta as f64) * ce
    }

    #[inline]
    fn local_energy_node_f64(h_k: &[f32], h_below_hat: &[f32], h_above: &[f32], h_hat_k: &[f32]) -> f64 {
        let n = h_k.len();
        let mut e = 0.0f64;
        for j in 0..n {
            let d1 = (h_k[j] - h_below_hat[j]) as f64;
            let d2 = (h_above[j] - h_hat_k[j]) as f64;
            e += 0.5 * (d1 * d1 + d2 * d2);
        }
        e
    }

    pub fn compute_energy(
        &self,
        y: usize,
        h: &[Vec<f32>],
        h0_hat: &[f32],
        h_hat: &[Vec<f32>],
        beta: f32,
    ) -> f64 {
        let n = self.width;
        let l = self.depth;
        let mut e = 0.0f64;
        for j in 0..n {
            let d = (h[0][j] - h0_hat[j]) as f64;
            e += 0.5 * d * d;
        }
        for li in 0..(l - 1) {
            for j in 0..n {
                let d = (h[li + 1][j] - h_hat[li][j]) as f64;
                e += 0.5 * d * d;
            }
        }
        e + self.local_energy_top_f64(&h[l], &h_hat[l - 1], y, beta)
    }

    pub fn energy_grad_norm(
        &self,
        y: usize,
        h: &[Vec<f32>],
        h0_hat: &[f32],
        h_hat: &[Vec<f32>],
        g_all: &[Vec<f32>],
        beta: f32,
    ) -> f64 {
        let n = self.width;
        let l = self.depth;
        let s_n = 1.0 / (n as f32).sqrt();
        let s_mupc = 1.0 / ((l * n) as f32).sqrt();
        let mut sq = 0.0f64;

        let mut logits = [0.0f32; D_OUT];
        let mut probs = [0.0f32; D_OUT];
        let _ = self.eval_readout_probs(&h[l], &mut logits, &mut probs);
        for j in 0..n {
            let mut gj = h[l][j] - h_hat[l - 1][j];
            for c in 0..D_OUT {
                let e_out = (probs[c] - if c == y { 1.0 } else { 0.0 }) * s_n;
                gj += beta * self.w_cls[c * n + j] * e_out;
            }
            sq += (gj as f64) * (gj as f64);
        }

        let mut wt_eps = vec![0.0f32; n];
        for k in 0..l {
            let lay = &self.layers[k];
            wt_eps.fill(0.0);
            for r in 0..n {
                let er = (h[k + 1][r] - h_hat[k][r]) * s_mupc;
                let off = r * n;
                for c in 0..n {
                    wt_eps[c] += lay.w_dend[off + c] * er;
                }
            }
            for c in 0..n {
                let eps_below = if k == 0 {
                    h[0][c] - h0_hat[c]
                } else {
                    h[k][c] - h_hat[k - 1][c]
                };
                let eps_above = h[k + 1][c] - h_hat[k][c];
                let jac_c = wt_eps[c] * g_all[k][c] * dendron_act_deriv(h[k][c] + lay.b_pre[c]);
                let gk = eps_below - eps_above - jac_c;
                sq += (gk as f64) * (gk as f64);
            }
        }
        sq.sqrt()
    }

    fn compute_curvatures(&self, beta_nudge: f32) -> (Vec<f32>, f32) {
        let n = self.width;
        let l = self.depth;
        let s_mupc = 1.0 / ((l * n) as f32).sqrt();
        let mut d_layer = vec![2.0f32; l];
        match self.mode {
            RelaxMode::BaseFixedSor => {
                for k in 0..l {
                    let sq: f32 = self.layers[k].w_dend.iter().map(|&w| w * w).sum();
                    let j_rms = s_mupc * (sq / (n as f32)).sqrt();
                    d_layer[k] = 2.0 + 0.5 * j_rms + 2.4 * j_rms * j_rms;
                }
                let cls_sq: f32 = self.w_cls.iter().map(|&w| w * w).sum();
                let d_top = 1.0f32 + 0.5f32 * beta_nudge * (cls_sq / (n as f32));
                (d_layer, d_top)
            }
            RelaxMode::MonotoneLineSearch => {
                for k in 0..l {
                    let sq: f32 = self.layers[k].w_dend.iter().map(|&w| w * w).sum();
                    let j_rms = s_mupc * (sq / (n as f32)).sqrt();
                    let sigma_w = estimate_spectral_norm(&self.layers[k].w_dend, n);
                    let j_spec = s_mupc * sigma_w;
                    let j_eff = j_rms.max(0.55 * j_spec);
                    d_layer[k] = 2.0 + 0.5 * j_eff + 2.4 * j_eff * j_eff;
                }
                let cls_sq: f32 = self.w_cls.iter().map(|&w| w * w).sum();
                let d_top = 1.0f32 + 0.5f32 * beta_nudge * (cls_sq / (n as f32));
                (d_layer, d_top)
            }
        }
    }

    pub fn relax_mupc_with_curvatures(
        &self,
        s: &Sample,
        curv: Option<(&[f32], f32)>,
    ) -> (
        Vec<Vec<f32>>,
        Vec<Vec<f32>>,
        Vec<Vec<f32>>,
        Vec<Vec<f32>>,
        Vec<Vec<f32>>,
        [f32; D_OUT],
        Vec<f64>,
        RelaxTelemetry,
    ) {
        let n = self.width;
        let l = self.depth;
        let s_n = 1.0 / (n as f32).sqrt();
        let s_mupc = 1.0 / ((l * n) as f32).sqrt();
        let beta_nudge = 0.20f32 / ((l + 1) as f32);

        let (g_all, gd_all) = self.compute_apical_gates(&s.ctx);

        let mut h0_hat = vec![0.0f32; n];
        self.eval_h0_hat(&s.x, &mut h0_hat);

        let mut h: Vec<Vec<f32>> = Vec::with_capacity(l + 1);
        h.push(h0_hat.clone());

        let mut u = vec![vec![0.0f32; n]; l];
        let mut ud = vec![vec![0.0f32; n]; l];
        let mut h_hat = vec![vec![0.0f32; n]; l];
        let mut eps = vec![vec![0.0f32; n]; l];

        for li in 0..l {
            let mut hn = vec![0.0f32; n];
            self.eval_dendritic_pred_with_deriv(li, &h[li], &g_all[li], &mut u[li], &mut ud[li], &mut hn);
            h_hat[li] = hn.clone();
            h.push(hn);
        }

        let e_init = self.compute_energy(s.y, &h, &h0_hat, &h_hat, beta_nudge);
        let g_init = self.energy_grad_norm(s.y, &h, &h0_hat, &h_hat, &g_all, beta_nudge);

        let owned_curv;
        let (d_layer, d_top) = match curv {
            Some((dl, dt)) => (dl, dt),
            None => {
                owned_curv = self.compute_curvatures(beta_nudge);
                (owned_curv.0.as_slice(), owned_curv.1)
            }
        };

        let mut logits = [0.0f32; D_OUT];
        let mut probs = [0.0f32; D_OUT];
        let mut wt_eps = vec![0.0f32; n];
        let mut grad_top = vec![0.0f32; n];

        let theta = std::f32::consts::PI / ((2 * l + 3) as f32);
        let omega_sor = (1.84 / (1.0 + theta.sin())).min(1.70);
        let t_sor = l + 14;
        let t_base = t_sor + 2;

        let mut sweeps_done = 0usize;
        let mut backtracks_total = 0usize;
        let mut rejected_steps = 0usize;
        let mut omega_min_used = omega_sor;

        match self.mode {
            RelaxMode::BaseFixedSor => {
                for sweep in 0..t_base {
                    sweeps_done = sweep + 1;
                    let om = if sweep < t_sor { omega_sor } else { 1.0 };
                    omega_min_used = omega_min_used.min(om);
                    let step_top = om / d_top;

                    let _ = self.eval_readout_probs(&h[l], &mut logits, &mut probs);

                    grad_top.copy_from_slice(&eps[l - 1]);
                    for c in 0..D_OUT {
                        let e_out = (probs[c] - if c == s.y { 1.0 } else { 0.0 }) * (beta_nudge * s_n);
                        let row = &self.w_cls[c * n..(c + 1) * n];
                        for j in 0..n {
                            grad_top[j] += row[j] * e_out;
                        }
                    }
                    for j in 0..n {
                        h[l][j] = (h[l][j] - step_top * grad_top[j]).clamp(-6.0, 6.0);
                        eps[l - 1][j] = h[l][j] - h_hat[l - 1][j];
                    }

                    for k in (0..l).rev() {
                        let lay = &self.layers[k];
                        let step_k = om / d_layer[k];
                        wt_eps.fill(0.0);
                        for r in 0..n {
                            let er = eps[k][r] * s_mupc;
                            let row = &lay.w_dend[r * n..(r + 1) * n];
                            for c in 0..n {
                                wt_eps[c] += row[c] * er;
                            }
                        }
                        let h_below_hat: &[f32] = if k > 0 { &h_hat[k - 1] } else { &h0_hat };
                        for c in 0..n {
                            let eps_below = h[k][c] - h_below_hat[c];
                            let eps_above = eps[k][c];
                            let jac_c = wt_eps[c] * ud[k][c];
                            let grad_k = eps_below - eps_above - jac_c;
                            h[k][c] = (h[k][c] - step_k * grad_k).clamp(-6.0, 6.0);
                        }

                        self.eval_dendritic_pred_with_deriv(
                            k,
                            &h[k],
                            &g_all[k],
                            &mut u[k],
                            &mut ud[k],
                            &mut h_hat[k],
                        );
                        for j in 0..n {
                            eps[k][j] = h[k + 1][j] - h_hat[k][j];
                        }
                        if k > 0 {
                            for j in 0..n {
                                eps[k - 1][j] = h[k][j] - h_hat[k - 1][j];
                            }
                        }
                    }
                }
            }
            RelaxMode::MonotoneLineSearch => {
                const MAX_BT: usize = 10;
                let max_sweeps = t_base + (l / 2).max(4);
                let grad_tol = 0.24 * g_init + 1e-6;

                let mut omega_top = omega_sor;
                let mut omega_layer = vec![omega_sor; l];

                let mut h_cand = vec![0.0f32; n];
                let mut u_cand = vec![0.0f32; n];
                let mut ud_cand = vec![0.0f32; n];
                let mut h_hat_cand = vec![0.0f32; n];
                let mut grad_k_buf = vec![0.0f32; n];

                let mut prev_check_energy = e_init;

                for sweep in 0..max_sweeps {
                    sweeps_done = sweep + 1;
                    let om_cap = if sweep < t_sor { omega_sor } else { 1.0 };

                    let _ = self.eval_readout_probs(&h[l], &mut logits, &mut probs);

                    grad_top.copy_from_slice(&eps[l - 1]);
                    for c in 0..D_OUT {
                        let e_out = (probs[c] - if c == s.y { 1.0 } else { 0.0 }) * (beta_nudge * s_n);
                        let row = &self.w_cls[c * n..(c + 1) * n];
                        for j in 0..n {
                            grad_top[j] += row[j] * e_out;
                        }
                    }

                    let e_top_cur = self.local_energy_top_f64(&h[l], &h_hat[l - 1], s.y, beta_nudge);
                    let mut om_try = omega_top.min(om_cap);
                    let mut accepted_top = false;
                    for bt in 0..=MAX_BT {
                        let step_top = om_try / d_top;
                        for j in 0..n {
                            h_cand[j] = (h[l][j] - step_top * grad_top[j]).clamp(-6.0, 6.0);
                        }
                        let e_top_cand = self.local_energy_top_f64(&h_cand, &h_hat[l - 1], s.y, beta_nudge);
                        if e_top_cand.is_finite() && e_top_cand <= e_top_cur {
                            h[l].copy_from_slice(&h_cand);
                            for j in 0..n {
                                eps[l - 1][j] = h[l][j] - h_hat[l - 1][j];
                            }
                            omega_min_used = omega_min_used.min(om_try);
                            if bt > 0 {
                                omega_top = om_try.max(0.20);
                            } else {
                                omega_top = (omega_top * 1.04).min(om_cap);
                            }
                            accepted_top = true;
                            break;
                        }
                        backtracks_total += 1;
                        om_try *= 0.5;
                    }
                    if !accepted_top {
                        rejected_steps += 1;
                        omega_top = (omega_top * 0.5).max(0.15);
                    }

                    for k in (0..l).rev() {
                        let lay = &self.layers[k];
                        wt_eps.fill(0.0);
                        for r in 0..n {
                            let er = eps[k][r] * s_mupc;
                            let row = &lay.w_dend[r * n..(r + 1) * n];
                            for c in 0..n {
                                wt_eps[c] += row[c] * er;
                            }
                        }
                        let h_below_hat: &[f32] = if k > 0 { &h_hat[k - 1] } else { &h0_hat };
                        for c in 0..n {
                            let eps_below = h[k][c] - h_below_hat[c];
                            let eps_above = eps[k][c];
                            let jac_c = wt_eps[c] * ud[k][c];
                            grad_k_buf[c] = eps_below - eps_above - jac_c;
                        }

                        let e_k_cur = Self::local_energy_node_f64(&h[k], h_below_hat, &h[k + 1], &h_hat[k]);
                        let mut om_try = omega_layer[k].min(om_cap);
                        let mut accepted_k = false;
                        for bt in 0..=MAX_BT {
                            let step_k = om_try / d_layer[k];
                            for c in 0..n {
                                h_cand[c] = (h[k][c] - step_k * grad_k_buf[c]).clamp(-6.0, 6.0);
                            }
                            self.eval_dendritic_pred_with_deriv(
                                k,
                                &h_cand,
                                &g_all[k],
                                &mut u_cand,
                                &mut ud_cand,
                                &mut h_hat_cand,
                            );
                            let e_k_cand = Self::local_energy_node_f64(&h_cand, h_below_hat, &h[k + 1], &h_hat_cand);
                            if e_k_cand.is_finite() && e_k_cand <= e_k_cur {
                                h[k].copy_from_slice(&h_cand);
                                u[k].copy_from_slice(&u_cand);
                                ud[k].copy_from_slice(&ud_cand);
                                h_hat[k].copy_from_slice(&h_hat_cand);
                                for j in 0..n {
                                    eps[k][j] = h[k + 1][j] - h_hat[k][j];
                                }
                                if k > 0 {
                                    for j in 0..n {
                                        eps[k - 1][j] = h[k][j] - h_hat[k - 1][j];
                                    }
                                }
                                omega_min_used = omega_min_used.min(om_try);
                                if bt > 0 {
                                    omega_layer[k] = om_try.max(0.20);
                                } else {
                                    omega_layer[k] = (omega_layer[k] * 1.04).min(om_cap);
                                }
                                accepted_k = true;
                                break;
                            }
                            backtracks_total += 1;
                            om_try *= 0.5;
                        }
                        if !accepted_k {
                            rejected_steps += 1;
                            omega_layer[k] = (omega_layer[k] * 0.5).max(0.15);
                        }
                    }

                    if sweeps_done >= t_base && (sweeps_done - t_base) % 4 == 0 {
                        if g_init <= 1e-3 {
                            break;
                        }
                        let cur_e = self.compute_energy(s.y, &h, &h0_hat, &h_hat, beta_nudge);
                        let cur_g = self.energy_grad_norm(s.y, &h, &h0_hat, &h_hat, &g_all, beta_nudge);
                        let step_drop = (prev_check_energy - cur_e).max(0.0);
                        let total_drop = (e_init - cur_e).max(1e-12);
                        prev_check_energy = cur_e;
                        if cur_g <= grad_tol || (sweeps_done > t_base && step_drop < 5e-3 * total_drop) {
                            break;
                        }
                    }
                }
            }
        }

        let _ = self.eval_readout_probs(&h[l], &mut logits, &mut probs);

        let e_final = self.compute_energy(s.y, &h, &h0_hat, &h_hat, beta_nudge);
        let g_final = self.energy_grad_norm(s.y, &h, &h0_hat, &h_hat, &g_all, beta_nudge);
        let clamped_any = h.iter().flatten().any(|v| v.abs() >= 5.9999);

        let layer_vars: Vec<f64> = eps.iter().map(|e| mean_sq(e)).collect();
        let telem = RelaxTelemetry {
            e_init,
            e_final,
            g_init,
            g_final,
            sweeps_done,
            backtracks_total,
            rejected_steps,
            omega_min_used,
            clamped_any,
        };
        (h, eps, g_all, gd_all, u, probs, layer_vars, telem)
    }

    pub fn relax_mupc(
        &self,
        s: &Sample,
    ) -> (
        Vec<Vec<f32>>,
        Vec<Vec<f32>>,
        Vec<Vec<f32>>,
        Vec<Vec<f32>>,
        Vec<Vec<f32>>,
        [f32; D_OUT],
        Vec<f64>,
        RelaxTelemetry,
    ) {
        self.relax_mupc_with_curvatures(s, None)
    }

    #[inline]
    fn unlabeled_top_energy_and_grad(
        &self,
        h_top: &[f32],
        h_hat_prev: &[f32],
        beta_prior: f32,
        grad_out: &mut [f32],
    ) -> f64 {
        let n = self.width;
        let inv_sigma2 = 0.5f64 / (n as f64).max(1.0);
        let mut e = 0.0f64;
        for j in 0..n {
            let d = (h_top[j] - h_hat_prev[j]) as f64;
            e += 0.5 * d * d;
            grad_out[j] = h_top[j] - h_hat_prev[j];
        }
        let has_protos = self.proto_counts.iter().all(|&c| c > 0);
        if !has_protos || beta_prior <= 0.0 {
            return e;
        }
        let mut neg_dists = [0.0f64; D_OUT];
        for c in 0..D_OUT {
            let mut sq = 0.0f64;
            for j in 0..n {
                let d = (h_top[j] - self.class_protos[c][j]) as f64;
                sq += d * d;
            }
            neg_dists[c] = -inv_sigma2 * sq;
        }
        let lse = log_sum_exp_f64(&neg_dists);
        let mut resp = [0.0f64; D_OUT];
        for c in 0..D_OUT {
            resp[c] = (neg_dists[c] - lse).clamp(-60.0, 0.0).exp();
        }
        let scale_g = (beta_prior as f64) * 2.0 * inv_sigma2;
        for j in 0..n {
            let mut g_p = 0.0f64;
            for c in 0..D_OUT {
                g_p += resp[c] * ((h_top[j] - self.class_protos[c][j]) as f64);
            }
            grad_out[j] += (scale_g * g_p) as f32;
        }
        e - (beta_prior as f64) * lse
    }

    #[inline]
    fn unlabeled_bottom_energy_and_grad(
        &self,
        x: &[f32; D_IN],
        h0: &[f32],
        h0_hat: &[f32],
        h1: &[f32],
        h_hat_0: &[f32],
        lambda_x: f32,
        grad_gen_out: &mut [f32],
    ) -> f64 {
        let n = self.width;
        let mut e = Self::local_energy_node_f64(h0, h0_hat, h1, h_hat_0);
        grad_gen_out.fill(0.0);
        if lambda_x <= 0.0 {
            return e;
        }
        let s_n = 1.0f32 / (n as f32).sqrt();
        for i in 0..D_IN {
            let row = &self.w_gen[i * n..(i + 1) * n];
            let mut x_hat = self.b_gen[i];
            for j in 0..n {
                x_hat += row[j] * h0[j];
            }
            x_hat *= s_n;
            let err = (x_hat - x[i]) as f64;
            e += 0.5 * (lambda_x as f64) * err * err;
            let coeff = (lambda_x as f64 * err * (s_n as f64)) as f32;
            for j in 0..n {
                grad_gen_out[j] += coeff * row[j];
            }
        }
        e
    }

    #[inline]
    fn compute_unlabeled_global_energy_ws(
        &self,
        x: &[f32; D_IN],
        ws: &mut MuPcInferWorkspace,
        beta_prior: f32,
        lambda_x: f32,
    ) -> f64 {
        let n = self.width;
        let l = self.depth;
        let mut e = self.unlabeled_bottom_energy_and_grad(
            x,
            &ws.h[0],
            &ws.h0_hat,
            &ws.h[1],
            &ws.h_hat[0],
            lambda_x,
            &mut ws.grad_tmp,
        );
        for li in 1..(l - 1) {
            for j in 0..n {
                let d = (ws.h[li + 1][j] - ws.h_hat[li][j]) as f64;
                e += 0.5 * d * d;
            }
        }
        if l >= 2 {
            e += self.unlabeled_top_energy_and_grad(
                &ws.h[l],
                &ws.h_hat[l - 1],
                beta_prior,
                &mut ws.grad_tmp,
            );
        }
        e
    }

    /// Glypton 5.1 baseline reflective inference (cold start from scratch, fixed `t_inf = (L/2+4).max(6)`
    /// sweeps, kept verbatim for strictly fair v5.1 vs v5.2 apples-to-apples comparison!).
    pub fn infer_reflective_monotone(&self, x: &[f32; D_IN], ctx: &[f32; D_CTX]) -> ReflectiveInferResult {
        let n = self.width;
        let l = self.depth;
        let s_mupc = 1.0 / ((l * n) as f32).sqrt();
        let beta_prior = 0.30f32;
        let lambda_x = 0.08f32;
        const MAX_BT: usize = 8;

        let (g_all, _) = self.compute_apical_gates(ctx);
        let mut h0_hat = vec![0.0f32; n];
        self.eval_h0_hat(x, &mut h0_hat);

        let mut h: Vec<Vec<f32>> = Vec::with_capacity(l + 1);
        h.push(h0_hat.clone());
        let mut u = vec![vec![0.0f32; n]; l];
        let mut ud = vec![vec![0.0f32; n]; l];
        let mut h_hat = vec![vec![0.0f32; n]; l];
        let mut eps = vec![vec![0.0f32; n]; l];

        for li in 0..l {
            let mut hn = vec![0.0f32; n];
            self.eval_dendritic_pred_with_deriv(li, &h[li], &g_all[li], &mut u[li], &mut ud[li], &mut hn);
            h_hat[li] = hn.clone();
            h.push(hn);
        }

        let mut grad_tmp = vec![0.0f32; n];
        let compute_unlabeled_global_e = |h_ref: &[Vec<f32>], h_hat_ref: &[Vec<f32>], gtmp: &mut [f32]| -> f64 {
            let mut e = self.unlabeled_bottom_energy_and_grad(
                x,
                &h_ref[0],
                &h0_hat,
                &h_ref[1],
                &h_hat_ref[0],
                lambda_x,
                gtmp,
            );
            for li in 1..(l - 1) {
                for j in 0..n {
                    let d = (h_ref[li + 1][j] - h_hat_ref[li][j]) as f64;
                    e += 0.5 * d * d;
                }
            }
            if l >= 2 {
                e += self.unlabeled_top_energy_and_grad(&h_ref[l], &h_hat_ref[l - 1], beta_prior, gtmp);
            }
            e
        };

        let e_init = compute_unlabeled_global_e(&h, &h_hat, &mut grad_tmp);
        let (d_layer, _) = self.compute_curvatures(0.0);
        let d_top = 1.0f32 + beta_prior / (n as f32).max(1.0);
        let gen_sq: f32 = self.w_gen.iter().map(|&w| w * w).sum();
        let d_bottom = d_layer[0] + lambda_x * (gen_sq / (n as f32).max(1.0));

        let t_inf = (l / 2 + 4).max(6);
        let mut omega_top = 1.25f32;
        let mut omega_layer = vec![1.25f32; l];
        let mut backtracks_total = 0usize;

        let mut h_cand = vec![0.0f32; n];
        let mut u_cand = vec![0.0f32; n];
        let mut ud_cand = vec![0.0f32; n];
        let mut h_hat_cand = vec![0.0f32; n];
        let mut wt_eps = vec![0.0f32; n];
        let mut grad_k = vec![0.0f32; n];
        let mut grad_gen = vec![0.0f32; n];

        for _sweep in 0..t_inf {
            let e_top_cur = self.unlabeled_top_energy_and_grad(&h[l], &h_hat[l - 1], beta_prior, &mut grad_k);
            let mut om_try = omega_top;
            for bt in 0..=MAX_BT {
                let st = om_try / d_top;
                for j in 0..n {
                    h_cand[j] = (h[l][j] - st * grad_k[j]).clamp(-6.0, 6.0);
                }
                let e_top_cand = self.unlabeled_top_energy_and_grad(&h_cand, &h_hat[l - 1], beta_prior, &mut grad_tmp);
                if e_top_cand.is_finite() && e_top_cand <= e_top_cur {
                    h[l].copy_from_slice(&h_cand);
                    for j in 0..n {
                        eps[l - 1][j] = h[l][j] - h_hat[l - 1][j];
                    }
                    if bt > 0 {
                        omega_top = om_try.max(0.20);
                    }
                    break;
                }
                backtracks_total += 1;
                om_try *= 0.5;
            }

            for k in (0..l).rev() {
                let lay = &self.layers[k];
                wt_eps.fill(0.0);
                for r in 0..n {
                    let er = eps[k][r] * s_mupc;
                    let row = &lay.w_dend[r * n..(r + 1) * n];
                    for c in 0..n {
                        wt_eps[c] += row[c] * er;
                    }
                }
                let h_below_hat: &[f32] = if k > 0 { &h_hat[k - 1] } else { &h0_hat };
                let e_k_cur = if k == 0 {
                    self.unlabeled_bottom_energy_and_grad(
                        x,
                        &h[0],
                        &h0_hat,
                        &h[1],
                        &h_hat[0],
                        lambda_x,
                        &mut grad_gen,
                    )
                } else {
                    grad_gen.fill(0.0);
                    Self::local_energy_node_f64(&h[k], h_below_hat, &h[k + 1], &h_hat[k])
                };
                for c in 0..n {
                    let eps_below = h[k][c] - h_below_hat[c];
                    let eps_above = eps[k][c];
                    let jac_c = wt_eps[c] * ud[k][c];
                    grad_k[c] = eps_below - eps_above - jac_c + grad_gen[c];
                }
                let dk = if k == 0 { d_bottom } else { d_layer[k] };
                let mut om_try = omega_layer[k];
                for bt in 0..=MAX_BT {
                    let st = om_try / dk;
                    for c in 0..n {
                        h_cand[c] = (h[k][c] - st * grad_k[c]).clamp(-6.0, 6.0);
                    }
                    self.eval_dendritic_pred_with_deriv(
                        k,
                        &h_cand,
                        &g_all[k],
                        &mut u_cand,
                        &mut ud_cand,
                        &mut h_hat_cand,
                    );
                    let e_k_cand = if k == 0 {
                        self.unlabeled_bottom_energy_and_grad(
                            x,
                            &h_cand,
                            &h0_hat,
                            &h[1],
                            &h_hat_cand,
                            lambda_x,
                            &mut grad_tmp,
                        )
                    } else {
                        Self::local_energy_node_f64(&h_cand, h_below_hat, &h[k + 1], &h_hat_cand)
                    };
                    if e_k_cand.is_finite() && e_k_cand <= e_k_cur {
                        h[k].copy_from_slice(&h_cand);
                        u[k].copy_from_slice(&u_cand);
                        ud[k].copy_from_slice(&ud_cand);
                        h_hat[k].copy_from_slice(&h_hat_cand);
                        for j in 0..n {
                            eps[k][j] = h[k + 1][j] - h_hat[k][j];
                        }
                        if k > 0 {
                            for j in 0..n {
                                eps[k - 1][j] = h[k][j] - h_hat[k - 1][j];
                            }
                        }
                        if bt > 0 {
                            omega_layer[k] = om_try.max(0.20);
                        }
                        break;
                    }
                    backtracks_total += 1;
                    om_try *= 0.5;
                }
            }
        }

        let e_final = compute_unlabeled_global_e(&h, &h_hat, &mut grad_tmp);
        let mut logits = [0.0f32; D_OUT];
        let mut probs = [0.0f32; D_OUT];
        let (pred, margin) = self.eval_readout_probs(&h[l], &mut logits, &mut probs);
        ReflectiveInferResult {
            pred,
            probs,
            margin,
            e_init,
            e_final,
            sweeps_done: t_inf,
            backtracks_total,
            early_stopped: false,
        }
    }

    /// Glypton 5.2 · Direct `E-Stitch` Warm-Start + Monotone Early-Stop `μPC` Inference!
    ///
    /// Expects `ws.h[0..=L]` to be pre-initialized directly from `E-Stitch`'s hop representations
    /// (via `WarmStartBridge::fill_all_layers_into`). Zero heap allocations, zero per-call power
    /// iterations (uses cached curvatures), strict `f64` local monotone backtracking (`0` failures
    /// `ef > ei`), and early stopping in `2..=6` sweeps upon prediction/margin or energy stabilization!
    pub fn infer_reflective_warmstart_earlystop(
        &self,
        x: &[f32; D_IN],
        ctx: &[f32; D_CTX],
        cfg: EarlyStopConfig,
        ws: &mut MuPcInferWorkspace,
    ) -> ReflectiveInferResult {
        let n = self.width;
        let l = self.depth;
        let s_mupc = 1.0 / ((l * n) as f32).sqrt();
        const MAX_BT: usize = 8;

        // 1. Apical gates & bottom sensory anchor h0_hat(x) into preallocated workspace
        self.compute_apical_gates_into(ctx, &mut ws.g_all);
        self.eval_h0_hat(x, &mut ws.h0_hat);

        // 2. Anchor bottom sensory blend cleanly while preserving genuine E-Stitch Warm-Start
        //    on all layers `0..=L`, then evaluate initial dendritic predictions & residuals.
        for j in 0..n {
            ws.h[0][j] = (0.5 * ws.h[0][j] + 0.5 * ws.h0_hat[j]).clamp(-6.0, 6.0);
        }
        for layer_h in ws.h.iter_mut().skip(1) {
            for v in layer_h.iter_mut() {
                *v = v.clamp(-6.0, 6.0);
            }
        }
        for li in 0..l {
            self.eval_dendritic_pred_with_deriv(
                li,
                &ws.h[li],
                &ws.g_all[li],
                &mut ws.u[li],
                &mut ws.ud[li],
                &mut ws.h_hat[li],
            );
            for j in 0..n {
                ws.eps[li][j] = ws.h[li + 1][j] - ws.h_hat[li][j];
            }
        }

        // Exact initial variational free energy E_0(h_estitch) in f64
        let e_init = self.compute_unlabeled_global_energy_ws(x, ws, cfg.beta_prior, cfg.lambda_x);

        let fallback_curv;
        let curv = match self.cached_infer_curv.as_ref() {
            Some(c) => c,
            None => {
                let (dl, _) = self.compute_curvatures(0.0);
                let n_f = (n as f32).max(1.0);
                let gen_sq: f32 = self.w_gen.iter().map(|&w| w * w).sum();
                fallback_curv = CachedInferCurvatures {
                    d_bottom: dl[0] + cfg.lambda_x * (gen_sq / n_f),
                    d_top: 1.0f32 + cfg.beta_prior / n_f,
                    d_layer: dl,
                };
                &fallback_curv
            }
        };

        let mut omega_top = 1.25f32;
        ws.omega_layer.fill(1.25f32);
        let mut backtracks_total = 0usize;

        let (mut prev_pred, mut prev_margin) =
            self.eval_readout_probs(&ws.h[l], &mut ws.logits, &mut ws.probs);
        let mut prev_energy = e_init;
        let mut last_computed_energy = e_init;
        let mut energy_is_fresh = true;
        let mut sweeps_done = 0usize;
        let mut early_stopped = false;
        let max_sw = cfg.max_sweeps.max(cfg.min_sweeps).max(1);

        for sweep in 0..max_sw {
            sweeps_done = sweep + 1;
            energy_is_fresh = false;

            // (a) Top node h[L] with exact f64 local monotone backtracking
            let e_top_cur = self.unlabeled_top_energy_and_grad(
                &ws.h[l],
                &ws.h_hat[l - 1],
                cfg.beta_prior,
                &mut ws.grad_k,
            );
            let mut om_try = omega_top;
            for bt in 0..=MAX_BT {
                let st = om_try / curv.d_top;
                for j in 0..n {
                    ws.h_cand[j] = (ws.h[l][j] - st * ws.grad_k[j]).clamp(-6.0, 6.0);
                }
                let e_top_cand = self.unlabeled_top_energy_and_grad(
                    &ws.h_cand,
                    &ws.h_hat[l - 1],
                    cfg.beta_prior,
                    &mut ws.grad_tmp,
                );
                if e_top_cand.is_finite() && e_top_cand <= e_top_cur {
                    ws.h[l].copy_from_slice(&ws.h_cand);
                    for j in 0..n {
                        ws.eps[l - 1][j] = ws.h[l][j] - ws.h_hat[l - 1][j];
                    }
                    if bt > 0 {
                        omega_top = om_try.max(0.20);
                    }
                    break;
                }
                backtracks_total += 1;
                om_try *= 0.5;
            }

            // (b) Interior & bottom value nodes k = L-1 .. 0 with exact f64 local monotone backtracking
            for k in (0..l).rev() {
                let lay = &self.layers[k];
                ws.wt_eps.fill(0.0);
                for r in 0..n {
                    let er = ws.eps[k][r] * s_mupc;
                    let row = &lay.w_dend[r * n..(r + 1) * n];
                    for c in 0..n {
                        ws.wt_eps[c] += row[c] * er;
                    }
                }
                let h_below_hat: &[f32] = if k > 0 { &ws.h_hat[k - 1] } else { &ws.h0_hat };
                let e_k_cur = if k == 0 {
                    self.unlabeled_bottom_energy_and_grad(
                        x,
                        &ws.h[0],
                        &ws.h0_hat,
                        &ws.h[1],
                        &ws.h_hat[0],
                        cfg.lambda_x,
                        &mut ws.grad_gen,
                    )
                } else {
                    ws.grad_gen.fill(0.0);
                    Self::local_energy_node_f64(&ws.h[k], h_below_hat, &ws.h[k + 1], &ws.h_hat[k])
                };
                for c in 0..n {
                    let eps_below = ws.h[k][c] - h_below_hat[c];
                    let eps_above = ws.eps[k][c];
                    let jac_c = ws.wt_eps[c] * ws.ud[k][c];
                    ws.grad_k[c] = eps_below - eps_above - jac_c + ws.grad_gen[c];
                }
                let dk = if k == 0 { curv.d_bottom } else { curv.d_layer[k] };
                let mut om_try = ws.omega_layer[k];
                for bt in 0..=MAX_BT {
                    let st = om_try / dk;
                    for c in 0..n {
                        ws.h_cand[c] = (ws.h[k][c] - st * ws.grad_k[c]).clamp(-6.0, 6.0);
                    }
                    self.eval_dendritic_pred_with_deriv(
                        k,
                        &ws.h_cand,
                        &ws.g_all[k],
                        &mut ws.u_cand,
                        &mut ws.ud_cand,
                        &mut ws.h_hat_cand,
                    );
                    let e_k_cand = if k == 0 {
                        self.unlabeled_bottom_energy_and_grad(
                            x,
                            &ws.h_cand,
                            &ws.h0_hat,
                            &ws.h[1],
                            &ws.h_hat_cand,
                            cfg.lambda_x,
                            &mut ws.grad_tmp,
                        )
                    } else {
                        Self::local_energy_node_f64(&ws.h_cand, h_below_hat, &ws.h[k + 1], &ws.h_hat_cand)
                    };
                    if e_k_cand.is_finite() && e_k_cand <= e_k_cur {
                        ws.h[k].copy_from_slice(&ws.h_cand);
                        ws.u[k].copy_from_slice(&ws.u_cand);
                        ws.ud[k].copy_from_slice(&ws.ud_cand);
                        ws.h_hat[k].copy_from_slice(&ws.h_hat_cand);
                        for j in 0..n {
                            ws.eps[k][j] = ws.h[k + 1][j] - ws.h_hat[k][j];
                        }
                        if k > 0 {
                            for j in 0..n {
                                ws.eps[k - 1][j] = ws.h[k][j] - ws.h_hat[k - 1][j];
                            }
                        }
                        if bt > 0 {
                            ws.omega_layer[k] = om_try.max(0.20);
                        }
                        break;
                    }
                    backtracks_total += 1;
                    om_try *= 0.5;
                }
            }

            // (c) Monotone Early-Stop check after sweep >= min_sweeps
            let (cur_pred, cur_margin) =
                self.eval_readout_probs(&ws.h[l], &mut ws.logits, &mut ws.probs);
            if sweeps_done >= cfg.min_sweeps && sweeps_done < max_sw {
                let cur_energy =
                    self.compute_unlabeled_global_energy_ws(x, ws, cfg.beta_prior, cfg.lambda_x);
                last_computed_energy = cur_energy;
                energy_is_fresh = true;
                let rel_drop = (prev_energy - cur_energy).max(0.0) / e_init.abs().max(1e-9);
                let pred_stable = cur_pred == prev_pred
                    && (cur_margin - prev_margin).abs() < cfg.eps_margin;
                prev_energy = cur_energy;
                prev_pred = cur_pred;
                prev_margin = cur_margin;
                if rel_drop < cfg.eps_rel_energy || pred_stable {
                    early_stopped = true;
                    break;
                }
            } else {
                prev_pred = cur_pred;
                prev_margin = cur_margin;
                if sweeps_done + 1 == cfg.min_sweeps {
                    prev_energy = self.compute_unlabeled_global_energy_ws(
                        x,
                        ws,
                        cfg.beta_prior,
                        cfg.lambda_x,
                    );
                    last_computed_energy = prev_energy;
                    energy_is_fresh = true;
                }
            }
        }

        let e_final = if energy_is_fresh {
            last_computed_energy
        } else {
            self.compute_unlabeled_global_energy_ws(x, ws, cfg.beta_prior, cfg.lambda_x)
        };
        let (pred, margin) = self.eval_readout_probs(&ws.h[l], &mut ws.logits, &mut ws.probs);
        ReflectiveInferResult {
            pred,
            probs: ws.probs,
            margin,
            e_init,
            e_final,
            sweeps_done,
            backtracks_total,
            early_stopped,
        }
    }

    pub fn evaluate_acc(&self, samples: &[Sample]) -> f64 {
        let mut ok = 0usize;
        for s in samples {
            if self.predict(&s.x, &s.ctx) == s.y {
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
    ) -> (f64, f64) {
        let t0 = Instant::now();
        let n = self.width;
        let l = self.depth;
        let s_in = 1.0 / (D_IN as f32).sqrt();
        let s_n = 1.0 / (n as f32).sqrt();
        let s_mupc = 1.0 / ((l * n) as f32).sqrt();
        let beta_nudge = 0.20f32 / ((l + 1) as f32);
        let mut rng = Rng::new(seed ^ 0xA09C_57AA);
        let mut order: Vec<usize> = (0..train_samples.len()).collect();

        let mut g_in = vec![0.0f32; n * D_IN];
        let mut g_bin = vec![0.0f32; n];
        let mut g_w: Vec<Vec<f32>> = (0..l).map(|_| vec![0.0; n * n]).collect();
        let mut g_bp: Vec<Vec<f32>> = (0..l).map(|_| vec![0.0; n]).collect();
        let mut g_api: Vec<Vec<f32>> = (0..l).map(|_| vec![0.0; n * D_CTX]).collect();
        let mut g_ba: Vec<Vec<f32>> = (0..l).map(|_| vec![0.0; n]).collect();
        let mut g_cls = vec![0.0f32; D_OUT * n];
        let mut g_bcls = vec![0.0f32; D_OUT];
        let mut g_gen = vec![0.0f32; D_IN * n];
        let mut g_bgen = vec![0.0f32; D_IN];

        let mut layer_var_acc = vec![0.0f64; l];
        let mut var_count = 0usize;
        let mut du_buf = vec![0.0f32; n];

        for ep in 0..epochs {
            rng.shuffle(&mut order);
            let frac = (ep as f32) / (epochs.max(1) as f32);
            let lr = base_lr * (0.20 + 0.80 * 0.5 * (1.0 + (std::f32::consts::PI * frac).cos()));
            let measure_this = ep == epochs - 1;
            if measure_this {
                layer_var_acc.fill(0.0);
                var_count = 0;
            }

            for chunk in order.chunks(batch_size) {
                g_in.fill(0.0);
                g_bin.fill(0.0);
                for li in 0..l {
                    g_w[li].fill(0.0);
                    g_bp[li].fill(0.0);
                    g_api[li].fill(0.0);
                    g_ba[li].fill(0.0);
                }
                g_cls.fill(0.0);
                g_bcls.fill(0.0);
                g_gen.fill(0.0);
                g_bgen.fill(0.0);

                let (d_layer, d_top) = self.compute_curvatures(beta_nudge);

                for &idx in chunk {
                    let s = &train_samples[idx];
                    let (h_eq, eps, g_eq, gd_eq, u_eq, probs, lvars, _) =
                        self.relax_mupc_with_curvatures(s, Some((&d_layer, d_top)));
                    if measure_this {
                        for li in 0..l {
                            layer_var_acc[li] += lvars[li];
                        }
                        var_count += 1;
                    }

                    let cnt = self.proto_counts[s.y];
                    let alpha_p = if cnt == 0 { 1.0f32 } else { 0.05f32 };
                    for j in 0..n {
                        self.class_protos[s.y][j] =
                            (1.0 - alpha_p) * self.class_protos[s.y][j] + alpha_p * h_eq[l][j];
                    }
                    self.proto_counts[s.y] = cnt.saturating_add(1);

                    for i in 0..D_IN {
                        let row = &self.w_gen[i * n..(i + 1) * n];
                        let mut x_hat = self.b_gen[i];
                        for j in 0..n {
                            x_hat += row[j] * h_eq[0][j];
                        }
                        let ex = (x_hat * s_n - s.x[i]) * s_n;
                        g_bgen[i] += ex;
                        let off = i * n;
                        for j in 0..n {
                            g_gen[off + j] += ex * h_eq[0][j];
                        }
                    }

                    let inv_beta = ((l + 1) as f32) / 0.20f32;
                    for r in 0..n {
                        let off = r * D_IN;
                        let mut acc = self.b_in[r];
                        for c in 0..D_IN {
                            acc += self.w_in[off + c] * s.x[c];
                        }
                        let t0_r = (acc * s_in).tanh();
                        let e0 = (h_eq[0][r] - t0_r) * inv_beta;
                        let d0 = -e0 * (1.0 - t0_r * t0_r) * s_in;
                        g_bin[r] += d0;
                        for c in 0..D_IN {
                            g_in[off + c] += d0 * s.x[c];
                        }
                    }

                    for li in 0..l {
                        let lay = &self.layers[li];
                        let h_prev = &h_eq[li];
                        let e_l = &eps[li];
                        let u_l = &u_eq[li];
                        let g_l = &g_eq[li];
                        let gd_l = &gd_eq[li];

                        du_buf.fill(0.0);
                        for r in 0..n {
                            let d_out = -e_l[r] * inv_beta * s_mupc;
                            let off = r * n;
                            for c in 0..n {
                                g_w[li][off + c] += d_out * u_l[c];
                                du_buf[c] += lay.w_dend[off + c] * d_out;
                            }
                        }

                        for c in 0..n {
                            let pre_c = h_prev[c] + lay.b_pre[c];
                            g_bp[li][c] += du_buf[c] * g_l[c] * dendron_act_deriv(pre_c);
                            let d_api = du_buf[c] * dendron_act(pre_c) * gd_l[c];
                            g_ba[li][c] += d_api;
                            let aoff = c * D_CTX;
                            for k in 0..D_CTX {
                                g_api[li][aoff + k] += d_api * s.ctx[k];
                            }
                        }
                    }

                    let h_last = &h_eq[l];
                    for c in 0..D_OUT {
                        let dz = (probs[c] - if c == s.y { 1.0 } else { 0.0 }) * s_n;
                        g_bcls[c] += dz;
                        let off = c * n;
                        for j in 0..n {
                            g_cls[off + j] += dz * h_last[j];
                        }
                    }
                }

                self.step_cnt += 1;
                let inv_bs = 1.0 / (chunk.len() as f32);
                let b1 = 0.9f32;
                let b2 = 0.999f32;
                let eps_a = 1e-8f32;
                let bc1 = 1.0 - b1.powi(self.step_cnt as i32);
                let bc2 = 1.0 - b2.powi(self.step_cnt as i32);
                let wd = 1e-4f32;

                let step_local = |w: &mut [f32], g: &[f32], m: &mut [f32], v: &mut [f32], lr_l: f32, wd_l: f32| {
                    for i in 0..w.len() {
                        let gi = (g[i] * inv_bs).clamp(-5.0, 5.0) + wd_l * w[i];
                        m[i] = b1 * m[i] + (1.0 - b1) * gi;
                        v[i] = b2 * v[i] + (1.0 - b2) * gi * gi;
                        w[i] -= lr_l * (m[i] / bc1) / ((v[i] / bc2).sqrt() + eps_a);
                    }
                };

                step_local(&mut self.w_in, &g_in, &mut self.m_in, &mut self.v_in, lr, wd);
                step_local(&mut self.b_in, &g_bin, &mut self.m_bin, &mut self.v_bin, lr, 0.0);
                for li in 0..l {
                    let lay = &mut self.layers[li];
                    step_local(&mut lay.w_dend, &g_w[li], &mut lay.m_w, &mut lay.v_w, lr, wd);
                    step_local(&mut lay.b_pre, &g_bp[li], &mut lay.m_bp, &mut lay.v_bp, lr, 0.0);
                    step_local(&mut lay.w_api, &g_api[li], &mut lay.m_api, &mut lay.v_api, lr, wd);
                    step_local(&mut lay.b_api, &g_ba[li], &mut lay.m_ba, &mut lay.v_ba, lr, 0.0);
                }
                step_local(&mut self.w_cls, &g_cls, &mut self.m_cls, &mut self.v_cls, lr * 1.2, wd);
                step_local(&mut self.b_cls, &g_bcls, &mut self.m_bcls, &mut self.v_bcls, lr * 1.2, 0.0);

                let lr_gen = lr * 2.5;
                for i in 0..self.w_gen.len() {
                    let g = (g_gen[i] * inv_bs).clamp(-5.0, 5.0) + 1e-4 * self.w_gen[i];
                    self.w_gen[i] -= lr_gen * g;
                }
                for i in 0..self.b_gen.len() {
                    let g = (g_bgen[i] * inv_bs).clamp(-5.0, 5.0);
                    self.b_gen[i] -= lr_gen * g;
                }
            }
        }

        // Refresh frozen inference curvatures once after training!
        self.refresh_infer_curvatures(0.30, 0.08);
        let train_time_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let layer_err_var: Vec<f64> = layer_var_acc
            .into_iter()
            .map(|v| v / (var_count.max(1) as f64))
            .collect();
        let (evpe_ratio, _) = compute_evpe_stats(&layer_err_var);
        (evpe_ratio, train_time_ms)
    }

    pub fn train_dataset(
        &mut self,
        ds: &Dataset,
        epochs: usize,
        batch_size: usize,
        base_lr: f32,
        seed: u64,
    ) -> (f64, f64, f64, f64) {
        let (evpe_ratio, train_time_ms) =
            self.train_samples(&ds.train, epochs, batch_size, base_lr, seed);
        let test_acc = self.evaluate_acc(&ds.test);
        let train_acc = self.evaluate_acc(&ds.train);
        (train_acc, test_acc, evpe_ratio, train_time_ms)
    }

    pub fn diagnose(
        &self,
        ds: &Dataset,
        seed: u64,
        epoch: usize,
        train_time_ms: f64,
    ) -> MuPcDiagSummary {
        let t0 = Instant::now();
        let l = self.depth;
        let beta = 0.20f32 / ((l + 1) as f32);
        let (d_layer, d_top) = self.compute_curvatures(beta);

        let mut e_inc = 0usize;
        let mut e_nondec = 0usize;
        let mut e_nondec_nontiny = 0usize;
        let mut g_ge25 = 0usize;
        let mut g_gt25_abs = 0usize;
        let mut gmax = 0.0f64;
        let mut gsum = 0.0f64;
        let mut eratio_max = 0.0f64;
        let mut sw_sum = 0usize;
        let mut sw_max = 0usize;
        let mut bt_sum = 0usize;
        let mut layer_var_acc = vec![0.0f64; l];

        for s in &ds.test {
            let (_, _, _, _, _, _, lvars, tel) =
                self.relax_mupc_with_curvatures(s, Some((&d_layer, d_top)));
            assert!(
                tel.e_init.is_finite()
                    && tel.e_final.is_finite()
                    && tel.g_init.is_finite()
                    && tel.g_final.is_finite(),
                "Non-finite energy/gradient in MuPcMonotono!"
            );
            if tel.e_final > tel.e_init {
                e_inc += 1;
            }
            if tel.e_final >= tel.e_init {
                e_nondec += 1;
                if tel.g_init > 1e-6 {
                    e_nondec_nontiny += 1;
                }
            }
            if tel.g_final >= 0.25 * tel.g_init {
                g_ge25 += 1;
            }
            if tel.g_final > 0.25 * tel.g_init + 1e-5 {
                g_gt25_abs += 1;
            }
            if tel.g_init > 0.0 {
                let r = tel.g_final / tel.g_init;
                gmax = gmax.max(r);
                gsum += r;
            }
            if tel.e_init > 0.0 {
                eratio_max = eratio_max.max(tel.e_final / tel.e_init);
            }
            sw_sum += tel.sweeps_done;
            sw_max = sw_max.max(tel.sweeps_done);
            bt_sum += tel.backtracks_total;
            for li in 0..l {
                layer_var_acc[li] += lvars[li];
            }
        }

        let diag_time_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let n_s = ds.test.len().max(1);
        for v in &mut layer_var_acc {
            *v /= n_s as f64;
        }
        let (evpe_ratio, evpe_spread) = compute_evpe_stats(&layer_var_acc);
        let train_acc = self.evaluate_acc(&ds.train);
        let test_acc = self.evaluate_acc(&ds.test);

        MuPcDiagSummary {
            variant: match self.mode {
                RelaxMode::BaseFixedSor => "mupc_base".to_string(),
                RelaxMode::MonotoneLineSearch => "mupc_monotono".to_string(),
            },
            depth: self.depth,
            width: self.width,
            seed,
            epoch,
            n_samples: ds.test.len(),
            train_acc,
            test_acc,
            evpe_ratio,
            evpe_log10_spread: evpe_spread,
            energy_increase_failures: e_inc,
            energy_non_decrease_count: e_nondec,
            energy_non_decrease_nontiny: e_nondec_nontiny,
            grad_ge_25pct: g_ge25,
            grad_gt_25pct_abs1e5: g_gt25_abs,
            grad_ratio_max: gmax,
            grad_ratio_mean: gsum / n_s as f64,
            energy_ratio_max: eratio_max,
            mean_sweeps: sw_sum as f64 / n_s as f64,
            max_sweeps: sw_max,
            mean_backtracks: bt_sum as f64 / n_s as f64,
            train_time_ms,
            diag_time_ms,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tasks::make_hier_parity_dataset;

    #[test]
    fn test_monotone_mupc_zero_energy_increases_ep0_and_ep30_all_depths() {
        for &depth in &[4usize, 8, 12, 16] {
            let ds = make_hier_parity_dataset(617, 256, 80);
            let mut net = MuPcMonotono::new(depth, 32, 617, RelaxMode::MonotoneLineSearch);

            let d0 = net.diagnose(&ds, 617, 0, 0.0);
            assert_eq!(d0.energy_increase_failures, 0);
            assert_eq!(d0.energy_non_decrease_nontiny, 0);
            assert_eq!(d0.grad_ge_25pct, 0);

            let (_, _, _, t_ms) = net.train_dataset(&ds, 30, 16, 0.008, 617);
            let d30 = net.diagnose(&ds, 617, 30, t_ms);
            assert_eq!(d30.energy_increase_failures, 0);
            assert!(d30.energy_ratio_max <= 1.0);
        }
    }

    #[test]
    fn test_warmstart_early_stop_monotone_never_increases_energy() {
        let ds = make_hier_parity_dataset(101, 240, 64);
        let mut net = MuPcMonotono::new(8, 32, 101, RelaxMode::MonotoneLineSearch);
        let _ = net.train_dataset(&ds, 16, 16, 0.008, 101);
        let mut ws = MuPcInferWorkspace::new(8, 32);
        let cfg = EarlyStopConfig::default();

        for s in &ds.test {
            // Initialize from arbitrary perturbed warm-start state
            let (h_raw, _) = net.forward_sweep_raw(&s.x, &s.ctx);
            for (li, row) in h_raw.iter().enumerate() {
                for j in 0..32 {
                    ws.h[li][j] = row[j] + 0.15 * if (li + j) % 2 == 0 { 1.0 } else { -1.0 };
                }
            }
            let res = net.infer_reflective_warmstart_earlystop(&s.x, &s.ctx, cfg, &mut ws);
            assert!(
                res.e_final <= res.e_init + 1e-12,
                "Warm-start early-stop increased energy: {} > {}",
                res.e_final,
                res.e_init
            );
            assert!(res.sweeps_done >= cfg.min_sweeps && res.sweeps_done <= cfg.max_sweeps);
        }
    }
}

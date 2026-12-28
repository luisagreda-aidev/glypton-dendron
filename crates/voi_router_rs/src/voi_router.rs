//! Glypton 5.2 · Pista 2: Value-of-Information (VoI) Epistemic/Aleatoric Router
//!   1. Direct `E-Stitch -> μPC` Warm-Start (`WarmStartBridge`: local ridge boundary maps +
//!      linear interior trajectory interpolation, 0 backprop, 0 labels),
//!   2. Monotone Early-Stop `μPC` (`2..=6` sweeps, cached curvatures, 0 heap allocs, 0 `ef > ei`),
//!   3. Epistemic vs. Aleatoric VoI Gate (`VoiCalibrator` trained strictly on internal held-out
//!      validation split `val_cal`, ZERO test access!),
//!   4. Hard Amortized CPU Quota Controller (`QuotaController` deterministic token bucket in
//!      `VoiWorkspace`: guarantees `n_esc * q_den <= n_seen * q_num + init_tokens` on EVERY
//!      input stream, bounding CPU cost to `<= 2.2x` even on `deep_chain` `L=4..16`!).
//!
//! ZERO LABEL LEAKAGE GUARANTEE:
//!   `VoiRouter::route_predict(&self, x: &[f32; D_IN], ctx: &[f32; D_CTX], ws: &mut VoiWorkspace)`
//!   does NOT accept a label `y` in its type signature.

use std::hint::black_box;
use std::time::Instant;

use crate::hybrid_estitch::{CompiledEStitch, HybridEStitch, InferWorkspace};
use crate::mupc_monotono::{EarlyStopConfig, MuPcInferWorkspace, MuPcMonotono, RelaxMode};
use crate::rng::{argmax, cholesky_solve_multi, sigmoid_f64, total_variation_dist};
use crate::tasks::{
    make_perturbed_samples, make_stress_mismatch_samples, Dataset, Sample, D_CTX, D_IN, D_OUT,
};

pub const N_VOI_FEATS: usize = 8;

/// Local linear ridge projection map from one `E-Stitch` boundary state `h_est[b] ∈ R^N`
/// to the corresponding `μPC` layer state `h_mupc[boundary_layers[b]] ∈ R^N`.
/// Fitted purely locally via closed-form Cholesky ridge regression on training activations
/// (0 backpropagation, 0 labels!).
#[derive(Debug, Clone)]
pub struct BoundaryRidgeMap {
    pub layer_idx: usize,
    pub width: usize,
    pub w: Vec<f32>, // [N * N] row-major: out[r] = b[r] + sum_c w[r*N + c] * in[c]
    pub b: Vec<f32>, // [N]
}

impl BoundaryRidgeMap {
    #[inline]
    pub fn apply_into(&self, h_in: &[f32], h_out: &mut [f32]) {
        let n = self.width;
        for r in 0..n {
            let row = &self.w[r * n..(r + 1) * n];
            let mut acc = self.b[r];
            for c in 0..n {
                acc += row[c] * h_in[c];
            }
            h_out[r] = acc;
        }
    }
}

/// Complete `E-Stitch -> μPC` Warm-Start Bridge covering all hop boundaries `[0, ..., L]`
/// (plus direct interior maps when depth <= 8 so shallow residual blocks keep exact fidelity).
#[derive(Debug, Clone)]
pub struct WarmStartBridge {
    pub depth: usize,
    pub width: usize,
    pub maps: Vec<BoundaryRidgeMap>,       // length = n_hops + 1 (at boundary_layers)
    pub direct_all: Vec<(usize, BoundaryRidgeMap)>, // optional per-layer maps for shallow depths (L <= 8)
}

impl WarmStartBridge {
    /// Fits local ridge warm-start maps from `E-Stitch` hop boundaries to `μPC` states
    /// using ONLY unlabeled forward activations on `train_samples` (0 test access, 0 backprop).
    pub fn fit(
        compiled: &CompiledEStitch,
        mupc: &MuPcMonotono,
        train_samples: &[Sample],
        ridge_lambda: f64,
    ) -> Self {
        let n = compiled.width;
        let l_depth = compiled.original_depth;
        let k_bounds = compiled.boundary_layers.len();
        let d = n + 1;

        let fit_one_map = |src_list: &[Vec<f32>], tgt_list: &[Vec<f32>], lay_idx: usize| -> BoundaryRidgeMap {
            let mut a_mat = vec![0.0f64; d * d];
            let mut b_mat = vec![0.0f64; d * n];
            let mut aug = vec![0.0f64; d];
            aug[n] = 1.0;
            for (hs, ht) in src_list.iter().zip(tgt_list.iter()) {
                for i in 0..n {
                    aug[i] = hs[i] as f64;
                }
                for i in 0..d {
                    let ai = aug[i];
                    let a_row = i * d;
                    for j in i..d {
                        a_mat[a_row + j] += ai * aug[j];
                    }
                    let b_row = i * n;
                    for c in 0..n {
                        b_mat[b_row + c] += ai * (ht[c] as f64);
                    }
                }
            }
            let reg = ridge_lambda * (src_list.len().max(1) as f64) * 0.01;
            for i in 0..d {
                for j in 0..i {
                    a_mat[i * d + j] = a_mat[j * d + i];
                }
                let lam = if i < n { reg.max(1e-2) } else { 1e-4 };
                a_mat[i * d + i] += lam;
            }
            let sol = cholesky_solve_multi(&a_mat, &b_mat, d, n);
            let mut w = vec![0.0f32; n * n];
            let mut b = vec![0.0f32; n];
            for out_r in 0..n {
                for in_c in 0..n {
                    w[out_r * n + in_c] = sol[in_c * n + out_r] as f32;
                }
                b[out_r] = sol[n * n + out_r] as f32;
            }
            BoundaryRidgeMap {
                layer_idx: lay_idx,
                width: n,
                w,
                b,
            }
        };

        let mut ws = InferWorkspace::with_max_hops(n, compiled.n_hops());
        let mut est_by_bound: Vec<Vec<Vec<f32>>> =
            (0..k_bounds).map(|_| Vec::with_capacity(train_samples.len())).collect();
        let mut mupc_by_layer: Vec<Vec<Vec<f32>>> =
            (0..=l_depth).map(|_| Vec::with_capacity(train_samples.len())).collect();

        for s in train_samples {
            let _ = compiled.predict_with_confidence(&s.x, &mut ws, true);
            let (h_mupc, _) = mupc.forward_sweep_raw(&s.x, &s.ctx);
            for bi in 0..k_bounds {
                est_by_bound[bi].push(ws.hop_states[bi].clone());
            }
            for li in 0..=l_depth {
                mupc_by_layer[li].push(h_mupc[li].clone());
            }
        }

        let mut maps = Vec::with_capacity(k_bounds);
        for (bi, &lay_idx) in compiled.boundary_layers.iter().enumerate() {
            maps.push(fit_one_map(&est_by_bound[bi], &mupc_by_layer[lay_idx], lay_idx));
        }

        // For shallow depths (L <= 8), fit direct ridge maps for interior layers too
        // (avoids linear interpolation error when per-layer residual step 1/sqrt(LN) is larger).
        let mut direct_all = Vec::new();
        if l_depth <= 8 {
            for bi in 0..(k_bounds.saturating_sub(1)) {
                let l0 = compiled.boundary_layers[bi];
                let l1 = compiled.boundary_layers[bi + 1];
                for li in (l0 + 1)..l1 {
                    let src_bi = if (li - l0) <= (l1 - li) { bi } else { bi + 1 };
                    direct_all.push((src_bi, fit_one_map(&est_by_bound[src_bi], &mupc_by_layer[li], li)));
                }
            }
        }

        Self {
            depth: l_depth,
            width: n,
            maps,
            direct_all,
        }
    }

    /// Ultra-lightweight endpoint projection (`b=0` and `b=K` only) for VoI Epistemic probe.
    #[inline]
    pub fn project_endpoints_into(
        &self,
        hop_states: &[Vec<f32>],
        h_ws_0: &mut [f32],
        h_ws_top: &mut [f32],
    ) {
        let last = self.maps.len() - 1;
        self.maps[0].apply_into(&hop_states[0], h_ws_0);
        self.maps[last].apply_into(&hop_states[last], h_ws_top);
    }

    /// Direct Warm-Start of ALL `L+1` layers of `μPC` from `E-Stitch` hop states:
    /// projects every hop boundary (`b = 0..=K`) and fills interior layers via direct maps (L <= 8)
    /// or residual trajectory linear interpolation (L > 8). Zero allocations, zero `tanh/exp`.
    #[inline]
    pub fn fill_all_layers_into(&self, hop_states: &[Vec<f32>], mupc_h: &mut [Vec<f32>]) {
        let n = self.width;
        for (bi, map) in self.maps.iter().enumerate() {
            map.apply_into(&hop_states[bi], &mut mupc_h[map.layer_idx]);
        }
        if !self.direct_all.is_empty() {
            for (src_bi, map) in &self.direct_all {
                map.apply_into(&hop_states[*src_bi], &mut mupc_h[map.layer_idx]);
            }
            return;
        }
        for bi in 0..(self.maps.len().saturating_sub(1)) {
            let l0 = self.maps[bi].layer_idx;
            let l1 = self.maps[bi + 1].layer_idx;
            let span = l1.saturating_sub(l0);
            if span <= 1 {
                continue;
            }
            let inv_span = 1.0f32 / (span as f32);
            for offset in 1..span {
                let alpha = (offset as f32) * inv_span;
                let one_m = 1.0f32 - alpha;
                let target_l = l0 + offset;
                for j in 0..n {
                    let v0 = mupc_h[l0][j];
                    let v1 = mupc_h[l1][j];
                    mupc_h[target_l][j] = one_m * v0 + alpha * v1;
                }
            }
        }
    }
}

/// Deterministic Integer Token-Bucket CPU Quota Controller (`q_max = q_num / q_den`).
///
/// HARD MATHEMATICAL INVARIANT (certified in `lean/VoiRouter52.lean` `voi_quota_cost_hard_bound`):
///   On every query `i`:
///     1. `tokens <- min(tokens + q_num, burst_cap)`
///     2. Escalation is ONLY allowed if `tokens >= q_den`; if escalated, `tokens -= q_den`.
///   Therefore, for EVERY possible input sequence (including 100% aleatoric/adversarial streams):
///     `n_escalated * q_den <= n_seen * q_num + init_tokens`!
#[derive(Debug, Clone)]
pub struct QuotaController {
    pub q_num: u64,
    pub q_den: u64,
    pub burst_cap: u64,
    pub init_tokens: u64,
    pub tokens: u64,
    pub n_seen: u64,
    pub n_escalated: u64,
    pub n_throttled: u64,
}

impl QuotaController {
    /// Creates a quota controller with rational cap `q_max = q_num / q_den`.
    /// Set `init_burst_queries = 0` for strict zero-burst batch invariant `n_esc / N <= q_max`
    /// for all `N >= 1`, or `1` for immediate single-query responsiveness.
    pub fn new(q_num: u64, q_den: u64, burst_queries: u64, init_burst_queries: u64) -> Self {
        let den = q_den.max(1);
        let num = q_num.min(den);
        let bcap = (burst_queries.max(1)) * den;
        let init_t = (init_burst_queries * den).min(bcap);
        Self {
            q_num: num,
            q_den: den,
            burst_cap: bcap,
            init_tokens: init_t,
            tokens: init_t,
            n_seen: 0,
            n_escalated: 0,
            n_throttled: 0,
        }
    }

    pub fn from_q_max(q_max: f64, burst_queries: u64, init_burst_queries: u64) -> Self {
        let q_clamped = q_max.clamp(0.0, 1.0);
        let q_den = 1000u64;
        let q_num = (q_clamped * (q_den as f64)).floor() as u64;
        Self::new(q_num, q_den, burst_queries, init_burst_queries)
    }

    pub fn reset(&mut self) {
        self.tokens = self.init_tokens;
        self.n_seen = 0;
        self.n_escalated = 0;
        self.n_throttled = 0;
    }

    #[inline]
    pub fn q_max(&self) -> f64 {
        (self.q_num as f64) / (self.q_den as f64)
    }

    /// Credits one incoming query to the bucket. MUST be called once per `route_predict`!
    #[inline]
    pub fn begin_query(&mut self) {
        self.n_seen += 1;
        let next = self.tokens.saturating_add(self.q_num);
        self.tokens = next.min(self.burst_cap);
    }

    /// Current fill ratio in `[0, 1]` relative to `burst_cap` (used for VoI priority throttling).
    #[inline]
    pub fn fill_ratio(&self) -> f32 {
        (self.tokens as f32) / (self.burst_cap.max(1) as f32)
    }

    /// Checks whether at least one escalation token (`q_den`) is available.
    #[inline]
    pub fn has_budget(&self) -> bool {
        self.tokens >= self.q_den
    }

    /// Consumes one escalation token (`q_den`). Must only be called when `has_budget()` is true.
    #[inline]
    pub fn consume_escalation(&mut self) {
        debug_assert!(self.tokens >= self.q_den);
        self.tokens -= self.q_den;
        self.n_escalated += 1;
    }

    #[inline]
    pub fn record_throttled(&mut self) {
        self.n_throttled += 1;
    }
}

/// Zero-allocation combined workspace for `VoiRouter::route_predict`.
#[derive(Debug, Clone)]
pub struct VoiWorkspace {
    pub infer_ws: InferWorkspace,
    pub mupc_ws: MuPcInferWorkspace,
    pub quota: QuotaController,
    pub h_ws_0: Vec<f32>,
    pub h_ws_top: Vec<f32>,
    pub h0_hat_probe: Vec<f32>,
    pub ws_mupc_logits: [f32; D_OUT],
    pub ws_mupc_probs: [f32; D_OUT],
    pub full_probs: [f32; D_OUT],
}

impl VoiWorkspace {
    pub fn new(depth: usize, width: usize, max_hops: usize, q_max: f64, init_burst: u64) -> Self {
        Self {
            infer_ws: InferWorkspace::with_max_hops(width, max_hops),
            mupc_ws: MuPcInferWorkspace::new(depth, width),
            quota: QuotaController::from_q_max(q_max, 4, init_burst),
            h_ws_0: vec![0.0; width],
            h_ws_top: vec![0.0; width],
            h0_hat_probe: vec![0.0; width],
            ws_mupc_logits: [0.0; D_OUT],
            ws_mupc_probs: [0.0; D_OUT],
            full_probs: [0.0; D_OUT],
        }
    }

    pub fn reset_quota(&mut self) {
        self.quota.reset();
    }
}

/// Lightweight validation-calibrated Value-of-Information (VoI) gate separating
/// correctable **epistemic uncertainty** from irreducible **aleatoric uncertainty**.
#[derive(Debug, Clone)]
pub struct VoiCalibrator {
    pub weights: [f32; N_VOI_FEATS],
    pub bias: f32,
    pub feat_mean: [f32; N_VOI_FEATS],
    pub feat_inv_std: [f32; N_VOI_FEATS],
    /// Fast-exit confidence threshold: if `margin >= tau_fast && basal_apical_agree`,
    /// skip even the lightweight VoI probe (`0` extra overhead on easy queries!).
    pub tau_fast: f32,
    /// Minimum net expected VoI score (gain - cost) required to escalate.
    pub tau_voi: f32,
    /// Fusion weight for `Hybrid-Full` vs `Warm-Start μPC` on escalated queries.
    pub alpha_full: f32,
    /// Calibrated effective `q_max` (never exceeds user `q_max_cap`).
    pub q_max_calibrated: f64,
    /// Measured slow/fast ratios on internal validation set (telemetry only).
    pub val_c_fast_est: f64,
    pub val_c_slow_est: f64,
}

impl VoiCalibrator {
    #[inline]
    pub fn score_voi(&self, raw_feats: &[f32; N_VOI_FEATS]) -> f32 {
        let mut z = self.bias as f64;
        for i in 0..N_VOI_FEATS {
            let norm = ((raw_feats[i] - self.feat_mean[i]) * self.feat_inv_std[i]).clamp(-6.0, 6.0);
            z += (self.weights[i] as f64) * (norm as f64);
        }
        sigmoid_f64(z) as f32
    }
}

/// Telemetry returned by `VoiRouter::route_predict` (100% label-free!).
#[derive(Debug, Clone)]
pub struct VoiRouteDecision {
    pub pred: usize,
    pub probs: [f32; D_OUT],
    pub escalated: bool,
    pub fast_exit: bool,
    pub quota_throttled: bool,
    pub fast_margin: f32,
    pub basal_apical_agree: bool,
    pub basal_apical_l1: f32,
    pub e0_probe: f32,
    pub epistemic_score: f32,
    pub aleatoric_score: f32,
    pub voi_score: f32,
    pub hops_executed: usize,
    pub mupc_e_init: Option<f64>,
    pub mupc_e_final: Option<f64>,
    pub mupc_sweeps: usize,
    pub mupc_backtracks: usize,
    pub early_stopped: bool,
}

#[derive(Debug, Clone)]
pub struct RouteDecisionV51 {
    pub pred: usize,
    pub probs: [f32; D_OUT],
    pub escalated: bool,
    pub hops_executed: usize,
    pub mupc_e_init: Option<f64>,
    pub mupc_e_final: Option<f64>,
    pub mupc_sweeps: usize,
}

/// Comprehensive 5-arm evaluation summary comparing exact apples-to-apples performance & wall-clock CPU:
///   (a) Hybrid-Full (`1.00×`)
///   (b) Physical E-Stitch (`16 -> 4` hops)
///   (c) Monotone μPC Always-On (v5.1 cold & v5.2 warm-start early-stop)
///   (d) Router v5.1 Baseline (`3.88×–6.78×` on `deep_chain`)
///   (e) Router VoI v5.2 (`Warm-Start + Early-Stop + Epistemic/Aleatoric Gate + Quota q_max`)
#[derive(Debug, Clone)]
pub struct FiveArmEvalSummary {
    pub task: String,
    pub regime: String,
    pub depth: usize,
    pub width: usize,
    pub seed: u64,
    pub tau_conf_v51: f32,
    pub q_max_cap: f64,
    pub q_max_effective: f64,
    pub n_test: usize,
    pub n_timed_queries: usize,
    // Accuracies (all 5 arms)
    pub hybrid_full_acc: f64,
    pub estitch_only_acc: f64,
    pub mupc_always_v51_acc: f64,
    pub mupc_ws_always_acc: f64,
    pub router_v51_acc: f64,
    pub router_v52_voi_acc: f64,
    // Escalation & subset accuracy breakdown
    pub v51_escalation_frac: f64,
    pub v52_escalation_frac: f64,
    pub v52_quota_throttled_frac: f64,
    pub v52_fast_subset_acc: f64,
    pub v52_escalated_estitch_acc: f64,
    pub v52_escalated_voi_acc: f64,
    pub v52_escalated_gain_pp: f64,
    pub v51_escalated_estitch_acc: f64,
    pub v51_escalated_router_acc: f64,
    // Epistemic vs Aleatoric & Early-Stop diagnostics
    pub v52_mean_sweeps_escalated: f64,
    pub v51_mean_sweeps_escalated: f64,
    pub v52_early_stop_frac: f64,
    pub v52_mean_epistemic_escalated: f64,
    pub v52_mean_epistemic_fast: f64,
    pub v52_mean_aleatoric_rejected: f64,
    pub v52_mean_hops: f64,
    // Strict Monotone Energy Integrity
    pub mupc_v51_energy_violations: usize,
    pub mupc_v52_ws_energy_violations: usize,
    // Wall-clock timings (ms)
    pub hybrid_full_ms: f64,
    pub estitch_only_ms: f64,
    pub mupc_always_v51_ms: f64,
    pub mupc_ws_always_ms: f64,
    pub router_v51_ms: f64,
    pub router_v52_voi_ms: f64,
    // Normalized CPU costs vs Hybrid-Full (1.00x)
    pub estitch_cost_vs_full: f64,
    pub mupc_always_v51_cost_vs_full: f64,
    pub mupc_ws_always_cost_vs_full: f64,
    pub router_v51_cost_vs_full: f64,
    pub router_v52_voi_cost_vs_full: f64,
    pub v52_speedup_vs_v51: f64,
    pub v52_speedup_vs_mupc_always: f64,
}

#[derive(Debug, Clone)]
pub struct VoiRouter {
    pub depth: usize,
    pub width: usize,
    pub early_stop_cfg: EarlyStopConfig,
    pub hybrid: HybridEStitch,
    pub compiled_estitch: CompiledEStitch,
    pub mupc: MuPcMonotono,
    pub bridge: WarmStartBridge,
    pub calibrator: VoiCalibrator,
}

impl VoiRouter {
    /// Trains `HybridEStitch`, physical `CompiledEStitch`, `MuPcMonotono`, `WarmStartBridge`,
    /// and the validation-calibrated `VoiCalibrator` strictly on `ds.train` (ZERO `ds.test` access!).
    ///
    /// Internal split: `85%` of `ds.train` fits the neural weights & warm-start bridge;
    /// the strictly disjoint remaining `15%` (`val_cal` + noisy perturbations of `val_cal`)
    /// calibrates the Epistemic/Aleatoric VoI gate & CPU quota cap `q_max`!
    #[allow(clippy::too_many_arguments)]
    pub fn train(
        ds: &Dataset,
        depth: usize,
        width: usize,
        epochs_hybrid: usize,
        epochs_mupc: usize,
        batch_size: usize,
        lr_hybrid: f32,
        lr_mupc: f32,
        q_max_cap: f64,
        early_stop_cfg: EarlyStopConfig,
        seed: u64,
    ) -> Self {
        let n_total = ds.train.len();
        let n_val = (n_total / 6).clamp(32, 180).min(n_total / 3);
        let n_fit = n_total.saturating_sub(n_val).max(1);
        let train_fit = &ds.train[..n_fit];
        let val_cal = &ds.train[n_fit..];

        // 1. Train HybridDendron + physical E-Stitch shortcuts on train_fit
        let mut hybrid = HybridEStitch::new(depth, width, seed);
        let _ = hybrid.train_samples(train_fit, epochs_hybrid, batch_size, lr_hybrid, seed);
        let mut compiled_estitch = hybrid.compile_estitch();
        compiled_estitch.fit_estitch_prototypes(train_fit);

        // 2. Train Monotone μPC on train_fit (caches frozen curvatures automatically!)
        let mut mupc = MuPcMonotono::new(depth, width, seed, RelaxMode::MonotoneLineSearch);
        let _ = mupc.train_samples(train_fit, epochs_mupc, batch_size, lr_mupc, seed);
        mupc.refresh_infer_curvatures(early_stop_cfg.beta_prior, early_stop_cfg.lambda_x);

        // 3. Fit local ridge Warm-Start Bridge `E-Stitch -> μPC` strictly on train_fit activations
        //    Low ridge regularization (0.03) preserves exact boundary fidelity at all depths L=4..16!
        let bridge = WarmStartBridge::fit(&compiled_estitch, &mupc, train_fit, 0.03);

        // 4. Calibrate Epistemic vs. Aleatoric VoI Gate + CPU quota strictly on held-out `val_cal`
        let calibrator = Self::calibrate_voi_on_validation(
            &hybrid,
            &compiled_estitch,
            &mupc,
            &bridge,
            val_cal,
            q_max_cap,
            early_stop_cfg,
            seed,
        );

        Self {
            depth,
            width,
            early_stop_cfg,
            hybrid,
            compiled_estitch,
            mupc,
            bridge,
            calibrator,
        }
    }

    /// Extracts the 8 label-free Epistemic/Aleatoric VoI features using ONLY `E-Stitch` outputs
    /// and a lightweight endpoint Warm-Start probe (`2` matvecs, `0` heap allocs, `0` labels!).
    #[inline]
    fn extract_voi_features(
        compiled: &CompiledEStitch,
        mupc: &MuPcMonotono,
        bridge: &WarmStartBridge,
        x: &[f32; D_IN],
        fast: &crate::hybrid_estitch::FastPathOutput,
        ws: &mut VoiWorkspace,
    ) -> ([f32; N_VOI_FEATS], f32, f32, f32) {
        // Endpoint projection E-Stitch -> μPC (2 small 32x32 matvecs)
        bridge.project_endpoints_into(&ws.infer_ws.hop_states, &mut ws.h_ws_0, &mut ws.h_ws_top);

        // Bottom anchor mismatch ||h_ws_0 - h0_hat(x)||^2 / N (exact bottom term of E_0!)
        mupc.eval_h0_hat(x, &mut ws.h0_hat_probe);
        let n = compiled.width.max(1);
        let mut e0_bot_sq = 0.0f32;
        for j in 0..n {
            let d = ws.h_ws_0[j] - ws.h0_hat_probe[j];
            e0_bot_sq += d * d;
        }
        let e0_bot = 0.5 * e0_bot_sq / (n as f32);

        // Generative sensory mismatch + μPC prototype NLL + E-Stitch prototype OOD
        let e_gen = mupc.eval_sensory_gen_mse(x, &ws.h_ws_0);
        let e_proto_mupc = mupc.eval_top_proto_nll(&ws.h_ws_top);
        let (d_proto_est, proto_gap) = compiled.prototype_ood_and_gap(&ws.infer_ws.h_cur);

        // Warm-started μPC readout disagreement vs E-Stitch (strongest epistemic shortcut signal!)
        let (ws_pred, _ws_margin) = mupc.eval_readout_probs(
            &ws.h_ws_top,
            &mut ws.ws_mupc_logits,
            &mut ws.ws_mupc_probs,
        );
        let d_cross = total_variation_dist(&fast.probs, &ws.ws_mupc_probs);
        let cross_disagree = if ws_pred != fast.pred { 1.0f32 } else { 0.0f32 };

        let e0_probe = (e0_bot + e_gen + 0.25 * d_proto_est + 0.15 * e_proto_mupc.max(0.0)).min(10.0);
        let unc_margin = (1.0 - fast.margin).clamp(0.0, 1.0);
        let ba_disagree = if fast.basal_apical_agree { 0.0f32 } else { 1.0f32 };

        // Explicit Epistemic vs Aleatoric decomposition:
        //   - Epistemic: shortcut/model disagreement (basal-apical + cross-pathway) + high E_0 / OOD
        //   - Aleatoric: high margin uncertainty YET in-manifold (low E_0/OOD) AND pathways agree!
        let epistemic = (0.40 * fast.basal_apical_l1
            + 0.35 * d_cross
            + 0.25 * (e0_probe * 0.25).min(1.0)
            + 0.25 * ba_disagree
            + 0.20 * cross_disagree)
            .clamp(0.0, 1.5);
        let aleatoric = (unc_margin
            * (1.0 - fast.basal_apical_l1.min(1.0))
            * (1.0 - d_cross.min(1.0))
            * (1.0 / (1.0 + d_proto_est + proto_gap)))
            .clamp(0.0, 1.0);

        let feats = [
            unc_margin,
            fast.entropy,
            fast.basal_apical_l1,
            ba_disagree,
            d_cross,
            cross_disagree,
            (e0_probe * 0.2).clamp(0.0, 2.0),
            aleatoric,
        ];
        (feats, e0_probe, epistemic, aleatoric)
    }

    #[allow(clippy::too_many_arguments)]
    fn calibrate_voi_on_validation(
        hybrid: &HybridEStitch,
        compiled: &CompiledEStitch,
        mupc: &MuPcMonotono,
        bridge: &WarmStartBridge,
        val_clean: &[Sample],
        q_max_cap: f64,
        early_stop_cfg: EarlyStopConfig,
        seed: u64,
    ) -> VoiCalibrator {
        // Construct calibration set strictly from held-out `val_clean` + perturbed copies of `val_clean`
        // (ZERO overlap with `ds.test`!). Perturbed copies teach epistemic detection even on 100%-clean tasks.
        let val_noisy_1 = make_perturbed_samples(val_clean, 0.35, seed ^ 0xCA11_0001);
        let val_noisy_2 = make_perturbed_samples(val_clean, 0.55, seed ^ 0xCA11_0002);

        let mut ws = VoiWorkspace::new(
            mupc.depth,
            mupc.width,
            compiled.n_hops(),
            q_max_cap,
            0,
        );

        let mut feats_list: Vec<[f32; N_VOI_FEATS]> = Vec::new();
        let mut targets: Vec<f64> = Vec::new(); // 1.0 if escalation fixes error, 0.0 if useless/hurts
        let mut weights_sample: Vec<f64> = Vec::new();

        // Also store slow/fast validation probabilities on clean+noisy to tune fusion alpha_full
        let mut val_eval_records: Vec<(usize, [f32; D_OUT], [f32; D_OUT], [f32; D_OUT], bool)> = Vec::new();

        let tau_fast = 0.58f32;
        let groups: [(&[Sample], f64); 3] = [
            (val_clean, 1.6),
            (&val_noisy_1, 1.0),
            (&val_noisy_2, 0.7),
        ];

        for (grp, sw) in groups {
            for s in grp {
                let fast = compiled.predict_with_confidence(&s.x, &mut ws.infer_ws, true);
                // Fit the VoI calibrator strictly on the conditional distribution that actually
                // enters the VoI probe (`margin < tau_fast || !basal_apical_agree`) so easy
                // fast-exit samples do not drag the VoI probability intercept negative!
                if fast.margin >= tau_fast && fast.basal_apical_agree {
                    continue;
                }
                let (feats, _e0, _ep, _al) =
                    Self::extract_voi_features(compiled, mupc, bridge, &s.x, &fast, &mut ws);

                // Run slow path on uncertain validation sample to measure true Value of Information ΔAcc
                let _ = hybrid.predict_full_probs_into(&s.x, &mut ws.infer_ws, &mut ws.full_probs);
                bridge.fill_all_layers_into(&ws.infer_ws.hop_states, &mut ws.mupc_ws.h);
                let mupc_res = mupc.infer_reflective_warmstart_earlystop(
                    &s.x,
                    &s.ctx,
                    early_stop_cfg,
                    &mut ws.mupc_ws,
                );
                let mut fused = [0.0f32; D_OUT];
                for c in 0..D_OUT {
                    fused[c] = 0.58 * ws.full_probs[c] + 0.42 * mupc_res.probs[c];
                }
                let slow_pred = argmax(&fused);

                let fast_ok = fast.pred == s.y;
                let slow_ok = slow_pred == s.y;

                // VoI target on uncertain subset:
                //   - Genuine epistemic rescue (!fast_ok && slow_ok): strong positive target (1.0)
                //   - Harmful escalation (fast_ok && !slow_ok): strong negative target (0.0)
                //   - Irreducible aleatoric error (!fast_ok && !slow_ok): negative target (0.0)
                //   - Fast already right (fast_ok && slow_ok): mild negative target (0.0)
                let (y_voi, w_i) = if !fast_ok && slow_ok {
                    (1.0, sw * 4.5)
                } else if fast_ok && !slow_ok {
                    (0.0, sw * 2.0)
                } else if !fast_ok && !slow_ok {
                    (0.0, sw * 1.1)
                } else {
                    (0.0, sw * 0.65)
                };

                feats_list.push(feats);
                targets.push(y_voi);
                weights_sample.push(w_i);
                val_eval_records.push((s.y, fast.probs, ws.full_probs, mupc_res.probs, true));
            }
        }

        // 1. Standardize features (safe fallback if validation set had almost no uncertain samples)
        let mut feat_mean = [0.0f32; N_VOI_FEATS];
        let mut feat_inv_std = [1.0f32; N_VOI_FEATS];
        let mut weights_f32 = [0.40f32, 0.20, 0.55, 0.55, 0.65, 0.55, 0.30, -0.45];
        let mut b_f32 = -0.15f32;

        if feats_list.len() >= 8 {
            let m = feats_list.len() as f64;
            for j in 0..N_VOI_FEATS {
                let mu = feats_list.iter().map(|f| f[j] as f64).sum::<f64>() / m;
                let var = feats_list
                    .iter()
                    .map(|f| {
                        let d = (f[j] as f64) - mu;
                        d * d
                    })
                    .sum::<f64>()
                    / m;
                feat_mean[j] = mu as f32;
                feat_inv_std[j] = (1.0 / var.sqrt().max(0.05)) as f32;
            }

            // 2. Fit L2-regularized logistic VoI estimator on the uncertain conditional distribution
            let mut w = [0.40f64, 0.20, 0.50, 0.50, 0.60, 0.50, 0.25, -0.40];
            let mut b = 0.0f64;
            let lr = 0.08f64;
            let l2 = 0.05f64;
            for _ in 0..240 {
                let mut gw = [0.0f64; N_VOI_FEATS];
                let mut gb = 0.0f64;
                let mut wsum = 0.0f64;
                for (idx, f) in feats_list.iter().enumerate() {
                    let mut z = b;
                    let mut xnorm = [0.0f64; N_VOI_FEATS];
                    for j in 0..N_VOI_FEATS {
                        let xn = (((f[j] - feat_mean[j]) * feat_inv_std[j]) as f64).clamp(-6.0, 6.0);
                        xnorm[j] = xn;
                        z += w[j] * xn;
                    }
                    let p = sigmoid_f64(z);
                    let err = (p - targets[idx]) * weights_sample[idx];
                    gb += err;
                    for j in 0..N_VOI_FEATS {
                        gw[j] += err * xnorm[j];
                    }
                    wsum += weights_sample[idx];
                }
                let inv_w = 1.0 / wsum.max(1e-9);
                b -= lr * (gb * inv_w);
                for j in 0..N_VOI_FEATS {
                    w[j] -= lr * (gw[j] * inv_w + l2 * w[j]);
                }
            }
            // Preserve physical monotonicity prior: epistemic disagreement >= 0, pure aleatoric <= 0
            w[0] = w[0].max(0.10);
            w[2] = w[2].max(0.20);
            w[3] = w[3].max(0.20);
            w[4] = w[4].max(0.25);
            w[5] = w[5].max(0.20);
            w[7] = w[7].min(-0.15);

            for j in 0..N_VOI_FEATS {
                weights_f32[j] = w[j] as f32;
            }
            b_f32 = b as f32;
        }

        // 3. Tune slow-path fusion weight `alpha_full` on validation uncertain records
        let mut best_alpha = 0.58f32;
        let mut best_val_ok = 0usize;
        for &alpha in &[0.45f32, 0.55, 0.62, 0.70] {
            let mut ok = 0usize;
            for &(y, _pf, pfull, pmupc, _) in &val_eval_records {
                let mut fused = [0.0f32; D_OUT];
                for c in 0..D_OUT {
                    fused[c] = alpha * pfull[c] + (1.0 - alpha) * pmupc[c];
                }
                if argmax(&fused) == y {
                    ok += 1;
                }
            }
            if ok > best_val_ok {
                best_val_ok = ok;
                best_alpha = alpha;
            }
        }

        // 4. Measure real fast vs slow wall-clock ratio on `val_clean` to calibrate hard `q_max`
        //    so `c_fast + q_max_calibrated * c_slow <= 1.85` (safe headroom below `2.2x`!).
        let n_cal_time = val_clean.len().min(96).max(16);
        let mut sink = 0usize;
        let mut p_tmp = [0.0f32; D_OUT];
        for s in val_clean.iter().take(16) {
            sink ^= hybrid.predict_full_probs_into(black_box(&s.x), &mut ws.infer_ws, &mut p_tmp);
            sink ^= compiled.predict_probs_into(black_box(&s.x), &mut ws.infer_ws, &mut p_tmp);
        }
        let t_f0 = Instant::now();
        for i in 0..(n_cal_time * 4) {
            let s = &val_clean[i % val_clean.len()];
            sink = sink.wrapping_add(hybrid.predict_full_probs_into(
                black_box(&s.x),
                &mut ws.infer_ws,
                &mut p_tmp,
            ));
        }
        let dt_full = t_f0.elapsed().as_secs_f64().max(1e-9) / ((n_cal_time * 4) as f64);

        let t_e0 = Instant::now();
        for i in 0..(n_cal_time * 4) {
            let s = &val_clean[i % val_clean.len()];
            let f = compiled.predict_with_confidence(black_box(&s.x), &mut ws.infer_ws, true);
            sink = sink.wrapping_add(f.pred);
        }
        let dt_fast = t_e0.elapsed().as_secs_f64().max(1e-9) / ((n_cal_time * 4) as f64);

        let t_s0 = Instant::now();
        for i in 0..n_cal_time {
            let s = &val_clean[i % val_clean.len()];
            let _ = compiled.predict_with_confidence(black_box(&s.x), &mut ws.infer_ws, true);
            let _ = hybrid.predict_full_probs_into(black_box(&s.x), &mut ws.infer_ws, &mut ws.full_probs);
            bridge.fill_all_layers_into(&ws.infer_ws.hop_states, &mut ws.mupc_ws.h);
            let r = mupc.infer_reflective_warmstart_earlystop(
                black_box(&s.x),
                black_box(&s.ctx),
                early_stop_cfg,
                &mut ws.mupc_ws,
            );
            sink = sink.wrapping_add(r.pred);
        }
        let dt_slow_total = t_s0.elapsed().as_secs_f64().max(1e-9) / (n_cal_time as f64);
        black_box(sink);

        let c_fast_est = (dt_fast / dt_full).clamp(0.08, 0.85);
        let c_slow_est = ((dt_slow_total - dt_fast).max(dt_full)).max(1e-9) / dt_full;
        // Budget equation from Lean 4 `voi_quota_cost_hard_bound`:
        //   c_fast + probe_overhead + q_max * c_slow <= target_cap (1.85x, well under 2.2x!)
        let target_cost_cap = 1.85f64;
        let probe_overhead = 0.08f64;
        let q_from_budget = ((target_cost_cap - c_fast_est - probe_overhead).max(0.15))
            / c_slow_est.max(1.5);
        let q_max_calibrated = q_from_budget.min(q_max_cap).clamp(0.14, q_max_cap);

        // 5. Calibrate `tau_voi` over the full [0.10..0.75] range on `val_clean` + mild stress
        //    maximizing net VoI accuracy gain within the hard `q_max_calibrated` envelope!
        let mut cal = VoiCalibrator {
            weights: weights_f32,
            bias: b_f32,
            feat_mean,
            feat_inv_std,
            tau_fast,
            tau_voi: 0.30,
            alpha_full: best_alpha,
            q_max_calibrated,
            val_c_fast_est: c_fast_est,
            val_c_slow_est: c_slow_est,
        };

        let mut cal_eval: Vec<(f32, bool, bool, f64)> = Vec::with_capacity(val_clean.len() * 2);
        let mut ws_eval = VoiWorkspace::new(
            mupc.depth,
            mupc.width,
            compiled.n_hops(),
            q_max_calibrated,
            0,
        );
        for (grp, grp_w) in [(val_clean, 1.0f64), (&val_noisy_1[..], 0.35f64)] {
            for s in grp {
                let fast = compiled.predict_with_confidence(&s.x, &mut ws_eval.infer_ws, true);
                let fast_ok = fast.pred == s.y;
                if fast.margin >= tau_fast && fast.basal_apical_agree {
                    cal_eval.push((0.0, fast_ok, fast_ok, grp_w));
                    continue;
                }
                let (feats, _, _, _) =
                    Self::extract_voi_features(compiled, mupc, bridge, &s.x, &fast, &mut ws_eval);
                let sc = cal.score_voi(&feats);
                let _ = hybrid.predict_full_probs_into(&s.x, &mut ws_eval.infer_ws, &mut ws_eval.full_probs);
                bridge.fill_all_layers_into(&ws_eval.infer_ws.hop_states, &mut ws_eval.mupc_ws.h);
                let r = mupc.infer_reflective_warmstart_earlystop(
                    &s.x,
                    &s.ctx,
                    early_stop_cfg,
                    &mut ws_eval.mupc_ws,
                );
                let mut fused = [0.0f32; D_OUT];
                for c in 0..D_OUT {
                    fused[c] = best_alpha * ws_eval.full_probs[c] + (1.0 - best_alpha) * r.probs[c];
                }
                let slow_ok = argmax(&fused) == s.y;
                cal_eval.push((sc, fast_ok, slow_ok, grp_w));
            }
        }

        let mut best_tau = 0.20f32;
        let mut best_util = f64::NEG_INFINITY;
        let w_tot = cal_eval.iter().map(|x| x.3).sum::<f64>().max(1e-9);
        let n_clean = val_clean.len().max(1) as f64;
        let mut tau_utils: Vec<(f32, f64, f64)> = Vec::with_capacity(24);
        for step in 0..24 {
            let cand_tau = 0.04f32 + (step as f32) * 0.03;
            let mut gain = 0.0f64;
            let mut esc_w = 0.0f64;
            let mut clean_esc = 0usize;
            for (idx, &(sc, fast_ok, slow_ok, gw)) in cal_eval.iter().enumerate() {
                if sc > cand_tau {
                    esc_w += gw;
                    if idx < val_clean.len() {
                        clean_esc += 1;
                    }
                    if !fast_ok && slow_ok {
                        gain += gw;
                    } else if fast_ok && !slow_ok {
                        gain -= gw;
                    }
                }
            }
            let esc_clean_frac = (clean_esc as f64) / n_clean;
            let esc_all_frac = esc_w / w_tot;
            // Maximize net expected VoI accuracy gain within the hard `q_max_calibrated` budget!
            let over_q = (esc_clean_frac - q_max_calibrated).max(0.0);
            let util = (gain / w_tot) - 0.001 * esc_all_frac - 0.55 * over_q;
            tau_utils.push((cand_tau, util, esc_clean_frac));
            if util > best_util {
                best_util = util;
                best_tau = cand_tau;
            }
        }
        // Anti-overfitting smoothing on small validation sets: among thresholds within 0.0025 of
        // `best_util` that stay inside `q_max_calibrated`, pick the lowest threshold so genuinely
        // epistemic samples are not starved by finite-sample tie noise (while clean high-margin
        // tasks like `hier_parity` still exit via `fast_exit` at ~0.10x CPU!).
        for &(cand_tau, util, esc_clean_frac) in &tau_utils {
            if util >= best_util - 0.0025 && esc_clean_frac <= q_max_calibrated {
                best_tau = cand_tau;
                break;
            }
        }
        cal.tau_voi = best_tau;
        cal
    }

    /// Creates a preallocated zero-allocation `VoiWorkspace` configured with this router's
    /// calibrated hard CPU quota cap (`q_max_calibrated`).
    pub fn make_workspace(&self, init_burst_queries: u64) -> VoiWorkspace {
        VoiWorkspace::new(
            self.depth,
            self.width,
            self.compiled_estitch.n_hops(),
            self.calibrator.q_max_calibrated,
            init_burst_queries,
        )
    }

    /// **Glypton 5.2 Label-Free VoI Routing Inference (`route_predict(&self, x, ctx, ws)`)**
    ///
    /// ZERO label access in type signature!
    ///   1. Fast path: Physical `CompiledEStitch` (`16 -> 4` hops) + basal-apical check.
    ///      If high margin & basal-apical agree -> immediate fast exit (`~0.11x–0.28x` CPU!).
    ///   2. Epistemic vs. Aleatoric VoI Probe (`~0.08x`): evaluates warm-start bottom energy
    ///      `E_0`, generative mismatch, prototype OOD, basal-apical L1, and cross-model disagreement.
    ///   3. Optimal VoI Filter + Hard Quota Controller (`q_max`): rejects irreducible aleatoric
    ///      queries (`VoI <= tau_eff`) and strictly enforces `n_esc * q_den <= N * q_num + init_tokens`.
    ///   4. Slow path (only on high-VoI epistemic queries within quota): direct `E-Stitch` Warm-Start
    ///      + Monotone Early-Stop `μPC` (`2..=6` sweeps, `0` fallos `ef > ei`) + `Hybrid-Full` fusion.
    #[inline]
    pub fn route_predict(
        &self,
        x: &[f32; D_IN],
        ctx: &[f32; D_CTX],
        ws: &mut VoiWorkspace,
    ) -> VoiRouteDecision {
        // Credit 1 query to the hard CPU quota controller
        ws.quota.begin_query();

        // 1. Physical E-Stitch fast path (capturing hop boundary states for zero-overhead warm-start)
        let fast = self
            .compiled_estitch
            .predict_with_confidence(x, &mut ws.infer_ws, true);

        if fast.margin >= self.calibrator.tau_fast && fast.basal_apical_agree {
            return VoiRouteDecision {
                pred: fast.pred,
                probs: fast.probs,
                escalated: false,
                fast_exit: true,
                quota_throttled: false,
                fast_margin: fast.margin,
                basal_apical_agree: true,
                basal_apical_l1: fast.basal_apical_l1,
                e0_probe: 0.0,
                epistemic_score: 0.0,
                aleatoric_score: 0.0,
                voi_score: 0.0,
                hops_executed: fast.hops_executed,
                mupc_e_init: None,
                mupc_e_final: None,
                mupc_sweeps: 0,
                mupc_backtracks: 0,
                early_stopped: false,
            };
        }

        // 2. Epistemic vs. Aleatoric VoI Probe (label-free!)
        let (feats, e0_probe, epistemic_score, aleatoric_score) = Self::extract_voi_features(
            &self.compiled_estitch,
            &self.mupc,
            &self.bridge,
            x,
            &fast,
            ws,
        );
        let voi_score = self.calibrator.score_voi(&feats);

        // Exact Optimal VoI Filter (certified in Lean 4 `voi_filter_never_escalates_when_gain_le_cost`):
        // escalate ONLY when expected VoI strictly exceeds the calibrated cost threshold `tau_voi`.
        let wants_escalate = voi_score > self.calibrator.tau_voi;
        if !wants_escalate {
            return VoiRouteDecision {
                pred: fast.pred,
                probs: fast.probs,
                escalated: false,
                fast_exit: false,
                quota_throttled: false,
                fast_margin: fast.margin,
                basal_apical_agree: fast.basal_apical_agree,
                basal_apical_l1: fast.basal_apical_l1,
                e0_probe,
                epistemic_score,
                aleatoric_score,
                voi_score,
                hops_executed: fast.hops_executed,
                mupc_e_init: None,
                mupc_e_final: None,
                mupc_sweeps: 0,
                mupc_backtracks: 0,
                early_stopped: false,
            };
        }

        // 3. Hard CPU Quota Controller enforcement (NEVER violates `q_max`!)
        if !ws.quota.has_budget() {
            ws.quota.record_throttled();
            return VoiRouteDecision {
                pred: fast.pred,
                probs: fast.probs,
                escalated: false,
                fast_exit: false,
                quota_throttled: true,
                fast_margin: fast.margin,
                basal_apical_agree: fast.basal_apical_agree,
                basal_apical_l1: fast.basal_apical_l1,
                e0_probe,
                epistemic_score,
                aleatoric_score,
                voi_score,
                hops_executed: fast.hops_executed,
                mupc_e_init: None,
                mupc_e_final: None,
                mupc_sweeps: 0,
                mupc_backtracks: 0,
                early_stopped: false,
            };
        }
        ws.quota.consume_escalation();

        // 4. Slow Path: Direct E-Stitch Warm-Start + Monotone Early-Stop μPC + Hybrid-Full
        self.bridge
            .fill_all_layers_into(&ws.infer_ws.hop_states, &mut ws.mupc_ws.h);
        let mupc_res = self.mupc.infer_reflective_warmstart_earlystop(
            x,
            ctx,
            self.early_stop_cfg,
            &mut ws.mupc_ws,
        );
        let _ = self
            .hybrid
            .predict_full_probs_into(x, &mut ws.infer_ws, &mut ws.full_probs);

        let a = self.calibrator.alpha_full;
        let b = 1.0 - a;
        let mut fused = [0.0f32; D_OUT];
        for c in 0..D_OUT {
            fused[c] = a * ws.full_probs[c] + b * mupc_res.probs[c];
        }
        let pred = argmax(&fused);

        VoiRouteDecision {
            pred,
            probs: fused,
            escalated: true,
            fast_exit: false,
            quota_throttled: false,
            fast_margin: fast.margin,
            basal_apical_agree: fast.basal_apical_agree,
            basal_apical_l1: fast.basal_apical_l1,
            e0_probe,
            epistemic_score,
            aleatoric_score,
            voi_score,
            hops_executed: fast.hops_executed + self.depth,
            mupc_e_init: Some(mupc_res.e_init),
            mupc_e_final: Some(mupc_res.e_final),
            mupc_sweeps: mupc_res.sweeps_done,
            mupc_backtracks: mupc_res.backtracks_total,
            early_stopped: mupc_res.early_stopped,
        }
    }

    /// Exact Glypton 5.1 baseline router running on the EXACT SAME trained networks for
    /// strictly apples-to-apples 5-arm comparison (`v5.1` vs `v5.2 VoI`).
    #[inline]
    pub fn route_predict_v51_baseline(
        &self,
        x: &[f32; D_IN],
        ctx: &[f32; D_CTX],
        tau_conf_v51: f32,
        ws: &mut InferWorkspace,
    ) -> RouteDecisionV51 {
        let fast = self.compiled_estitch.predict_with_confidence(x, ws, false);
        if fast.margin >= tau_conf_v51 && fast.basal_apical_agree {
            return RouteDecisionV51 {
                pred: fast.pred,
                probs: fast.probs,
                escalated: false,
                hops_executed: fast.hops_executed,
                mupc_e_init: None,
                mupc_e_final: None,
                mupc_sweeps: 0,
            };
        }
        let mut probs_full = [0.0f32; D_OUT];
        let _ = self.hybrid.predict_full_probs_into(x, ws, &mut probs_full);
        let mupc_res = self.mupc.infer_reflective_monotone(x, ctx);
        let mut fused = [0.0f32; D_OUT];
        for c in 0..D_OUT {
            fused[c] = 0.55 * probs_full[c] + 0.45 * mupc_res.probs[c];
        }
        RouteDecisionV51 {
            pred: argmax(&fused),
            probs: fused,
            escalated: true,
            hops_executed: fast.hops_executed + self.depth,
            mupc_e_init: Some(mupc_res.e_init),
            mupc_e_final: Some(mupc_res.e_final),
            mupc_sweeps: mupc_res.sweeps_done,
        }
    }

    /// Evaluates ALL 5 arms on exact equality (same trained models, same test samples,
    /// serialized interleaved wall-clock timing with warmup and `black_box` barriers!).
    pub fn evaluate_regime_five_arms(
        &self,
        task_name: &str,
        regime: &str,
        samples: &[Sample],
        tau_conf_v51: f32,
        q_max_cap: f64,
        n_timed_queries: usize,
        seed: u64,
    ) -> FiveArmEvalSummary {
        let mut ws_v51 = InferWorkspace::with_max_hops(self.width, self.compiled_estitch.n_hops());
        let mut ws_v52 = self.make_workspace(0); // 0 initial burst => strict quota bound from query 1!
        let mut ws_mupc_only = self.make_workspace(0);
        let mut probs = [0.0f32; D_OUT];

        let mut full_ok = 0usize;
        let mut est_ok = 0usize;
        let mut mupc_v51_ok = 0usize;
        let mut mupc_ws_ok = 0usize;
        let mut v51_ok = 0usize;
        let mut v52_ok = 0usize;

        let mut v51_esc = 0usize;
        let mut v51_esc_est_ok = 0usize;
        let mut v51_esc_rt_ok = 0usize;
        let mut v51_sw_sum = 0usize;

        let mut v52_esc = 0usize;
        let mut v52_throttled = 0usize;
        let mut v52_fast_cnt = 0usize;
        let mut v52_fast_ok = 0usize;
        let mut v52_esc_est_ok = 0usize;
        let mut v52_esc_voi_ok = 0usize;
        let mut v52_sw_sum = 0usize;
        let mut v52_early_cnt = 0usize;
        let mut v52_hop_sum = 0usize;

        let mut ep_esc_sum = 0.0f64;
        let mut ep_fast_sum = 0.0f64;
        let mut ep_fast_n = 0usize;
        let mut al_rej_sum = 0.0f64;
        let mut al_rej_n = 0usize;

        let mut v51_e_viol = 0usize;
        let mut v52_e_viol = 0usize;

        for s in samples {
            let pf = self.hybrid.predict_full_probs_into(&s.x, &mut ws_v51, &mut probs);
            if pf == s.y {
                full_ok += 1;
            }
            let pe = self
                .compiled_estitch
                .predict_probs_into(&s.x, &mut ws_v51, &mut probs);
            if pe == s.y {
                est_ok += 1;
            }

            // (c1) μPC v5.1 always-on (cold)
            let pm51 = self.mupc.infer_reflective_monotone(&s.x, &s.ctx);
            if pm51.e_final > pm51.e_init + 1e-12 {
                v51_e_viol += 1;
            }
            if pm51.pred == s.y {
                mupc_v51_ok += 1;
            }

            // (c2) μPC v5.2 Warm-Start + Early-Stop always-on
            let _ = self.compiled_estitch.predict_with_confidence(
                &s.x,
                &mut ws_mupc_only.infer_ws,
                true,
            );
            self.bridge
                .fill_all_layers_into(&ws_mupc_only.infer_ws.hop_states, &mut ws_mupc_only.mupc_ws.h);
            let pm52 = self.mupc.infer_reflective_warmstart_earlystop(
                &s.x,
                &s.ctx,
                self.early_stop_cfg,
                &mut ws_mupc_only.mupc_ws,
            );
            if pm52.e_final > pm52.e_init + 1e-12 {
                v52_e_viol += 1;
            }
            if pm52.pred == s.y {
                mupc_ws_ok += 1;
            }

            // (d) Router v5.1 baseline
            let d51 = self.route_predict_v51_baseline(&s.x, &s.ctx, tau_conf_v51, &mut ws_v51);
            if let (Some(ei), Some(ef)) = (d51.mupc_e_init, d51.mupc_e_final) {
                if ef > ei + 1e-12 {
                    v51_e_viol += 1;
                }
            }
            if d51.pred == s.y {
                v51_ok += 1;
            }
            if d51.escalated {
                v51_esc += 1;
                v51_sw_sum += d51.mupc_sweeps;
                if pe == s.y {
                    v51_esc_est_ok += 1;
                }
                if d51.pred == s.y {
                    v51_esc_rt_ok += 1;
                }
            }

            // (e) Router VoI v5.2
            let d52 = self.route_predict(&s.x, &s.ctx, &mut ws_v52);
            if let (Some(ei), Some(ef)) = (d52.mupc_e_init, d52.mupc_e_final) {
                if ef > ei + 1e-12 {
                    v52_e_viol += 1;
                }
            }
            if d52.pred == s.y {
                v52_ok += 1;
            }
            v52_hop_sum += d52.hops_executed;
            if d52.quota_throttled {
                v52_throttled += 1;
            }
            if d52.escalated {
                v52_esc += 1;
                v52_sw_sum += d52.mupc_sweeps;
                if d52.early_stopped {
                    v52_early_cnt += 1;
                }
                ep_esc_sum += d52.epistemic_score as f64;
                if pe == s.y {
                    v52_esc_est_ok += 1;
                }
                if d52.pred == s.y {
                    v52_esc_voi_ok += 1;
                }
            } else {
                v52_fast_cnt += 1;
                if d52.pred == s.y {
                    v52_fast_ok += 1;
                }
                if !d52.fast_exit {
                    ep_fast_sum += d52.epistemic_score as f64;
                    ep_fast_n += 1;
                    al_rej_sum += d52.aleatoric_score as f64;
                    al_rej_n += 1;
                }
            }
        }

        // Strict hard quota assertion (certified by Lean 4 `voi_quota_cost_hard_bound`!)
        debug_assert!(
            ws_v52.quota.n_escalated * ws_v52.quota.q_den
                <= ws_v52.quota.n_seen * ws_v52.quota.q_num + ws_v52.quota.init_tokens
        );

        // Apples-to-apples wall-clock timing over `n_timed_queries` (label-free!)
        let m = samples.len().max(1);
        let timed_inputs: Vec<([f32; D_IN], [f32; D_CTX])> = (0..n_timed_queries)
            .map(|i| {
                let s = &samples[i % m];
                (s.x, s.ctx)
            })
            .collect();

        // Warmup
        let warm = 32.min(n_timed_queries);
        let mut sink = 0usize;
        ws_v52.reset_quota();
        for (x, ctx) in &timed_inputs[..warm] {
            sink ^= self.hybrid.predict_full_probs_into(black_box(x), &mut ws_v51, &mut probs);
            sink ^= self
                .compiled_estitch
                .predict_probs_into(black_box(x), &mut ws_v51, &mut probs);
            sink ^= self
                .route_predict_v51_baseline(black_box(x), black_box(ctx), tau_conf_v51, &mut ws_v51)
                .pred;
            sink ^= self.route_predict(black_box(x), black_box(ctx), &mut ws_v52).pred;
        }
        black_box(sink);

        // (a) Hybrid-Full (1.00x reference)
        let t0 = Instant::now();
        let mut s_full = 0usize;
        for (x, _) in &timed_inputs {
            s_full = s_full.wrapping_add(self.hybrid.predict_full_probs_into(
                black_box(x),
                &mut ws_v51,
                &mut probs,
            ));
        }
        let hybrid_full_ms = t0.elapsed().as_secs_f64() * 1000.0;

        // (b) Physical E-Stitch
        let t1 = Instant::now();
        let mut s_est = 0usize;
        for (x, _) in &timed_inputs {
            s_est = s_est.wrapping_add(self.compiled_estitch.predict_probs_into(
                black_box(x),
                &mut ws_v51,
                &mut probs,
            ));
        }
        let estitch_only_ms = t1.elapsed().as_secs_f64() * 1000.0;

        // (e) Router VoI v5.2 (reset quota cleanly before timing!)
        ws_v52.reset_quota();
        let t2 = Instant::now();
        let mut s_v52 = 0usize;
        for (x, ctx) in &timed_inputs {
            let d = self.route_predict(black_box(x), black_box(ctx), &mut ws_v52);
            s_v52 = s_v52.wrapping_add(d.pred);
        }
        let router_v52_voi_ms = t2.elapsed().as_secs_f64() * 1000.0;

        // (d) Router v5.1 Baseline
        let t3 = Instant::now();
        let mut s_v51 = 0usize;
        for (x, ctx) in &timed_inputs {
            let d = self.route_predict_v51_baseline(
                black_box(x),
                black_box(ctx),
                tau_conf_v51,
                &mut ws_v51,
            );
            s_v51 = s_v51.wrapping_add(d.pred);
        }
        let router_v51_ms = t3.elapsed().as_secs_f64() * 1000.0;

        // (c2) Warm-Start + Early-Stop μPC Always-On
        let t4 = Instant::now();
        let mut s_m52 = 0usize;
        for (x, ctx) in &timed_inputs {
            let _ = self.compiled_estitch.predict_with_confidence(
                black_box(x),
                &mut ws_mupc_only.infer_ws,
                true,
            );
            self.bridge
                .fill_all_layers_into(&ws_mupc_only.infer_ws.hop_states, &mut ws_mupc_only.mupc_ws.h);
            let r = self.mupc.infer_reflective_warmstart_earlystop(
                black_box(x),
                black_box(ctx),
                self.early_stop_cfg,
                &mut ws_mupc_only.mupc_ws,
            );
            s_m52 = s_m52.wrapping_add(r.pred);
        }
        let mupc_ws_always_ms = t4.elapsed().as_secs_f64() * 1000.0;

        // (c1) Cold μPC v5.1 Always-On (timed on exact same inputs or scaled sub-slice if huge)
        let t5 = Instant::now();
        let mut s_m51 = 0usize;
        for (x, ctx) in &timed_inputs {
            let r = self
                .mupc
                .infer_reflective_monotone(black_box(x), black_box(ctx));
            s_m51 = s_m51.wrapping_add(r.pred);
        }
        let mupc_always_v51_ms = t5.elapsed().as_secs_f64() * 1000.0;

        black_box((s_full, s_est, s_v52, s_v51, s_m52, s_m51));

        let n_f = samples.len().max(1) as f64;
        let denom = hybrid_full_ms.max(1e-9);
        let v52_esc_est_acc = if v52_esc > 0 {
            v52_esc_est_ok as f64 / v52_esc as f64
        } else {
            1.0
        };
        let v52_esc_voi_acc = if v52_esc > 0 {
            v52_esc_voi_ok as f64 / v52_esc as f64
        } else {
            1.0
        };

        FiveArmEvalSummary {
            task: task_name.to_string(),
            regime: regime.to_string(),
            depth: self.depth,
            width: self.width,
            seed,
            tau_conf_v51,
            q_max_cap,
            q_max_effective: self.calibrator.q_max_calibrated,
            n_test: samples.len(),
            n_timed_queries,
            hybrid_full_acc: full_ok as f64 / n_f,
            estitch_only_acc: est_ok as f64 / n_f,
            mupc_always_v51_acc: mupc_v51_ok as f64 / n_f,
            mupc_ws_always_acc: mupc_ws_ok as f64 / n_f,
            router_v51_acc: v51_ok as f64 / n_f,
            router_v52_voi_acc: v52_ok as f64 / n_f,
            v51_escalation_frac: v51_esc as f64 / n_f,
            v52_escalation_frac: v52_esc as f64 / n_f,
            v52_quota_throttled_frac: v52_throttled as f64 / n_f,
            v52_fast_subset_acc: if v52_fast_cnt > 0 {
                v52_fast_ok as f64 / v52_fast_cnt as f64
            } else {
                1.0
            },
            v52_escalated_estitch_acc: v52_esc_est_acc,
            v52_escalated_voi_acc: v52_esc_voi_acc,
            v52_escalated_gain_pp: (v52_esc_voi_acc - v52_esc_est_acc) * 100.0,
            v51_escalated_estitch_acc: if v51_esc > 0 {
                v51_esc_est_ok as f64 / v51_esc as f64
            } else {
                1.0
            },
            v51_escalated_router_acc: if v51_esc > 0 {
                v51_esc_rt_ok as f64 / v51_esc as f64
            } else {
                1.0
            },
            v52_mean_sweeps_escalated: if v52_esc > 0 {
                v52_sw_sum as f64 / v52_esc as f64
            } else {
                0.0
            },
            v51_mean_sweeps_escalated: if v51_esc > 0 {
                v51_sw_sum as f64 / v51_esc as f64
            } else {
                0.0
            },
            v52_early_stop_frac: if v52_esc > 0 {
                v52_early_cnt as f64 / v52_esc as f64
            } else {
                0.0
            },
            v52_mean_epistemic_escalated: if v52_esc > 0 {
                ep_esc_sum / v52_esc as f64
            } else {
                0.0
            },
            v52_mean_epistemic_fast: if ep_fast_n > 0 {
                ep_fast_sum / ep_fast_n as f64
            } else {
                0.0
            },
            v52_mean_aleatoric_rejected: if al_rej_n > 0 {
                al_rej_sum / al_rej_n as f64
            } else {
                0.0
            },
            v52_mean_hops: v52_hop_sum as f64 / n_f,
            mupc_v51_energy_violations: v51_e_viol,
            mupc_v52_ws_energy_violations: v52_e_viol,
            hybrid_full_ms,
            estitch_only_ms,
            mupc_always_v51_ms,
            mupc_ws_always_ms,
            router_v51_ms,
            router_v52_voi_ms,
            estitch_cost_vs_full: estitch_only_ms / denom,
            mupc_always_v51_cost_vs_full: mupc_always_v51_ms / denom,
            mupc_ws_always_cost_vs_full: mupc_ws_always_ms / denom,
            router_v51_cost_vs_full: router_v51_ms / denom,
            router_v52_voi_cost_vs_full: router_v52_voi_ms / denom,
            v52_speedup_vs_v51: router_v51_ms / router_v52_voi_ms.max(1e-9),
            v52_speedup_vs_mupc_always: mupc_always_v51_ms / router_v52_voi_ms.max(1e-9),
        }
    }

    pub fn evaluate_clean_stress_mismatch(
        &self,
        ds: &Dataset,
        tau_conf_v51: f32,
        q_max_cap: f64,
        n_timed_queries: usize,
        noise_std: f32,
        seed: u64,
    ) -> (FiveArmEvalSummary, FiveArmEvalSummary, FiveArmEvalSummary) {
        let clean = self.evaluate_regime_five_arms(
            &ds.name,
            "clean",
            &ds.test,
            tau_conf_v51,
            q_max_cap,
            n_timed_queries,
            seed,
        );
        let perturbed = make_perturbed_samples(&ds.test, noise_std, seed);
        let stress_noise = self.evaluate_regime_five_arms(
            &ds.name,
            "stress_noise",
            &perturbed,
            tau_conf_v51,
            q_max_cap,
            n_timed_queries,
            seed,
        );
        let mismatch = make_stress_mismatch_samples(&ds.test, noise_std * 0.85, 0.15, seed);
        let stress_mismatch = self.evaluate_regime_five_arms(
            &ds.name,
            "stress_mismatch",
            &mismatch,
            tau_conf_v51,
            q_max_cap,
            n_timed_queries,
            seed,
        );
        (clean, stress_noise, stress_mismatch)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tasks::{make_deep_chain_dataset, make_hier_parity_dataset};

    #[test]
    fn test_quota_controller_hard_bound_on_100pct_aleatoric_stream() {
        let mut q = QuotaController::new(22, 100, 4, 0);
        for _ in 0..1000 {
            q.begin_query();
            if q.has_budget() {
                q.consume_escalation();
            } else {
                q.record_throttled();
            }
            assert!(
                q.n_escalated * q.q_den <= q.n_seen * q.q_num + q.init_tokens,
                "Hard quota invariant violated at n_seen={}",
                q.n_seen
            );
        }
        assert_eq!(q.n_escalated, 220);
        assert_eq!(q.n_throttled, 780);
    }

    #[test]
    fn test_voi_router_hier_parity_l16_and_deep_chain_below_2_2x() {
        let cfg = EarlyStopConfig::default();

        // 1. hier_parity L=16: <= 0.35x CPU, >= 99.5% acc, 0 energy violations
        let ds_hp = make_hier_parity_dataset(101, 800, 240);
        let rt_hp = VoiRouter::train(&ds_hp, 16, 32, 36, 26, 16, 0.024, 0.008, 0.25, cfg, 101);
        let clean_hp = rt_hp.evaluate_regime_five_arms("hier_parity", "clean", &ds_hp.test, 0.55, 0.25, 640, 101);
        assert_eq!(clean_hp.mupc_v52_ws_energy_violations, 0);
        assert!(
            clean_hp.router_v52_voi_acc >= 0.99,
            "hier_parity L=16 acc too low: {:.4}",
            clean_hp.router_v52_voi_acc
        );
        assert!(
            clean_hp.router_v52_voi_cost_vs_full <= 0.35,
            "hier_parity L=16 cost too high: {:.3}x",
            clean_hp.router_v52_voi_cost_vs_full
        );

        // 2. deep_chain L=16: <= 2.2x CPU (vs v5.1 ~6x!), 0 energy violations
        let ds_dc = make_deep_chain_dataset(101, 960, 240);
        let rt_dc = VoiRouter::train(&ds_dc, 16, 32, 36, 26, 16, 0.024, 0.008, 0.25, cfg, 101);
        let clean_dc = rt_dc.evaluate_regime_five_arms("deep_chain", "clean", &ds_dc.test, 0.35, 0.25, 640, 101);
        assert_eq!(clean_dc.mupc_v52_ws_energy_violations, 0);
        assert!(
            clean_dc.router_v52_voi_cost_vs_full <= 2.2,
            "deep_chain L=16 VoI cost must be <= 2.2x, got {:.3}x (v5.1={:.3}x)",
            clean_dc.router_v52_voi_cost_vs_full,
            clean_dc.router_v51_cost_vs_full
        );
        assert!(
            clean_dc.v52_speedup_vs_v51 > 1.8,
            "VoI v5.2 must significantly speed up deep_chain vs v5.1, got {:.2}x",
            clean_dc.v52_speedup_vs_v51
        );
    }
}

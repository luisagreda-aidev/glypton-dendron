//! Core mathematical operators (1–4) of the Formal Dendron («Dendrón Formal»):
//!
//! 1. Active sparse basal branches with discrete temporal cable delays `tau_{k,j}`
//!    (`u_k(t) = sum w_{k,j} x_j(t - tau_{k,j}) + b_k`), supporting exact band activation
//!    `dCaAP` `[theta_L, theta_H]` and supralinear `NMDA` (`AND`) activation.
//! 2. Shunting inhibition: divisive `1 / (1 + gamma * g_inh)` + unoverridable hard veto
//!    `(1 - v_k)` that forces branch (or somatic) output to exact `0.0` for arbitrarily
//!    large excitatory drive.
//! 3. Basal–Apical asymmetry (Larkum coincidence detection): apical context modulates
//!    active basal branches, while zero basal evidence implies exact `0.0` somatic potential
//!    for EVERY apical context vector (zero apical hallucination).
//! 4. Local 3-factor plasticity + eligibility traces + discrete Fusi–Abbott metaplasticity
//!    (`2^{-m_{k,j}}`, with exact freeze at `m >= M_MAX_FROZEN`).

/// Maximum discrete metaplasticity level: `m >= M_MAX_FROZEN` freezes the synapse completely (`0.0`).
pub const M_MAX_FROZEN: u8 = 12;

#[inline]
pub fn metaplasticity_scale(m: u8) -> f64 {
    if m >= M_MAX_FROZEN {
        0.0
    } else {
        2.0_f64.powi(-(m as i32))
    }
}

/// Sparse excitatory synapse with temporal cable delay and discrete metaplasticity state.
#[derive(Clone, Debug)]
pub struct Synapse {
    pub idx: usize,
    pub delay: usize,
    pub weight: f64,
    pub meta_level: u8,
    pub eligibility: f64,
}

impl Synapse {
    pub fn new(idx: usize, delay: usize, weight: f64) -> Self {
        Self {
            idx,
            delay,
            weight,
            meta_level: 0,
            eligibility: 0.0,
        }
    }

    #[inline]
    pub fn plasticity_factor(&self) -> f64 {
        metaplasticity_scale(self.meta_level)
    }

    #[inline]
    pub fn consolidate_step(&mut self, delta: u8) {
        self.meta_level = self.meta_level.saturating_add(delta).min(M_MAX_FROZEN);
    }

    #[inline]
    pub fn freeze(&mut self) {
        self.meta_level = M_MAX_FROZEN;
    }
}

/// Inhibitory synapse attached to a branch or soma (either divisive shunting or hard veto).
#[derive(Clone, Debug)]
pub struct InhSynapse {
    pub idx: usize,
    pub delay: usize,
    pub weight: f64,
    pub is_hard_veto: bool,
    pub veto_threshold: f64,
}

impl InhSynapse {
    pub fn divisive(idx: usize, delay: usize, weight: f64) -> Self {
        Self {
            idx,
            delay,
            weight: weight.max(0.0),
            is_hard_veto: false,
            veto_threshold: 0.0,
        }
    }

    pub fn hard_veto(idx: usize, delay: usize, veto_threshold: f64) -> Self {
        Self {
            idx,
            delay,
            weight: 1.0,
            is_hard_veto: true,
            veto_threshold,
        }
    }
}

/// Branch dendritic nonlinearity: non-monotonic `dCaAP` band `[theta_L, theta_H]` or monotonic `NMDA`.
#[derive(Clone, Debug, PartialEq)]
pub enum ActivationKind {
    /// Non-monotonic dendritic calcium action potential: strictly 0 outside `[theta_low, theta_high]`.
    DCaAP {
        theta_low: f64,
        theta_high: f64,
        graded: bool,
    },
    /// Monotonic supralinear NMDA plateau (`AND` gate): strictly 0 below `theta_low`.
    NMDA {
        theta_low: f64,
        gain: f64,
        graded: bool,
    },
}

impl ActivationKind {
    #[inline]
    pub fn eval(&self, u: f64) -> f64 {
        match *self {
            ActivationKind::DCaAP {
                theta_low,
                theta_high,
                graded,
            } => {
                if u < theta_low || u > theta_high {
                    0.0
                } else if !graded {
                    1.0
                } else {
                    let mid = 0.5 * (theta_low + theta_high);
                    let half = (0.5 * (theta_high - theta_low)).max(1e-9);
                    let r = ((u - mid) / half).clamp(-1.0, 1.0);
                    // Compact-support peak: 1.0 at center, 0.5 at band edges, strictly 0.0 outside.
                    1.0 - 0.5 * r * r
                }
            }
            ActivationKind::NMDA {
                theta_low,
                gain,
                graded,
            } => {
                if u < theta_low {
                    0.0
                } else if !graded {
                    1.0
                } else {
                    0.5 + 0.5 * (gain * (u - theta_low)).tanh()
                }
            }
        }
    }

    /// Local surrogate sensitivity around the active regime for 3-factor local plasticity (0 backprop).
    #[inline]
    pub fn local_sensitivity(&self, u: f64) -> f64 {
        match *self {
            ActivationKind::DCaAP {
                theta_low,
                theta_high,
                ..
            } => {
                let mid = 0.5 * (theta_low + theta_high);
                let half = (0.5 * (theta_high - theta_low)).max(1e-6);
                let dist = (u - mid).abs() / half;
                if dist <= 1.5 {
                    // Pulls `u` toward band center when positive error, pushes away when negative.
                    let sgn = if mid >= u { 1.0 } else { -1.0 };
                    let mag = (1.0 - dist / 1.5).max(0.1);
                    if (u - mid).abs() < 0.1 * half {
                        0.25
                    } else {
                        sgn * mag
                    }
                } else {
                    0.0
                }
            }
            ActivationKind::NMDA { theta_low, .. } => {
                let d = (u - theta_low).abs();
                if d <= 1.5 {
                    (1.0 - d / 1.5).max(0.1)
                } else if u > theta_low {
                    0.25
                } else {
                    0.0
                }
            }
        }
    }
}

/// Lossless weight encoding class used for exact MDL description length `L(b)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeightEncoding {
    /// All synapses share one quantized weight (e.g., +1.0 for XOR / Parity / AVISOS / A->B).
    Uniform,
    /// Each synapse stores a 1-bit sign (+/-1) multiplied by a single shared scale `c`.
    SignScaled,
    /// Independent continuous synaptic weights.
    General,
}

/// Active basal dendritic branch with sparse delayed synapses, shunting inhibition,
/// and apical context modulation weights.
#[derive(Clone, Debug)]
pub struct DendriticBranch {
    pub id: u64,
    pub synapses: Vec<Synapse>,
    pub bias: f64,
    pub activation: ActivationKind,
    pub inh_synapses: Vec<InhSynapse>,
    pub gamma_inh: f64,
    pub soma_weight: f64,
    /// Sparse apical tuft weights `(context_idx, weight)` for Larkum modulation.
    pub apical_weights: Vec<(usize, f64)>,
    pub apical_bias: f64,
    pub apical_gain: f64,
    /// Metadata for exact MDL description length calculation.
    pub weight_encoding: WeightEncoding,
    pub max_delay_horizon: usize,
    pub task_tag: Option<usize>,
    pub hits_confirmed: u64,
}

#[derive(Clone, Debug)]
pub struct BranchEval {
    pub u_basal: f64,
    pub phi_basal: f64,
    pub g_inh: f64,
    pub hard_veto: bool,
    pub h_effective: f64,
    pub g_apical: f64,
    pub contribution: f64,
}

impl DendriticBranch {
    pub fn new(
        id: u64,
        synapses: Vec<Synapse>,
        bias: f64,
        activation: ActivationKind,
        uniform_weights: bool,
        max_delay_horizon: usize,
    ) -> Self {
        Self::with_encoding(
            id,
            synapses,
            bias,
            activation,
            if uniform_weights {
                WeightEncoding::Uniform
            } else {
                WeightEncoding::General
            },
            max_delay_horizon,
        )
    }

    pub fn with_encoding(
        id: u64,
        synapses: Vec<Synapse>,
        bias: f64,
        activation: ActivationKind,
        weight_encoding: WeightEncoding,
        max_delay_horizon: usize,
    ) -> Self {
        Self {
            id,
            synapses,
            bias,
            activation,
            inh_synapses: Vec::new(),
            gamma_inh: 1.0,
            soma_weight: 1.0,
            apical_weights: Vec::new(),
            apical_bias: 0.0,
            apical_gain: 0.5,
            weight_encoding,
            max_delay_horizon,
            task_tag: None,
            hits_confirmed: 0,
        }
    }

    /// Number of tunable scalar parameters in this branch.
    pub fn param_count(&self) -> usize {
        let w_params = match self.weight_encoding {
            WeightEncoding::Uniform => 1,
            WeightEncoding::SignScaled | WeightEncoding::General => self.synapses.len(),
        };
        let act_params = match self.activation {
            ActivationKind::DCaAP { .. } => 2,
            ActivationKind::NMDA { .. } => 1,
        };
        w_params + act_params + self.inh_synapses.len() + self.apical_weights.len() + 1
    }

    /// Canonical structural signature to avoid sprouting duplicate branches.
    pub fn structural_signature(&self) -> Vec<(usize, usize, i32)> {
        let mut sig: Vec<(usize, usize, i32)> = self
            .synapses
            .iter()
            .map(|s| {
                let q = match self.weight_encoding {
                    WeightEncoding::SignScaled => {
                        if s.weight >= 0.0 { 1 } else { -1 }
                    }
                    _ => (s.weight * 20.0).round() as i32,
                };
                (s.idx, s.delay, q)
            })
            .collect();
        sig.sort_unstable();
        match self.activation {
            ActivationKind::DCaAP {
                theta_low,
                theta_high,
                ..
            } => {
                sig.push((usize::MAX, 1, (theta_low * 20.0).round() as i32));
                sig.push((usize::MAX, 2, (theta_high * 20.0).round() as i32));
            }
            ActivationKind::NMDA { theta_low, .. } => {
                sig.push((usize::MAX, 3, (theta_low * 20.0).round() as i32));
            }
        }
        sig
    }

    /// Read delayed input `x_j(t - tau)` from a sequence ending at frame index `t`.
    #[inline]
    pub fn read_delayed(seq: &[Vec<f64>], t: usize, idx: usize, delay: usize) -> f64 {
        if delay > t {
            return 0.0;
        }
        let frame = &seq[t - delay];
        if idx < frame.len() {
            frame[idx]
        } else {
            0.0
        }
    }

    /// Evaluates apical modulation gain `g_ap(c) >= 0`.
    #[inline]
    pub fn apical_modulation(&self, context: &[f64]) -> f64 {
        if self.apical_weights.is_empty() && self.apical_bias == 0.0 {
            return 1.0;
        }
        let mut a = self.apical_bias;
        for &(j, w) in &self.apical_weights {
            if j < context.len() {
                let cj = context[j];
                if cj.is_finite() {
                    a += w * cj;
                }
            }
        }
        // Bounded finite gain in [0, 1 + apical_gain]; monotonic in `a`.
        let g = 1.0 + self.apical_gain * a.tanh();
        if g.is_finite() && g > 0.0 {
            g
        } else {
            0.0
        }
    }

    /// Evaluates the branch at time index `t` of sequence `seq` with optional apical context
    /// and optional external shunting veto flag.
    pub fn eval_at(
        &self,
        seq: &[Vec<f64>],
        t: usize,
        context: &[f64],
        external_veto: bool,
    ) -> BranchEval {
        let mut u = self.bias;
        for syn in &self.synapses {
            let x_val = Self::read_delayed(seq, t, syn.idx, syn.delay);
            u += syn.weight * x_val;
        }
        let phi = self.activation.eval(u);

        let mut g_inh = 0.0;
        let mut hard_veto = external_veto;
        for inh in &self.inh_synapses {
            let x_val = Self::read_delayed(seq, t, inh.idx, inh.delay);
            if inh.is_hard_veto {
                if inh.weight * x_val >= inh.veto_threshold {
                    hard_veto = true;
                }
            } else if x_val > 0.0 {
                g_inh += inh.weight * x_val;
            }
        }

        // Operator 2: Exact shunting veto (unoverridable) + divisive shunting.
        let h_effective = if hard_veto || phi == 0.0 {
            0.0
        } else {
            phi / (1.0 + self.gamma_inh.max(0.0) * g_inh.max(0.0))
        };

        let g_apical = self.apical_modulation(context);

        // Operator 3: Strict Larkum Basal-Apical asymmetry (0 basal => strictly 0 contribution).
        let contribution = if h_effective == 0.0 {
            0.0
        } else {
            self.soma_weight * h_effective * g_apical
        };

        BranchEval {
            u_basal: u,
            phi_basal: phi,
            g_inh,
            hard_veto,
            h_effective,
            g_apical,
            contribution,
        }
    }

    /// Evaluates the branch on a static input vector `x` (equivalent to `T=1, t=0`).
    pub fn eval_static(&self, x: &[f64], context: &[f64], external_veto: bool) -> BranchEval {
        let mut u = self.bias;
        for syn in &self.synapses {
            if syn.delay == 0 && syn.idx < x.len() {
                u += syn.weight * x[syn.idx];
            }
        }
        let phi = self.activation.eval(u);

        let mut g_inh = 0.0;
        let mut hard_veto = external_veto;
        for inh in &self.inh_synapses {
            if inh.delay == 0 && inh.idx < x.len() {
                let x_val = x[inh.idx];
                if inh.is_hard_veto {
                    if inh.weight * x_val >= inh.veto_threshold {
                        hard_veto = true;
                    }
                } else if x_val > 0.0 {
                    g_inh += inh.weight * x_val;
                }
            }
        }

        let h_effective = if hard_veto || phi == 0.0 {
            0.0
        } else {
            phi / (1.0 + self.gamma_inh.max(0.0) * g_inh.max(0.0))
        };

        let g_apical = self.apical_modulation(context);
        let contribution = if h_effective == 0.0 {
            0.0
        } else {
            self.soma_weight * h_effective * g_apical
        };

        BranchEval {
            u_basal: u,
            phi_basal: phi,
            g_inh,
            hard_veto,
            h_effective,
            g_apical,
            contribution,
        }
    }

    /// Operator 4: Local 3-factor synaptic plasticity with eligibility traces and discrete
    /// Fusi–Abbott metaplasticity (`2^{-m_{k,j}}`). Completely local: 0 backpropagation!
    pub fn apply_three_factor_update(
        &mut self,
        seq: &[Vec<f64>],
        t: usize,
        delta_3rd_factor: f64,
        lr: f64,
        lambda_elig: f64,
    ) {
        let mut u = self.bias;
        for syn in &self.synapses {
            u += syn.weight * Self::read_delayed(seq, t, syn.idx, syn.delay);
        }
        let post_sens = self.activation.local_sensitivity(u);

        for syn in &mut self.synapses {
            let pre = Self::read_delayed(seq, t, syn.idx, syn.delay);
            syn.eligibility = lambda_elig * syn.eligibility + pre * post_sens;
            let meta_scale = syn.plasticity_factor();
            if meta_scale > 0.0 {
                syn.weight += lr * meta_scale * delta_3rd_factor * syn.eligibility;
            }
        }
    }

    /// Freeze all synapses of this branch (`m = M_MAX_FROZEN`, learning rate = `0.0`).
    pub fn freeze_all(&mut self) {
        for syn in &mut self.synapses {
            syn.freeze();
        }
    }

    /// Increment discrete metaplasticity level of all synapses by `delta`.
    pub fn consolidate_metaplasticity(&mut self, delta: u8) {
        for syn in &mut self.synapses {
            syn.consolidate_step(delta);
        }
    }

    pub fn mean_metaplasticity(&self) -> f64 {
        if self.synapses.is_empty() {
            return 0.0;
        }
        let sum: f64 = self.synapses.iter().map(|s| s.meta_level as f64).sum();
        sum / (self.synapses.len() as f64)
    }
}

/// Evaluates somatic integration across branches with strict Larkum basal–apical asymmetry
/// and somatic shunting veto.
#[derive(Clone, Debug)]
pub struct SomaEval {
    pub potential: f64,
    pub any_basal_active: bool,
    pub active_branches: usize,
    pub soma_vetoed: bool,
    pub max_branch_h: f64,
}

pub fn evaluate_soma(
    branches: &[DendriticBranch],
    seq: &[Vec<f64>],
    t: usize,
    context: &[f64],
    soma_inh: &[InhSynapse],
    gamma_soma: f64,
    external_soma_veto: bool,
) -> SomaEval {
    let mut sum_contrib = 0.0;
    let mut any_basal_active = false;
    let mut active_branches = 0usize;
    let mut max_branch_h = 0.0_f64;

    for b in branches {
        let ev = b.eval_at(seq, t, context, false);
        if ev.h_effective > 0.0 {
            any_basal_active = true;
            active_branches += 1;
            if ev.h_effective > max_branch_h {
                max_branch_h = ev.h_effective;
            }
            sum_contrib += ev.contribution;
        }
    }

    let mut g_inh_soma = 0.0;
    let mut soma_vetoed = external_soma_veto;
    for inh in soma_inh {
        let x_val = DendriticBranch::read_delayed(seq, t, inh.idx, inh.delay);
        if inh.is_hard_veto {
            if inh.weight * x_val >= inh.veto_threshold {
                soma_vetoed = true;
            }
        } else if x_val > 0.0 {
            g_inh_soma += inh.weight * x_val;
        }
    }

    // Strict zero-hallucination & unoverridable shunting invariant:
    let potential = if !any_basal_active || soma_vetoed {
        0.0
    } else {
        sum_contrib / (1.0 + gamma_soma.max(0.0) * g_inh_soma.max(0.0))
    };

    SomaEval {
        potential,
        any_basal_active,
        active_branches,
        soma_vetoed,
        max_branch_h,
    }
}

/// Evaluates somatic integration on a static vector `x` (fast O(sum |S_k|) path).
pub fn evaluate_soma_static(
    branches: &[DendriticBranch],
    x: &[f64],
    context: &[f64],
    soma_inh: &[InhSynapse],
    gamma_soma: f64,
    external_soma_veto: bool,
) -> SomaEval {
    let mut sum_contrib = 0.0;
    let mut any_basal_active = false;
    let mut active_branches = 0usize;
    let mut max_branch_h = 0.0_f64;

    for b in branches {
        let ev = b.eval_static(x, context, false);
        if ev.h_effective > 0.0 {
            any_basal_active = true;
            active_branches += 1;
            if ev.h_effective > max_branch_h {
                max_branch_h = ev.h_effective;
            }
            sum_contrib += ev.contribution;
        }
    }

    let mut g_inh_soma = 0.0;
    let mut soma_vetoed = external_soma_veto;
    for inh in soma_inh {
        if inh.delay == 0 && inh.idx < x.len() {
            let x_val = x[inh.idx];
            if inh.is_hard_veto {
                if inh.weight * x_val >= inh.veto_threshold {
                    soma_vetoed = true;
                }
            } else if x_val > 0.0 {
                g_inh_soma += inh.weight * x_val;
            }
        }
    }

    let potential = if !any_basal_active || soma_vetoed {
        0.0
    } else {
        sum_contrib / (1.0 + gamma_soma.max(0.0) * g_inh_soma.max(0.0))
    };

    SomaEval {
        potential,
        any_basal_active,
        active_branches,
        soma_vetoed,
        max_branch_h,
    }
}

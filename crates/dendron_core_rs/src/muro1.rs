//! Wall 1 («Muro 1»): Constructive sprouting in quarantine («espinas lábiles»)
//! guarded by the 3 mandatory anti-noise filters:
//!
//! (a) Sequential anytime-valid mixture `e-process` (Ville's inequality) strictly evaluated
//!     on out-of-creation distinct examples, with exact convergent alpha-spending over all
//!     candidates (`sum_{n=1}^inf alpha_n = alpha`).
//! (b) Prequential MDL (Krichevsky–Trofimov code length vs explicit combinatorial bit cost `L(b)`)
//!     + exact Seeger–Maurer kl-PAC-Bayes upper error bound.
//! (c) Thymic negative selection against verified `Observado` / `PL05` records + metabolic
//!     ATP cap (`K_labiles <= K_max`).

use std::collections::HashSet;

use crate::operators::{ActivationKind, DendriticBranch, InhSynapse, WeightEncoding};

/// Configuration for Wall 1 anti-noise quarantine filters.
#[derive(Clone, Debug)]
pub struct Muro1Config {
    /// Master switch: `false` runs the unfiltered ablation («Dendrón SIN filtros»).
    pub enabled: bool,
    /// Family-wise Type-I error budget `alpha` for Ville's inequality across ALL sprouted spines.
    pub alpha: f64,
    /// Number of initial candidate slots sharing half of `alpha` uniformly (`B` in alpha-spending).
    pub alpha_spending_block: usize,
    /// Confidence parameter `delta` for the Seeger–Maurer kl-PAC-Bayes bound.
    pub pac_bayes_delta: f64,
    /// Metabolic ATP cap: maximum simultaneous labile spines in quarantine (`K_labiles <= K_max`).
    pub k_max_labiles: usize,
    /// Maximum out-of-creation activations before an unconsolidated spine exhausts ATP.
    pub max_evals_atp: usize,
    /// Maximum global ticks a spine can stay idle in quarantine without firing.
    pub max_idle_ticks: usize,
    /// Minimum post-creation activations before checking promotion.
    pub min_evals: usize,
    /// Enable filter (a) e-process.
    pub use_eprocess: bool,
    /// Enable filter (b) prequential MDL + kl-PAC-Bayes.
    pub use_mdl_pacbayes: bool,
    /// Enable filter (c) Thymic negative selection.
    pub use_thymic: bool,
    /// Null hypothesis success probability floor (default 0.5 for balanced binary).
    pub null_p0: f64,
}

impl Default for Muro1Config {
    fn default() -> Self {
        Self {
            enabled: true,
            alpha: 0.02,
            alpha_spending_block: 32,
            pac_bayes_delta: 0.05,
            k_max_labiles: 32,
            max_evals_atp: 400,
            max_idle_ticks: 1200,
            min_evals: 6,
            use_eprocess: true,
            use_mdl_pacbayes: true,
            use_thymic: true,
            null_p0: 0.5,
        }
    }
}

impl Muro1Config {
    pub fn unfiltered_ablation() -> Self {
        Self {
            enabled: false,
            use_eprocess: false,
            use_mdl_pacbayes: false,
            use_thymic: false,
            k_max_labiles: 4096,
            ..Self::default()
        }
    }
}

/// Convergent exact alpha-spending budget for the `birth_id`-th (1-indexed) candidate spine:
/// `sum_{n=1..inf} alpha_n = alpha`.
pub fn alpha_for_candidate(alpha: f64, block: usize, birth_id: u64) -> f64 {
    let b = block.max(1) as u64;
    let n = birth_id.max(1);
    if n <= b {
        alpha / (2.0 * (b as f64))
    } else {
        let k = (n - b) as f64;
        alpha / (2.0 * k * (k + 1.0))
    }
}

/// Exact natural log-gamma via Lanczos approximation (accurate to ~1e-14, 0 external deps).
pub fn ln_gamma(z: f64) -> f64 {
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if z < 0.5 {
        let pi = std::f64::consts::PI;
        return pi.ln() - (pi * z).sin().abs().ln() - ln_gamma(1.0 - z);
    }
    let zm1 = z - 1.0;
    let mut x = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        x += c / (zm1 + i as f64);
    }
    let t = zm1 + 7.5;
    0.5 * (2.0 * std::f64::consts::PI).ln() + (zm1 + 0.5) * t.ln() - t + x.ln()
}

/// Exact `log2(choose(n, k))` in bits.
pub fn log2_binomial(n: usize, k: usize) -> f64 {
    if k == 0 || k >= n {
        return 0.0;
    }
    let nf = n as f64;
    let kf = k as f64;
    let ln_c = ln_gamma(nf + 1.0) - ln_gamma(kf + 1.0) - ln_gamma(nf - kf + 1.0);
    (ln_c / std::f64::consts::LN_2).max(0.0)
}

/// Explicit combinatorial MDL description length `L(b)` in bits for a branch in dimension `d_in`.
/// Strictly positive (`> 0.0`) for every valid branch.
pub fn branch_description_bits(branch: &DendriticBranch, d_in: usize) -> f64 {
    let s = branch.synapses.len().max(1);
    let d = d_in.max(s);
    // Count of synapses: log2(s + 1)
    let len_bits = ((s + 1) as f64).log2();
    // Subset selection from `d` input features: log2(C(d, s))
    let subset_bits = log2_binomial(d, s);
    // Temporal delays: 1 bit flag + s * log2(T_max + 1) if delays are used
    let has_delay = branch.synapses.iter().any(|syn| syn.delay > 0);
    let delay_bits = 1.0
        + if has_delay && branch.max_delay_horizon > 0 {
            (s as f64) * ((branch.max_delay_horizon + 1) as f64).log2()
        } else {
            0.0
        };
    // Weights: 2-bit encoding mode flag + lossless payload
    let weight_bits = 2.0
        + match branch.weight_encoding {
            WeightEncoding::Uniform => 2.0,
            WeightEncoding::SignScaled => 3.0 + (s as f64), // 3 bits shared scale + 1 bit sign/synapse
            WeightEncoding::General => 3.0 * (s as f64),
        };
    // Activation mode + thresholds: 1 bit mode + 3 bits per threshold
    let act_bits = match branch.activation {
        ActivationKind::DCaAP { .. } => 1.0 + 6.0,
        ActivationKind::NMDA { .. } => 1.0 + 3.0,
    };
    len_bits + subset_bits + delay_bits + weight_bits + act_bits
}

/// Description length in bits for a candidate shunting veto synapse.
pub fn veto_description_bits(d_in: usize, max_delay_horizon: usize) -> f64 {
    let d = d_in.max(1) as f64;
    let delay_bits = if max_delay_horizon > 0 {
        ((max_delay_horizon + 1) as f64).log2()
    } else {
        0.0
    };
    d.log2() + delay_bits + 4.0
}

/// Binary KL divergence `kl(p || q)` in nats.
pub fn binary_kl_nats(p: f64, q: f64) -> f64 {
    let pc = p.clamp(0.0, 1.0);
    let qc = q.clamp(1e-15, 1.0 - 1e-15);
    let mut kl = 0.0;
    if pc > 0.0 {
        kl += pc * (pc / qc).ln();
    }
    if pc < 1.0 {
        kl += (1.0 - pc) * ((1.0 - pc) / (1.0 - qc)).ln();
    }
    kl.max(0.0)
}

/// Exact Seeger–Maurer kl-PAC-Bayes upper bound on true error rate `R` given empirical error
/// `r_hat`, sample count `m`, complexity `l_bits`, and confidence `delta`:
/// returns `R_upper in [r_hat, 1.0]` such that `kl(r_hat || R_upper) = (l_bits * ln2 + ln(2*sqrt(m)/delta)) / m`.
pub fn pac_bayes_upper_error(r_hat: f64, m: usize, l_bits: f64, delta: f64) -> f64 {
    if m == 0 {
        return 1.0;
    }
    let mf = m as f64;
    let rhs = (l_bits * std::f64::consts::LN_2 + (2.0 * mf.sqrt() / delta.max(1e-12)).ln()) / mf;
    let r_hat = r_hat.clamp(0.0, 1.0);
    if r_hat >= 1.0 - 1e-12 {
        return 1.0;
    }
    let mut lo = r_hat;
    let mut hi = 1.0 - 1e-12;
    if binary_kl_nats(r_hat, hi) <= rhs {
        return 1.0;
    }
    for _ in 0..48 {
        let mid = 0.5 * (lo + hi);
        if binary_kl_nats(r_hat, mid) <= rhs {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    hi
}

/// Anytime-valid mixture e-process (Ville's inequality) for testing `H_0: p <= p_0` vs `H_1: p > p_0`.
/// Mixture of 4 exact likelihood-ratio supermartingales at adaptive alternatives `q_i > p_0`.
#[derive(Clone, Debug)]
pub struct MixtureEProcess {
    pub p0: f64,
    log_components: [f64; 4],
    pub n_evals: usize,
    pub n_successes: usize,
    /// Prequential Krichevsky–Trofimov codelength in bits (`sum -log2(p_hat_t)`).
    pub preq_code_bits: f64,
    /// Null baseline codelength in bits.
    pub base_code_bits: f64,
    pub max_log_e: f64,
}

const MIXTURE_DELTAS: [f64; 4] = [0.20, 0.40, 0.64, 0.88];

impl MixtureEProcess {
    pub fn new(p0: f64) -> Self {
        Self {
            p0: p0.clamp(0.05, 0.95),
            log_components: [0.0; 4],
            n_evals: 0,
            n_successes: 0,
            preq_code_bits: 0.0,
            base_code_bits: 0.0,
            max_log_e: 0.0,
        }
    }

    /// Observe ONE out-of-creation outcome `success` (strictly prequential!).
    pub fn update(&mut self, success: bool) {
        // 1. Prequential KT predictive probability BEFORE updating counts
        let p_kt = ((self.n_successes as f64) + 0.5) / ((self.n_evals as f64) + 1.0);
        let prob_preq = if success { p_kt } else { 1.0 - p_kt };
        self.preq_code_bits += -prob_preq.max(1e-15).log2();

        let prob_base = if success { self.p0 } else { 1.0 - self.p0 };
        self.base_code_bits += -prob_base.max(1e-15).log2();

        // 2. Exact mixture supermartingale update
        for (slot, &delta) in self.log_components.iter_mut().zip(MIXTURE_DELTAS.iter()) {
            let q = (self.p0 + delta * (1.0 - self.p0)).clamp(self.p0 + 1e-4, 0.995);
            let factor = if success {
                q / self.p0
            } else {
                (1.0 - q) / (1.0 - self.p0)
            };
            *slot += factor.max(1e-300).ln();
        }

        self.n_evals += 1;
        if success {
            self.n_successes += 1;
        }
        let le = self.log_e_value();
        if le > self.max_log_e {
            self.max_log_e = le;
        }
    }

    /// Current `ln(E_t)` computed stably via log-sum-exp.
    pub fn log_e_value(&self) -> f64 {
        let m = self
            .log_components
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        let sum: f64 = self.log_components.iter().map(|&v| (v - m).exp()).sum();
        m + sum.ln() - (MIXTURE_DELTAS.len() as f64).ln()
    }

    /// Current e-value `E_t` (capped cleanly to avoid inf).
    pub fn e_value(&self) -> f64 {
        self.log_e_value().min(700.0).exp()
    }

    /// Prequential empirical compression gain in bits (before subtracting `L(b)`).
    pub fn empirical_gain_bits(&self) -> f64 {
        self.base_code_bits - self.preq_code_bits
    }

    /// Net MDL balance in bits: `(L_base - L_preq) - L(b)`.
    pub fn net_mdl_bits(&self, branch_cost_bits: f64) -> f64 {
        self.empirical_gain_bits() - branch_cost_bits
    }

    pub fn empirical_error(&self) -> f64 {
        if self.n_evals == 0 {
            1.0
        } else {
            1.0 - (self.n_successes as f64) / (self.n_evals as f64)
        }
    }
}

/// Verified `Observado` / `PL05` memory record used by Thymic negative selection (Filter c).
#[derive(Clone, Debug)]
pub struct VerifiedRecord {
    pub seq: Vec<Vec<f64>>,
    pub context: Vec<f64>,
    pub expected_fire: bool,
    pub is_pl05_veto: bool,
}

/// Kind of labile candidate residing in quarantine.
#[derive(Clone, Debug)]
pub enum LabileCandidate {
    ExcitatoryBranch(DendriticBranch),
    ShuntingVeto {
        target_branch_id: Option<u64>,
        synapse: InhSynapse,
    },
}

/// A labile spine in quarantine awaiting promotion through Wall 1 filters.
#[derive(Clone, Debug)]
pub struct LabileSpine {
    pub birth_id: u64,
    pub creator_sample_id: u64,
    pub born_tick: u64,
    pub last_active_tick: u64,
    pub candidate: LabileCandidate,
    pub description_bits: f64,
    pub eproc: MixtureEProcess,
    /// Distinct sample IDs already counted in `eproc` (prevents multi-epoch double counting!).
    pub seen_sample_ids: HashSet<u64>,
    pub signature: Vec<(usize, usize, i32)>,
}

/// Counters tracking Wall 1 activity for diagnostics and audit transparency.
#[derive(Clone, Debug, Default)]
pub struct Muro1Stats {
    pub total_sprouted: u64,
    pub total_consolidated: u64,
    pub rejected_eprocess: u64,
    pub rejected_mdl_pacbayes: u64,
    pub rejected_thymic: u64,
    pub pruned_atp: u64,
    pub rejected_duplicate: u64,
    pub max_labiles_observed: usize,
}

/// Result of checking a labile spine against Filters (a) and (b).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FilterVerdict {
    Pending,
    ReadyForThymic,
    Apoptosis,
}

impl LabileSpine {
    pub fn check_statistical_filters(&self, cfg: &Muro1Config, current_tick: u64) -> FilterVerdict {
        if !cfg.enabled {
            return FilterVerdict::ReadyForThymic;
        }
        // Check ATP exhaustion, stagnation (too rare/specific), or negative evidence apoptosis
        if self.eproc.n_evals >= cfg.max_evals_atp {
            return FilterVerdict::Apoptosis;
        }
        let age = current_tick.saturating_sub(self.born_tick);
        let idle = current_tick.saturating_sub(self.last_active_tick);
        if idle >= cfg.max_idle_ticks as u64 {
            return FilterVerdict::Apoptosis;
        }
        // Hyper-specific memorizing spines that barely ever fire free their ATP slot
        if age >= 90 && self.eproc.n_evals < 3 {
            return FilterVerdict::Apoptosis;
        }
        if self.eproc.n_evals >= 10 && self.eproc.log_e_value() < -2.0 {
            return FilterVerdict::Apoptosis;
        }
        if self.eproc.n_evals < cfg.min_evals {
            return FilterVerdict::Pending;
        }

        // Filter (a): Anytime-valid e-process (Ville's inequality with exact alpha-spending)
        if cfg.use_eprocess {
            let alpha_n = alpha_for_candidate(cfg.alpha, cfg.alpha_spending_block, self.birth_id);
            let log_thresh = (1.0 / alpha_n).ln();
            if self.eproc.log_e_value() < log_thresh {
                return FilterVerdict::Pending;
            }
        }

        // Filter (b): Prequential MDL + Seeger–Maurer kl-PAC-Bayes
        if cfg.use_mdl_pacbayes {
            let net_mdl = self.eproc.net_mdl_bits(self.description_bits);
            if net_mdl <= 0.0 {
                return FilterVerdict::Pending;
            }
            let r_upper = pac_bayes_upper_error(
                self.eproc.empirical_error(),
                self.eproc.n_evals,
                self.description_bits,
                cfg.pac_bayes_delta,
            );
            if r_upper >= 1.0 - self.eproc.p0 {
                return FilterVerdict::Pending;
            }
        }

        FilterVerdict::ReadyForThymic
    }
}

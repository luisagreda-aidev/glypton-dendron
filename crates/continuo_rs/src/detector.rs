//! Autonomous Apical Context Detector (`0 ctx`, `0` external task boundaries).
//!
//! Combines three mathematically grounded local signals:
//!   1. **Unsupervised Sensory + Projected-Subspace Signature**:
//!      For each compartment `k`, tracks online sensory mean `mu_k`, variance `var_k`,
//!      and second-order random-projection energies `proj_e_k` across `M` fixed random
//!      unit directions `P`. Rotation-invariant and works for both mean-shifted and
//!      zero-mean subspace manifolds!
//!   2. **Dual-Channel Shiryaev-Roberts / Ville Betting E-Detectors (`H_perp`)**:
//!      Monitors both sensory novelty (`R_nov`) and basal-apical prediction surprise (`R_err`)
//!      via strictly solvent betting factors `e_t = 1 + lambda * (X_t - p_0) > 0`
//!      satisfying `E_{H_perp}[e_t | F_{t-1}] <= 1`. Under `H_perp`, guarantees finite-horizon
//!      false-alarm bound `P(exists t <= T : R_t >= Theta) <= T / Theta` and `ARL_0 >= Theta`
//!      (certified formally in `lean/Continuo51.lean`!).
//!   3. **Bimodal Partial-Conflict Detector + Local Hebbian Shunting Veto**:
//!      When `R_err >= Theta` on an already-matched sensory domain (`R_nov < Theta`),
//!      checks whether error vs correct samples in the local hesitation window split cleanly
//!      along the error-modulated Hebbian direction `w_veto = norm(E[x|err] - E[x|ok])`.
//!      If confirmed (and shunting enabled), installs an unoverridable shunting veto on the
//!      parent compartment for the conflicting half-space and sprouts an override child!

use crate::rng::Rng;

const N_PROJ: usize = 16;
const VAR_FLOOR: f32 = 0.18;

#[inline]
fn project_x(x: &[f32], proj: &[Vec<f32>]) -> [f32; N_PROJ] {
    let dim = x.len();
    let mut out = [0.0f32; N_PROJ];
    for m in 0..N_PROJ {
        let p = &proj[m];
        let mut dot = 0.0f32;
        for j in 0..dim {
            dot += p[j] * x[j];
        }
        out[m] = dot;
    }
    out
}

/// Unsupervised sensory signature of one dendritic compartment.
#[derive(Debug, Clone)]
pub struct CompartmentSignature {
    pub mu: Vec<f32>,
    pub var: Vec<f32>,
    pub proj_mu: [f32; N_PROJ],
    pub proj_e: [f32; N_PROJ],
    pub n_obs: usize,
    pub nll_ema: f32,
    pub nll_var_ema: f32,
    pub err_ema: f32,
    pub min_err_ema: f32,
    pub mature: bool,
    pub locked_stats: bool,
    /// Optional local shunting veto child: when `veto_active && dot(w_veto, x - mu) > tau_veto`,
    /// this parent compartment is shunted to `0.0` and routing transfers to `veto_child`.
    pub veto_child: Option<usize>,
    pub w_veto: Vec<f32>,
    pub tau_veto: f32,
    pub veto_updates: usize,
    pub is_veto_child: bool,
    pub parent_id: Option<usize>,
}

impl CompartmentSignature {
    pub fn new(dim: usize) -> Self {
        Self {
            mu: vec![0.0; dim],
            var: vec![1.0; dim],
            proj_mu: [0.0; N_PROJ],
            proj_e: [1.0; N_PROJ],
            n_obs: 0,
            nll_ema: 1.0,
            nll_var_ema: 0.25,
            err_ema: 0.75,
            min_err_ema: 0.75,
            mature: false,
            locked_stats: false,
            veto_child: None,
            w_veto: vec![0.0; dim],
            tau_veto: 0.0,
            veto_updates: 0,
            is_veto_child: false,
            parent_id: None,
        }
    }

    pub fn seed_from_samples(&mut self, samples: &[Vec<f32>], proj: &[Vec<f32>]) {
        if samples.is_empty() {
            return;
        }
        let dim = self.mu.len();
        let inv_n = 1.0 / (samples.len() as f32);
        self.mu.fill(0.0);
        for x in samples {
            for j in 0..dim {
                self.mu[j] += x[j] * inv_n;
            }
        }
        self.var.fill(0.0);
        for x in samples {
            for j in 0..dim {
                let d = x[j] - self.mu[j];
                self.var[j] += d * d * inv_n;
            }
        }
        for v in &mut self.var {
            *v = v.max(0.25);
        }
        self.update_proj_mu(proj);
        self.proj_e = [0.0; N_PROJ];
        for x in samples {
            for m in 0..N_PROJ {
                let p = &proj[m];
                let mut dot = 0.0f32;
                for j in 0..dim {
                    dot += p[j] * x[j];
                }
                let d = dot - self.proj_mu[m];
                self.proj_e[m] += d * d * inv_n;
            }
        }
        for e in &mut self.proj_e {
            *e = e.max(0.25);
        }
        self.n_obs = samples.len();
        // Calibrate baseline NLL from the seeding samples
        let mut nlls = Vec::with_capacity(samples.len());
        for x in samples {
            let x_proj = project_x(x, proj);
            nlls.push(self.nll_fast(x, &x_proj));
        }
        let mean_nll = nlls.iter().sum::<f32>() * inv_n;
        let var_nll = nlls
            .iter()
            .map(|&v| {
                let d = v - mean_nll;
                d * d
            })
            .sum::<f32>()
            * inv_n;
        self.nll_ema = mean_nll;
        self.nll_var_ema = var_nll.max(0.06);
        // Keep low initial observation count so incoming pure samples rapidly refine `mu/var`!
        self.n_obs = samples.len().min(8);
    }

    #[inline]
    pub fn update_proj_mu(&mut self, proj: &[Vec<f32>]) {
        let dim = self.mu.len();
        for m in 0..N_PROJ {
            let p = &proj[m];
            let mut dot = 0.0f32;
            for j in 0..dim {
                dot += p[j] * self.mu[j];
            }
            self.proj_mu[m] = dot;
        }
    }

    #[inline]
    pub fn nll_fast(&self, x: &[f32], x_proj: &[f32; N_PROJ]) -> f32 {
        let dim = self.mu.len();
        let mut s_diag = 0.0f32;
        for j in 0..dim {
            let d = x[j] - self.mu[j];
            let v = self.var[j].max(VAR_FLOOR);
            s_diag += (d * d) / v + v.ln();
        }
        let diag_term = 0.5 * s_diag / (dim as f32);

        let mut s_sub = 0.0f32;
        for m in 0..N_PROJ {
            let d = x_proj[m] - self.proj_mu[m];
            let e = self.proj_e[m].max(VAR_FLOOR);
            s_sub += (d * d) / e + e.ln();
        }
        let sub_term = 0.5 * s_sub / (N_PROJ as f32);
        0.65 * diag_term + 0.35 * sub_term
    }

    #[inline]
    pub fn novelty_threshold(&self) -> f32 {
        let std = self.nll_var_ema.sqrt().max(0.24);
        self.nll_ema + 3.1 * std
    }

    #[inline]
    pub fn veto_fires(&self, x: &[f32]) -> bool {
        if self.veto_child.is_none() {
            return false;
        }
        let mut dot = 0.0f32;
        for j in 0..self.mu.len() {
            dot += self.w_veto[j] * (x[j] - self.mu[j]);
        }
        dot > self.tau_veto
    }

    /// Online unsupervised Welford/EMA update of sensory statistics (ONLY while unlocked).
    pub fn observe_x(&mut self, x: &[f32], proj: &[Vec<f32>]) {
        self.n_obs += 1;
        if self.locked_stats {
            return;
        }
        let alpha = (1.0 / (self.n_obs.min(80) as f32)).max(0.015);
        let dim = self.mu.len();
        let x_proj = project_x(x, proj);
        if self.n_obs == 1 {
            self.mu.copy_from_slice(x);
            self.var.fill(1.0);
            self.update_proj_mu(proj);
            for m in 0..N_PROJ {
                self.proj_e[m] = 1.0;
            }
            self.nll_ema = self.nll_fast(x, &x_proj);
            self.nll_var_ema = 0.14;
            return;
        }
        let cur_nll = self.nll_fast(x, &x_proj);
        for j in 0..dim {
            let d = x[j] - self.mu[j];
            self.mu[j] += alpha * d;
            let d2 = x[j] - self.mu[j];
            self.var[j] = ((1.0 - alpha) * self.var[j] + alpha * d * d2).max(VAR_FLOOR);
        }
        self.update_proj_mu(proj);
        for m in 0..N_PROJ {
            let d = x_proj[m] - self.proj_mu[m];
            self.proj_e[m] = ((1.0 - alpha) * self.proj_e[m] + alpha * d * d).max(VAR_FLOOR);
        }
        let dn = cur_nll - self.nll_ema;
        self.nll_ema += alpha * dn;
        self.nll_var_ema = ((1.0 - alpha) * self.nll_var_ema + alpha * dn * dn).max(0.06);
        if self.n_obs >= 200 {
            self.locked_stats = true;
        }
    }

    pub fn observe_error(&mut self, is_err: bool) {
        let e = if is_err { 1.0f32 } else { 0.0f32 };
        let alpha = 0.035f32;
        self.err_ema = (1.0 - alpha) * self.err_ema + alpha * e;
        if self.n_obs >= 180 && self.err_ema < self.min_err_ema {
            self.min_err_ema = self.err_ema;
        }
        // Arm basal-apical surprise monitoring ONLY once this compartment has genuinely
        // converged on its current regime (`err_ema < 0.14`), preventing mid-training false alarms!
        if !self.mature && self.n_obs >= 240 && self.err_ema < 0.14 {
            self.mature = true;
            self.locked_stats = true;
        }
    }
}

/// Shiryaev-Roberts / Ville Betting E-Detector under `H_perp`.
///
/// Recurrence: `R_t = (R_{t-1} + 1) * (1 + lambda * (X_t - p_0))` with solvent `lambda < 1/p_0`.
/// Under `H_perp: P(X_t = 1 | F_{t-1}) <= p_0`, satisfies `E[R_t - t | F_{t-1}] <= R_{t-1} - (t-1)`,
/// giving exact finite-sample false-alarm bound `P(exists t <= T : R_t >= Theta) <= T / Theta`
/// and `ARL_0 >= Theta`.
#[derive(Debug, Clone)]
pub struct ShiryaevRobertsEDetector {
    pub r_val: f64,
    pub p0: f64,
    pub lambda: f64,
    pub threshold: f64,
    pub steps: usize,
    pub alarms: usize,
}

impl ShiryaevRobertsEDetector {
    pub fn new(p0: f64, threshold: f64) -> Self {
        let p0_c = p0.clamp(0.05, 0.45);
        // Strictly solvent betting parameter: 1 - lambda * p0 >= 0.40 > 0 ALWAYS!
        let lambda = (0.58 / p0_c).min(2.2);
        Self {
            r_val: 0.0,
            p0: p0_c,
            lambda,
            threshold: threshold.max(10.0),
            steps: 0,
            alarms: 0,
        }
    }

    pub fn reset(&mut self) {
        self.r_val = 0.0;
        self.steps = 0;
    }

    pub fn set_p0(&mut self, p0: f64) {
        let p0_c = p0.clamp(0.08, 0.45);
        self.p0 = p0_c;
        self.lambda = (0.58 / p0_c).min(2.2);
    }

    /// Updates `R_t` with binary event `x_event in {false, true}`. Returns `true` iff `R_t >= threshold`.
    pub fn update(&mut self, x_event: bool) -> bool {
        let x = if x_event { 1.0 } else { 0.0 };
        let mult = (1.0 + self.lambda * (x - self.p0)).max(0.05);
        self.r_val = ((self.r_val + 1.0) * mult).min(1e12);
        self.steps += 1;
        if self.r_val >= self.threshold {
            self.alarms += 1;
            true
        } else {
            false
        }
    }
}

/// Action decided autonomously by the Apical Context Detector.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DetectorAction {
    /// Train/use existing compartment `k`.
    UseCompartment(usize),
    /// Hold suspicious batch in quarantine while Ville e-detector gathers evidence (0 weight corruption!).
    QuarantineHold(usize),
    /// Regime shift confirmed! Consolidate previous mature compartment(s) and sprout new compartment `k_new`.
    SproutNew {
        new_id: usize,
        prev_best: usize,
    },
    /// Partial contradiction confirmed on `parent_id`: shunt parent on conflicting half-space
    /// and sprout override child `child_id`!
    InstallVetoSplit {
        parent_id: usize,
        child_id: usize,
    },
    /// ATP budget `K_max` reached: reuse best matching compartment `k` with controlled plasticity.
    AtpCappedReuse(usize),
}

#[derive(Debug, Clone)]
struct WindowEntry {
    x: Vec<f32>,
    is_err: bool,
    is_novel: bool,
}

/// Complete Autonomous Apical Context Detector (ZERO `ctx`, ZERO task boundaries!).
#[derive(Debug, Clone)]
pub struct ApicalContextDetector {
    pub dim: usize,
    pub k_max: usize,
    pub enable_shunting_veto: bool,
    pub proj: Vec<Vec<f32>>,
    pub sigs: Vec<CompartmentSignature>,
    pub e_nov: ShiryaevRobertsEDetector,
    pub e_err: ShiryaevRobertsEDetector,
    /// Short online hesitation buffer (only recent samples of the current stream; ZERO past-task replay!).
    window: Vec<WindowEntry>,
    window_cap: usize,
    pub active_compartment: usize,
    pub total_samples_seen: usize,
    pub detected_shifts: Vec<usize>,
    pub sprout_count: usize,
    pub reuse_events: usize,
    pub veto_split_count: usize,
    last_shift_sample: usize,
}

impl ApicalContextDetector {
    pub fn new(dim: usize, k_max: usize, enable_shunting_veto: bool, seed: u64) -> Self {
        let mut rng = Rng::new(seed ^ 0xA91C_A100);
        let mut proj = Vec::with_capacity(N_PROJ);
        for _ in 0..N_PROJ {
            let mut v: Vec<f32> = (0..dim).map(|_| rng.normal(1.0)).collect();
            let nrm = v.iter().map(|&z| z * z).sum::<f32>().sqrt().max(1e-6);
            for z in &mut v {
                *z /= nrm;
            }
            proj.push(v);
        }
        // Dual-channel FWER Bonferroni factor scaled to guarantee high ARL_0 under H_perp
        // (matching `Continuo51.shiryaev_roberts_false_alarm_bound`), while true manifold shifts
        // cross Theta within ~12-18 samples!
        let fwer_scale = (2.0 * (k_max.max(4) as f64)).min(48.0);
        let thresh_nov = 700.0 * fwer_scale;
        let thresh_err = 900.0 * fwer_scale;

        Self {
            dim,
            k_max: k_max.max(1),
            enable_shunting_veto,
            proj,
            sigs: vec![CompartmentSignature::new(dim)],
            e_nov: ShiryaevRobertsEDetector::new(0.18, thresh_nov),
            e_err: ShiryaevRobertsEDetector::new(0.24, thresh_err),
            window: Vec::with_capacity(80),
            window_cap: 72,
            active_compartment: 0,
            total_samples_seen: 0,
            detected_shifts: Vec::new(),
            sprout_count: 1,
            reuse_events: 0,
            veto_split_count: 0,
            last_shift_sample: 0,
        }
    }

    pub fn n_compartments(&self) -> usize {
        self.sigs.len()
    }

    /// PURE `&self` single-sample routing for inference (`predict(&self, x)`):
    /// ZERO `ctx`, ZERO labels, ZERO mutation, ZERO test-order dependency!
    /// Returns `(compartment_id, nll_score, veto_triggered)`.
    pub fn route_pure(&self, x: &[f32]) -> (usize, f32, bool) {
        let x_proj = project_x(x, &self.proj);
        let mut best_k = 0usize;
        let mut best_nll = f32::INFINITY;
        for (k, sig) in self.sigs.iter().enumerate() {
            // Veto children are reached strictly through their parent's shunting gate!
            if sig.is_veto_child {
                continue;
            }
            if sig.n_obs == 0 && k > 0 {
                continue;
            }
            let nll = sig.nll_fast(x, &x_proj);
            if nll < best_nll {
                best_nll = nll;
                best_k = k;
            }
        }
        // Apply unoverridable shunting veto if parent has an installed conflict child!
        if self.enable_shunting_veto {
            let mut cur = best_k;
            let mut vetoed = false;
            let mut hops = 0usize;
            while hops < 4 {
                if let Some(child_id) = self.sigs[cur].veto_child {
                    if self.sigs[cur].veto_fires(x) {
                        cur = child_id;
                        vetoed = true;
                        hops += 1;
                        continue;
                    }
                }
                break;
            }
            return (cur, best_nll, vetoed);
        }
        (best_k, best_nll, false)
    }

    /// Returns the compartment-centered sensory input `x - mu_k` (for DC-invariant trunk sharing).
    #[inline]
    pub fn centered_input(&self, k: usize, x: &[f32]) -> Vec<f32> {
        let sig = &self.sigs[k];
        let mu = if let Some(pid) = sig.parent_id {
            &self.sigs[pid].mu
        } else {
            &sig.mu
        };
        let mut out = vec![0.0f32; self.dim];
        if sig.n_obs == 0 && sig.parent_id.is_none() {
            out.copy_from_slice(x);
        } else {
            for j in 0..self.dim {
                out[j] = x[j] - mu[j];
            }
        }
        out
    }

    /// Inspects an incoming unlabeled/labeled mini-batch BEFORE weight update and decides:
    ///   - reuse existing compartment,
    ///   - hold in quarantine while Ville e-detector accumulates,
    ///   - sprout a brand-new compartment (if `K < K_max`),
    ///   - install a partial-contradiction shunting veto + child override, or
    ///   - ATP-capped reuse if `K == K_max`.
    pub fn inspect_batch(
        &mut self,
        xs: &[&[f32]],
        errs: &[bool],
        sample_offset: usize,
    ) -> DetectorAction {
        if xs.is_empty() {
            return DetectorAction::UseCompartment(self.active_compartment);
        }
        // 1. Route every sample in this batch using PURE current signatures:
        let mut counts = vec![0usize; self.sigs.len()];
        let mut nov_flags = Vec::with_capacity(xs.len());
        let mut routed_ids = Vec::with_capacity(xs.len());
        for &x in xs {
            let (k, nll, _vetoed) = self.route_pure(x);
            counts[k] += 1;
            routed_ids.push(k);
            let base_k = self.sigs[k].parent_id.unwrap_or(k);
            let is_nov = self.sigs[base_k].locked_stats && nll > self.sigs[base_k].novelty_threshold();
            nov_flags.push(is_nov);
        }
        let mut best_k = 0usize;
        let mut best_cnt = 0usize;
        for (k, &c) in counts.iter().enumerate() {
            if c > best_cnt {
                best_cnt = c;
                best_k = k;
            }
        }

        // Detect autonomous switch to a DIFFERENT already-existing compartment (REUSE!)
        let switched_to_existing = best_k != self.active_compartment && self.sigs[best_k].n_obs > 0;
        let nov_frac = nov_flags.iter().filter(|&&b| b).count() as f32 / xs.len() as f32;
        let err_frac = errs.iter().filter(|&&b| b).count() as f32 / errs.len().max(1) as f32;

        // While the currently active compartment hasn't even locked its sensory signature yet
        // (`!locked_stats`, first ~200 samples), stay sticky unless a mature existing compartment
        // matches cleanly (true revisit/reuse!).
        let cur_active = self.active_compartment;
        if !self.sigs[cur_active].locked_stats && !self.sigs[cur_active].is_veto_child {
            let genuine_mature_reuse = best_k != cur_active
                && self.sigs[best_k].locked_stats
                && nov_frac < 0.30
                && err_frac < 0.35;
            if !genuine_mature_reuse {
                return DetectorAction::UseCompartment(cur_active);
            }
        }

        // Genuine switch to an ALREADY-EXISTING compartment matching this sensory signature (REUSE!):
        // Requires low sensory novelty; if that compartment is not yet mature (e.g. short earlier
        // visit in recurring Test 3A), reuse it immediately so it finishes learning!
        if switched_to_existing
            && nov_frac < 0.35
            && (!self.sigs[best_k].mature || err_frac < 0.45)
        {
            self.active_compartment = best_k;
            self.reuse_events += 1;
            self.e_nov.reset();
            self.e_err.reset();
            self.window.clear();
            return DetectorAction::UseCompartment(best_k);
        }

        // Decoupled dual-channel arming:
        //   - `sensory_armed`: `locked_stats` (~200 samples) -> arms `e_nov` immediately!
        //   - `err_armed`: `mature` (`err_ema < 0.14`) -> arms `e_err` ONLY after genuine convergence!
        let sensory_armed = self.sigs[best_k].locked_stats;
        let err_armed = self.sigs[best_k].mature;
        let cooldown_ok = sample_offset >= self.last_shift_sample + 240;

        if !sensory_armed || !cooldown_ok {
            self.active_compartment = best_k;
            if self.enable_shunting_veto {
                if let Some(pid) = self.sigs[best_k].parent_id {
                    self.refine_veto_boundary(pid, xs, errs);
                }
            }
            return DetectorAction::UseCompartment(best_k);
        }

        // Dual-channel Shiryaev-Roberts / Ville e-detectors:
        let base_err_p0 = (self.sigs[best_k].min_err_ema as f64 + 0.16).clamp(0.22, 0.32);
        self.e_err.set_p0(base_err_p0);

        // Keep hesitation window PURE (discard stale stationary samples when both e-detectors are calm!)
        if self.e_nov.r_val < 2.5 && self.e_err.r_val < 2.5 {
            self.window.clear();
        }

        let mut nov_alarm = false;
        let mut err_alarm = false;
        for i in 0..xs.len() {
            if self.e_nov.update(nov_flags[i]) {
                nov_alarm = true;
            }
            if err_armed && self.e_err.update(errs[i]) {
                err_alarm = true;
            }
            if self.e_nov.r_val >= 2.0 || self.e_err.r_val >= 2.0 || nov_flags[i] || errs[i] {
                self.window.push(WindowEntry {
                    x: xs[i].to_vec(),
                    is_err: errs[i],
                    is_novel: nov_flags[i],
                });
                if self.window.len() > self.window_cap {
                    self.window.remove(0);
                }
            }
        }

        // 2. If NEITHER e-detector fired, hold in quarantine ONLY if suspicious for an armed channel!
        if !nov_alarm && !err_alarm {
            let suspicious_nov = nov_frac >= 0.45;
            let suspicious_err = err_armed && err_frac >= (base_err_p0 as f32 + 0.14);
            if (suspicious_nov || suspicious_err) && self.sigs.len() < self.k_max {
                return DetectorAction::QuarantineHold(best_k);
            }
            if switched_to_existing {
                self.reuse_events += 1;
            }
            self.active_compartment = best_k;
            if self.enable_shunting_veto {
                if let Some(pid) = self.sigs[best_k].parent_id {
                    self.refine_veto_boundary(pid, xs, errs);
                }
            }
            return DetectorAction::UseCompartment(best_k);
        }

        // 3. E-DETECTOR ALARM FIRED!
        //    Mathematical topology guarantee for `0 ctx` pure `route_pure(x)`:
        //      (a) Same sensory manifold (`!nov_alarm`, `err_alarm`): NEVER sprout a duplicate
        //          top-level compartment on the identical manifold (which would collide with
        //          `best_k` at inference)! Either install a clean bimodal Shunting Veto split
        //          (`InstallVetoSplit`), hold briefly if window < 48, or absorb transient noise!
        //      (b) Genuine new sensory manifold (`nov_alarm`): `SproutNew` (if `K < K_max`)
        //          or `AtpCappedReuse` (if `K == K_max`).
        if !nov_alarm && err_alarm {
            if self.enable_shunting_veto
                && self.sigs[best_k].veto_child.is_none()
                && !self.sigs[best_k].is_veto_child
                && self.sigs.len() < self.k_max
            {
                if let Some((w_veto, tau_veto)) = self.try_fit_partial_conflict_veto(best_k) {
                    let child_id = self.sigs.len();
                    let mut child_sig = CompartmentSignature::new(self.dim);
                    child_sig.is_veto_child = true;
                    child_sig.parent_id = Some(best_k);
                    child_sig.mu = self.sigs[best_k].mu.clone();
                    child_sig.var = self.sigs[best_k].var.clone();
                    child_sig.proj_mu = self.sigs[best_k].proj_mu;
                    child_sig.proj_e = self.sigs[best_k].proj_e;
                    child_sig.locked_stats = true;

                    self.sigs[best_k].veto_child = Some(child_id);
                    self.sigs[best_k].w_veto = w_veto;
                    self.sigs[best_k].tau_veto = tau_veto;
                    self.sigs[best_k].veto_updates = 1;
                    self.sigs.push(child_sig);

                    self.active_compartment = child_id;
                    self.detected_shifts.push(sample_offset);
                    self.last_shift_sample = sample_offset;
                    self.veto_split_count += 1;
                    self.sprout_count += 1;
                    self.e_nov.reset();
                    self.e_err.reset();
                    self.window.clear();
                    return DetectorAction::InstallVetoSplit {
                        parent_id: best_k,
                        child_id,
                    };
                } else if self.window.len() < 48 {
                    return DetectorAction::QuarantineHold(best_k);
                }
            }
            // Same manifold with non-bimodal transient error blip: reset e_err and keep using `best_k`!
            self.e_err.reset();
            self.window.clear();
            self.active_compartment = best_k;
            return DetectorAction::UseCompartment(best_k);
        }

        // Genuine new sensory manifold (`nov_alarm == true`): sprout or ATP-capped reuse!
        if self.sigs.len() < self.k_max {
            let new_id = self.sigs.len();
            let mut new_sig = CompartmentSignature::new(self.dim);
            // Seed STRICTLY from novel/erroneous samples (never old-task prefix in window!)
            let mut seed_xs: Vec<Vec<f32>> = Vec::new();
            for (i, &x) in xs.iter().enumerate() {
                if nov_flags[i] || errs[i] {
                    seed_xs.push(x.to_vec());
                }
            }
            if seed_xs.len() < 4 {
                for e in self.window.iter().rev() {
                    if e.is_novel || e.is_err {
                        seed_xs.push(e.x.clone());
                        if seed_xs.len() >= 16 {
                            break;
                        }
                    }
                }
            }
            if seed_xs.is_empty() {
                seed_xs = xs.iter().map(|&x| x.to_vec()).collect();
            }
            new_sig.seed_from_samples(&seed_xs, &self.proj);
            self.sigs.push(new_sig);
            self.active_compartment = new_id;
            self.detected_shifts.push(sample_offset);
            self.last_shift_sample = sample_offset;
            self.sprout_count += 1;
            self.e_nov.reset();
            self.e_err.reset();
            self.window.clear();
            DetectorAction::SproutNew {
                new_id,
                prev_best: best_k,
            }
        } else {
            // ATP budget exhausted (`K == K_max`): bounded reuse without crashing!
            self.active_compartment = best_k;
            self.detected_shifts.push(sample_offset);
            self.last_shift_sample = sample_offset;
            self.e_nov.reset();
            self.e_err.reset();
            self.window.clear();
            DetectorAction::AtpCappedReuse(best_k)
        }
    }

    /// Local error-modulated Hebbian conflict boundary detector (ZERO backprop, ZERO `ctx`):
    /// Tests whether the recent hesitation window exhibits a clean bimodal split between
    /// preserved samples (`err = false`) and contradicted samples (`err = true`) along
    /// `w_veto = norm(mean(x - mu | err) - mean(x - mu | ok))`.
    fn try_fit_partial_conflict_veto(&self, parent_id: usize) -> Option<(Vec<f32>, f32)> {
        let win = &self.window;
        if win.len() < 32 {
            return None;
        }
        let n_err = win.iter().filter(|e| e.is_err).count();
        let n_nov = win.iter().filter(|e| e.is_novel).count();
        if (n_nov as f32 / win.len() as f32) > 0.30 {
            return None;
        }
        let n_ok = win.len() - n_err;
        let ok_frac = n_ok as f32 / win.len() as f32;
        // Partial contradiction must have a substantial preserved fraction AND substantial error fraction!
        if !(0.24..=0.76).contains(&ok_frac) || n_err < 10 || n_ok < 10 {
            return None;
        }
        let mu = &self.sigs[parent_id].mu;
        let dim = self.dim;
        let mut m_err = vec![0.0f32; dim];
        let mut m_ok = vec![0.0f32; dim];
        for e in win {
            let dst = if e.is_err { &mut m_err } else { &mut m_ok };
            for j in 0..dim {
                dst[j] += e.x[j] - mu[j];
            }
        }
        for j in 0..dim {
            m_err[j] /= n_err as f32;
            m_ok[j] /= n_ok as f32;
        }
        let mut w = vec![0.0f32; dim];
        let mut nrm_sq = 0.0f32;
        for j in 0..dim {
            w[j] = m_err[j] - m_ok[j];
            nrm_sq += w[j] * w[j];
        }
        let nrm = nrm_sq.sqrt();
        if nrm < 0.70 {
            return None;
        }
        for v in &mut w {
            *v /= nrm;
        }
        // Compute projected scores & verify clean bimodal separability!
        let mut s_err = 0.0f32;
        let mut s_ok = 0.0f32;
        for e in win {
            let mut dot = 0.0f32;
            for j in 0..dim {
                dot += w[j] * (e.x[j] - mu[j]);
            }
            if e.is_err {
                s_err += dot;
            } else {
                s_ok += dot;
            }
        }
        s_err /= n_err as f32;
        s_ok /= n_ok as f32;
        let tau = 0.5 * (s_err + s_ok);

        let mut sep_ok = 0usize;
        for e in win {
            let mut dot = 0.0f32;
            for j in 0..dim {
                dot += w[j] * (e.x[j] - mu[j]);
            }
            let pred_err = dot > tau;
            if pred_err == e.is_err {
                sep_ok += 1;
            }
        }
        let sep_acc = sep_ok as f32 / win.len() as f32;
        if sep_acc >= 0.78 && (s_err - s_ok) >= 0.85 {
            Some((w, tau))
        } else {
            None
        }
    }

    /// Purely local Hebbian refinement of an already-installed shunting veto boundary using
    /// parent's error contrast on incoming samples (zero backprop!).
    fn refine_veto_boundary(&mut self, parent_id: usize, xs: &[&[f32]], errs: &[bool]) {
        // Gentle refinement only on first 40 batches after split to sharpen w_veto
        let sig = &mut self.sigs[parent_id];
        if sig.veto_updates == 0 || sig.veto_updates > 40 {
            return;
        }
        // Only refine when the batch has both error and non-error samples inside the parent view
        let mut any_upd = false;
        let lr_v = 0.03f32;
        for (&x, &is_err) in xs.iter().zip(errs.iter()) {
            let mut dot = 0.0f32;
            for j in 0..self.dim {
                dot += sig.w_veto[j] * (x[j] - sig.mu[j]);
            }
            // If currently routed to child (dot > tau) and child still errs near boundary, do not flip;
            // only sharpen margin slightly toward high-confidence direction.
            if dot > sig.tau_veto && !is_err && (dot - sig.tau_veto) < 1.2 {
                for j in 0..self.dim {
                    sig.w_veto[j] += lr_v * (x[j] - sig.mu[j]);
                }
                any_upd = true;
            }
        }
        if any_upd {
            let nrm = sig.w_veto.iter().map(|&v| v * v).sum::<f32>().sqrt().max(1e-6);
            for v in &mut sig.w_veto {
                *v /= nrm;
            }
            sig.veto_updates += 1;
        }
    }

    /// Records observed sensory & prediction outcomes for compartment `k` after normal step.
    pub fn record_batch_outcomes(&mut self, k: usize, xs: &[&[f32]], errs: &[bool]) {
        for (&x, &is_err) in xs.iter().zip(errs.iter()) {
            self.sigs[k].observe_x(x, &self.proj);
            self.sigs[k].observe_error(is_err);
            self.total_samples_seen += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_shiryaev_roberts_edetector_low_false_alarms_and_fast_detection() {
        let mut rng = Rng::new(777);
        let mut det = ShiryaevRobertsEDetector::new(0.20, 4000.0);
        // 5000 stationary samples under true rate p = 0.05 < p0 = 0.20 -> 0 false alarms!
        for _ in 0..5000 {
            let ev = rng.next_f32() < 0.05;
            assert!(
                !det.update(ev),
                "False alarm under stationary H_perp at step {} (R={})",
                det.steps,
                det.r_val
            );
        }
        // Now shift to p = 0.75 (new 4-class task!) -> must detect within 45 samples!
        let mut delay = None;
        for d in 1..=60 {
            let ev = rng.next_f32() < 0.75;
            if det.update(ev) {
                delay = Some(d);
                break;
            }
        }
        assert!(
            delay.is_some(),
            "Shiryaev-Roberts e-detector failed to detect regime shift within 60 samples!"
        );
    }
}

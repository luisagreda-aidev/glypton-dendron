//! Formal Dendron («Dendrón Formal») and multi-class `DendronClassifier`.
//!
//! Integrates all 7 mathematical operators with ZERO backpropagation:
//!   1. Sparse active basal branches with temporal delays `tau` + `dCaAP` / `NMDA`.
//!   2. Shunting inhibition (divisive + unoverridable hard veto).
//!   3. Basal–Apical asymmetry (Larkum coincidence detection — zero apical hallucination).
//!   4. Local 3-factor plasticity + eligibility traces + discrete metaplasticity (`2^{-m}`).
//!   5. Constructive sprouting in quarantine («espinas lábiles») + metabolic ATP cap (`K_max`).
//!   6. Sequential anytime-valid `e-process` (Ville) + prequential MDL + kl-PAC-Bayes.
//!   7. Thymic negative selection against verified `Observado` / `PL05` records.

use std::collections::{HashSet, VecDeque};

use crate::muro1::{
    branch_description_bits, veto_description_bits, FilterVerdict, LabileCandidate, LabileSpine,
    MixtureEProcess, Muro1Config, Muro1Stats, VerifiedRecord,
};
use crate::operators::{
    evaluate_soma, evaluate_soma_static, ActivationKind, DendriticBranch, InhSynapse, SomaEval,
    Synapse, WeightEncoding,
};
use crate::rng::Rng64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SproutMode {
    /// Discrete/binary & temporal event sprouting (XOR, Parity, A->B / PL05, AVISOS, Muro 1).
    DiscreteEvent,
    /// Continuous sparse-prototype `dCaAP` sprouting + 3-factor refinement (Continual Learning).
    ContinuousSparse,
}

/// Complete single-neuron Formal Dendron.
#[derive(Clone, Debug)]
pub struct FormalDendron {
    pub d_in: usize,
    pub max_delay: usize,
    pub soma_threshold: f64,
    pub gamma_soma: f64,
    pub mode: SproutMode,
    pub muro1: Muro1Config,

    pub consolidated_branches: Vec<DendriticBranch>,
    pub soma_inh: Vec<InhSynapse>,
    pub labile_spines: Vec<LabileSpine>,
    pub observado_memory: Vec<VerifiedRecord>,
    pub stats: Muro1Stats,

    // Plasticity hyperparameters
    pub lr_three_factor: f64,
    pub lambda_elig: f64,
    pub max_synapses_continuous: usize,
    pub band_half_width_continuous: f64,
    pub allow_pooled_sum: bool,
    pub allow_pairwise_filopodia: bool,
    pub allow_veto_sprouting: bool,

    // Internal state (short-term transient error buffer cleared on task consolidation — 0 replay!)
    next_branch_id: u64,
    next_birth_id: u64,
    tick: u64,
    rng: Rng64,
    recent_pos_active: VecDeque<Vec<(usize, usize)>>,
    recent_pos_vecs: VecDeque<Vec<f64>>,
    consolidated_sigs: HashSet<Vec<(usize, usize, i32)>>,
    labile_sigs: HashSet<Vec<(usize, usize, i32)>>,
    veto_sigs: HashSet<(Option<u64>, usize, usize)>,
}

impl FormalDendron {
    pub fn new(d_in: usize, max_delay: usize, seed: u64, muro1: Muro1Config, mode: SproutMode) -> Self {
        Self {
            d_in,
            max_delay,
            soma_threshold: 0.5,
            gamma_soma: 1.0,
            mode,
            muro1,
            consolidated_branches: Vec::new(),
            soma_inh: Vec::new(),
            labile_spines: Vec::new(),
            observado_memory: Vec::new(),
            stats: Muro1Stats::default(),
            lr_three_factor: 0.04,
            lambda_elig: 0.5,
            max_synapses_continuous: 8,
            band_half_width_continuous: 0.42,
            allow_pooled_sum: true,
            allow_pairwise_filopodia: true,
            allow_veto_sprouting: true,
            next_branch_id: 1,
            next_birth_id: 1,
            tick: 0,
            rng: Rng64::from_seed(seed),
            recent_pos_active: VecDeque::with_capacity(12),
            recent_pos_vecs: VecDeque::with_capacity(12),
            consolidated_sigs: HashSet::new(),
            labile_sigs: HashSet::new(),
            veto_sigs: HashSet::new(),
        }
    }

    /// Total scalar parameter count across consolidated branches and somatic inhibition.
    pub fn param_count(&self) -> usize {
        let b_params: usize = self
            .consolidated_branches
            .iter()
            .map(|b| b.param_count())
            .sum();
        b_params + self.soma_inh.len() + 1
    }

    /// Add a verified `Observado` or `PL05` veto record to Thymic memory (Filter c).
    pub fn register_observado(&mut self, rec: VerifiedRecord) {
        self.observado_memory.push(rec);
    }

    /// Add a pre-constructed consolidated branch directly (useful for unit tests and manual inspection).
    pub fn add_consolidated_branch(&mut self, mut branch: DendriticBranch) {
        if branch.id == 0 {
            branch.id = self.next_branch_id;
            self.next_branch_id += 1;
        }
        let sig = branch.structural_signature();
        self.consolidated_sigs.insert(sig);
        self.consolidated_branches.push(branch);
    }

    /// Total count of hard/divisive inhibitory synapses (somatic + branch-local).
    pub fn total_inhibitory_count(&self) -> usize {
        self.soma_inh.len()
            + self
                .consolidated_branches
                .iter()
                .map(|b| b.inh_synapses.len())
                .sum::<usize>()
    }

    /// Add a somatic shunting inhibitory / hard veto synapse.
    pub fn add_soma_inhibitory(&mut self, syn: InhSynapse) {
        self.veto_sigs.insert((None, syn.idx, syn.delay));
        self.soma_inh.push(syn);
    }

    /// Evaluate the soma at the final time step of sequence `seq`.
    pub fn eval_sequence(&self, seq: &[Vec<f64>], context: &[f64], external_veto: bool) -> SomaEval {
        if seq.is_empty() {
            return SomaEval {
                potential: 0.0,
                any_basal_active: false,
                active_branches: 0,
                soma_vetoed: external_veto,
                max_branch_h: 0.0,
            };
        }
        let t = seq.len() - 1;
        evaluate_soma(
            &self.consolidated_branches,
            seq,
            t,
            context,
            &self.soma_inh,
            self.gamma_soma,
            external_veto,
        )
    }

    /// Evaluate the soma across ALL causal steps `t = 0..seq.len()` (sliding dendritic readout)
    /// and return the maximum somatic potential unless vetoed at the sequence level.
    pub fn eval_sequence_causal_max(
        &self,
        seq: &[Vec<f64>],
        context: &[f64],
        external_veto: bool,
    ) -> SomaEval {
        if seq.is_empty() {
            return SomaEval {
                potential: 0.0,
                any_basal_active: false,
                active_branches: 0,
                soma_vetoed: external_veto,
                max_branch_h: 0.0,
            };
        }
        if self.max_delay == 0 || seq.len() == 1 {
            return self.eval_sequence(seq, context, external_veto);
        }
        // Check if any hard somatic veto triggers at ANY step of the sequence (e.g. PL05 negation)
        let mut any_veto = external_veto;
        for t in 0..seq.len() {
            for inh in &self.soma_inh {
                if inh.is_hard_veto {
                    let v = DendriticBranch::read_delayed(seq, t, inh.idx, inh.delay);
                    if inh.weight * v >= inh.veto_threshold {
                        any_veto = true;
                    }
                }
            }
        }
        if any_veto {
            return SomaEval {
                potential: 0.0,
                any_basal_active: false,
                active_branches: 0,
                soma_vetoed: true,
                max_branch_h: 0.0,
            };
        }

        let mut best = SomaEval {
            potential: 0.0,
            any_basal_active: false,
            active_branches: 0,
            soma_vetoed: false,
            max_branch_h: 0.0,
        };
        for t in 0..seq.len() {
            let ev = evaluate_soma(
                &self.consolidated_branches,
                seq,
                t,
                context,
                &self.soma_inh,
                self.gamma_soma,
                false,
            );
            if ev.potential > best.potential {
                best = ev;
            }
        }
        best
    }

    /// Fast static evaluation on a single vector `x`.
    pub fn eval_static(&self, x: &[f64], context: &[f64], external_veto: bool) -> SomaEval {
        evaluate_soma_static(
            &self.consolidated_branches,
            x,
            context,
            &self.soma_inh,
            self.gamma_soma,
            external_veto,
        )
    }

    pub fn predict_sequence(&self, seq: &[Vec<f64>], context: &[f64]) -> bool {
        self.eval_sequence_causal_max(seq, context, false).potential >= self.soma_threshold
    }

    pub fn predict_static(&self, x: &[f64], context: &[f64]) -> bool {
        self.eval_static(x, context, false).potential >= self.soma_threshold
    }

    /// Freeze all currently consolidated branches (metaplasticity `m = M_MAX_FROZEN`)
    /// and clear transient short-term error buffers (0 replay across tasks!).
    pub fn consolidate_task(&mut self, task_id: usize) {
        for b in &mut self.consolidated_branches {
            if b.task_tag.is_none() {
                b.task_tag = Some(task_id);
            }
            b.freeze_all();
        }
        // Clear quarantine and transient buffers between tasks (strictly 0 replay!)
        self.labile_spines.clear();
        self.labile_sigs.clear();
        self.recent_pos_active.clear();
        self.recent_pos_vecs.clear();
    }

    /// Check Filter (c) — Thymic negative selection against `observado_memory`.
    fn passes_thymic(&self, candidate: &LabileCandidate) -> bool {
        if !self.muro1.enabled || !self.muro1.use_thymic || self.observado_memory.is_empty() {
            return true;
        }
        let mut test_branches = self.consolidated_branches.clone();
        let mut test_soma_inh = self.soma_inh.clone();
        match candidate {
            LabileCandidate::ExcitatoryBranch(b) => test_branches.push(b.clone()),
            LabileCandidate::ShuntingVeto {
                target_branch_id,
                synapse,
            } => {
                if let Some(bid) = target_branch_id {
                    if let Some(tb) = test_branches.iter_mut().find(|b| b.id == *bid) {
                        tb.inh_synapses.push(synapse.clone());
                    } else {
                        test_soma_inh.push(synapse.clone());
                    }
                } else {
                    test_soma_inh.push(synapse.clone());
                }
            }
        }

        for rec in &self.observado_memory {
            let old_ev = self.eval_sequence_causal_max(&rec.seq, &rec.context, false);
            let old_fire = old_ev.potential >= self.soma_threshold;

            // Compute new firing under candidate
            let new_fire = self.eval_with_custom_parts(
                &test_branches,
                &test_soma_inh,
                &rec.seq,
                &rec.context,
            ) >= self.soma_threshold;

            // Never allow firing on a PL05 vetoed record!
            if rec.is_pl05_veto && new_fire {
                return false;
            }
            // Never regress a previously satisfied Observado record!
            if old_fire == rec.expected_fire && new_fire != rec.expected_fire {
                return false;
            }
        }
        true
    }

    fn eval_with_custom_parts(
        &self,
        branches: &[DendriticBranch],
        soma_inh: &[InhSynapse],
        seq: &[Vec<f64>],
        context: &[f64],
    ) -> f64 {
        if seq.is_empty() {
            return 0.0;
        }
        if self.max_delay == 0 || seq.len() == 1 {
            return evaluate_soma(
                branches,
                seq,
                seq.len() - 1,
                context,
                soma_inh,
                self.gamma_soma,
                false,
            )
            .potential;
        }
        for t in 0..seq.len() {
            for inh in soma_inh {
                if inh.is_hard_veto {
                    let v = DendriticBranch::read_delayed(seq, t, inh.idx, inh.delay);
                    if inh.weight * v >= inh.veto_threshold {
                        return 0.0;
                    }
                }
            }
        }
        let mut best = 0.0_f64;
        for t in 0..seq.len() {
            let p = evaluate_soma(branches, seq, t, context, soma_inh, self.gamma_soma, false)
                .potential;
            if p > best {
                best = p;
            }
        }
        best
    }

    fn eval_branch_causal_max(branch: &DendriticBranch, seq: &[Vec<f64>], context: &[f64]) -> f64 {
        if seq.is_empty() {
            return 0.0;
        }
        if branch.max_delay_horizon == 0 || seq.len() == 1 {
            return branch.eval_at(seq, seq.len() - 1, context, false).h_effective;
        }
        let mut best = 0.0_f64;
        for t in 0..seq.len() {
            let h = branch.eval_at(seq, t, context, false).h_effective;
            if h > best {
                best = h;
            }
        }
        best
    }

    fn veto_triggers_on_seq(syn: &InhSynapse, seq: &[Vec<f64>]) -> bool {
        for t in 0..seq.len() {
            let v = DendriticBranch::read_delayed(seq, t, syn.idx, syn.delay);
            if syn.weight * v >= syn.veto_threshold {
                return true;
            }
        }
        false
    }

    /// Submit a candidate branch or veto into quarantine (enforcing ATP cap `K_labiles <= K_max`).
    fn submit_labile(&mut self, candidate: LabileCandidate, creator_sample_id: u64) {
        let (sig, desc_bits) = match &candidate {
            LabileCandidate::ExcitatoryBranch(b) => {
                let s = b.structural_signature();
                if self.consolidated_sigs.contains(&s) || self.labile_sigs.contains(&s) {
                    self.stats.rejected_duplicate += 1;
                    return;
                }
                let bits = branch_description_bits(b, self.d_in);
                (s, bits)
            }
            LabileCandidate::ShuntingVeto {
                target_branch_id,
                synapse,
            } => {
                if self
                    .veto_sigs
                    .contains(&(*target_branch_id, synapse.idx, synapse.delay))
                {
                    self.stats.rejected_duplicate += 1;
                    return;
                }
                let bid_tag = target_branch_id.unwrap_or(0) as usize;
                let s = vec![
                    (usize::MAX - 1, bid_tag, synapse.idx as i32),
                    (usize::MAX - 2, synapse.delay, 1),
                ];
                if self.labile_sigs.contains(&s) {
                    self.stats.rejected_duplicate += 1;
                    return;
                }
                let bits = veto_description_bits(self.d_in, self.max_delay);
                (s, bits)
            }
        };

        // Unfiltered ablation: immediately promote without e-process, MDL, PAC-Bayes, or Thymic!
        if !self.muro1.enabled {
            self.stats.total_sprouted += 1;
            self.promote_candidate(candidate, sig);
            return;
        }

        // Enforce metabolic ATP cap: K_labiles <= K_max
        if self.labile_spines.len() >= self.muro1.k_max_labiles {
            // Evict weakest negative-evidence spine OR stagnant hyper-specific spine to prevent clogging
            let worst_idx = self
                .labile_spines
                .iter()
                .enumerate()
                .filter(|(_, sp)| {
                    (sp.eproc.n_evals >= 6 && sp.eproc.log_e_value() < 0.0)
                        || (self.tick.saturating_sub(sp.born_tick) >= 50 && sp.eproc.n_evals < 3)
                })
                .min_by(|(_, a), (_, b)| {
                    a.eproc
                        .log_e_value()
                        .partial_cmp(&b.eproc.log_e_value())
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .map(|(i, _)| i);
            if let Some(idx) = worst_idx {
                let removed = self.labile_spines.swap_remove(idx);
                self.labile_sigs.remove(&removed.signature);
                self.stats.pruned_atp += 1;
            } else {
                // Quarantine full with active healthy candidates: respect strict ATP cap
                return;
            }
        }

        let birth_id = self.next_birth_id;
        self.next_birth_id += 1;
        self.stats.total_sprouted += 1;

        self.labile_sigs.insert(sig.clone());
        let spine = LabileSpine {
            birth_id,
            creator_sample_id,
            born_tick: self.tick,
            last_active_tick: self.tick,
            candidate,
            description_bits: desc_bits,
            eproc: MixtureEProcess::new(self.muro1.null_p0),
            seen_sample_ids: HashSet::new(),
            signature: sig,
        };
        self.labile_spines.push(spine);
        if self.labile_spines.len() > self.stats.max_labiles_observed {
            self.stats.max_labiles_observed = self.labile_spines.len();
        }
    }

    fn promote_candidate(&mut self, candidate: LabileCandidate, sig: Vec<(usize, usize, i32)>) {
        match candidate {
            LabileCandidate::ExcitatoryBranch(mut b) => {
                b.id = self.next_branch_id;
                self.next_branch_id += 1;
                if self.mode == SproutMode::DiscreteEvent {
                    // Protect consolidated discrete branch via metaplasticity
                    b.consolidate_metaplasticity(4);
                } else {
                    b.consolidate_metaplasticity(1);
                }
                self.consolidated_sigs.insert(sig);
                self.consolidated_branches.push(b);
                self.stats.total_consolidated += 1;
            }
            LabileCandidate::ShuntingVeto {
                target_branch_id,
                synapse,
            } => {
                self.veto_sigs
                    .insert((target_branch_id, synapse.idx, synapse.delay));
                if let Some(bid) = target_branch_id {
                    if let Some(tb) = self
                        .consolidated_branches
                        .iter_mut()
                        .find(|b| b.id == bid)
                    {
                        tb.inh_synapses.push(synapse);
                    } else {
                        self.soma_inh.push(synapse);
                    }
                } else {
                    self.soma_inh.push(synapse);
                }
                self.stats.total_consolidated += 1;
            }
        }
    }

    /// Update all labile spines in quarantine on ONE observed example (strictly out-of-creation!),
    /// then evaluate Filters (a), (b), and (c) for graduation or apoptosis.
    fn update_quarantine_and_promote(
        &mut self,
        seq: &[Vec<f64>],
        context: &[f64],
        y: bool,
        soma_fired: bool,
        sample_id: u64,
    ) {
        if self.labile_spines.is_empty() {
            return;
        }
        let mut to_remove: Vec<usize> = Vec::new();
        let mut to_promote: Vec<usize> = Vec::new();

        for (idx, spine) in self.labile_spines.iter_mut().enumerate() {
            // Strictly exclude the creation sample AND never double-count the same sample_id!
            if sample_id != spine.creator_sample_id && !spine.seen_sample_ids.contains(&sample_id) {
                match &spine.candidate {
                    LabileCandidate::ExcitatoryBranch(branch) => {
                        let h = Self::eval_branch_causal_max(branch, seq, context);
                        if h >= self.soma_threshold {
                            spine.seen_sample_ids.insert(sample_id);
                            spine.last_active_tick = self.tick;
                            spine.eproc.update(y);
                        }
                    }
                    LabileCandidate::ShuntingVeto { synapse, .. } => {
                        // Veto is tested specifically when the current soma fires AND the veto cue is present!
                        if soma_fired && Self::veto_triggers_on_seq(synapse, seq) {
                            spine.seen_sample_ids.insert(sample_id);
                            spine.last_active_tick = self.tick;
                            // Veto succeeds when true label is FALSE (blocks a false positive!)
                            spine.eproc.update(!y);
                        }
                    }
                }
            }

            match spine.check_statistical_filters(&self.muro1, self.tick) {
                FilterVerdict::Apoptosis => to_remove.push(idx),
                FilterVerdict::ReadyForThymic => to_promote.push(idx),
                FilterVerdict::Pending => {}
            }
        }

        // Process promotions (checking Filter c: Thymic negative selection!)
        let mut promoted_or_deleted: HashSet<usize> = to_remove.into_iter().collect();
        for idx in to_promote {
            if promoted_or_deleted.contains(&idx) {
                continue;
            }
            let cand = self.labile_spines[idx].candidate.clone();
            let sig = self.labile_spines[idx].signature.clone();
            if self.passes_thymic(&cand) {
                self.promote_candidate(cand, sig);
            } else {
                self.stats.rejected_thymic += 1;
            }
            promoted_or_deleted.insert(idx);
        }

        // Remove apoptotic and processed spines cleanly (descending index order)
        let mut rm_sorted: Vec<usize> = promoted_or_deleted.into_iter().collect();
        rm_sorted.sort_unstable_by(|a, b| b.cmp(a));
        for idx in rm_sorted {
            let sp = self.labile_spines.swap_remove(idx);
            self.labile_sigs.remove(&sp.signature);
            // Count apoptosis only if it wasn't promoted/thymic-rejected
            if sp.check_statistical_filters(&self.muro1, self.tick) == FilterVerdict::Apoptosis {
                self.stats.pruned_atp += 1;
            }
        }
    }

    /// Observe one labeled example `(seq, context, y)` with unique `sample_id` (0 backpropagation!).
    pub fn observe_sequence(
        &mut self,
        seq: &[Vec<f64>],
        context: &[f64],
        y: bool,
        sample_id: u64,
    ) -> bool {
        self.tick += 1;
        let eval = self.eval_sequence_causal_max(seq, context, false);
        let pred = eval.potential >= self.soma_threshold;

        // Step 1: Prequentially update quarantine spines & graduate validated ones
        self.update_quarantine_and_promote(seq, context, y, pred, sample_id);

        // Re-evaluate after any promotion
        let eval2 = self.eval_sequence_causal_max(seq, context, false);
        let pred2 = eval2.potential >= self.soma_threshold;

        // Step 2: Local 3-factor plasticity + metaplasticity on active consolidated branches
        if !seq.is_empty() && !self.consolidated_branches.is_empty() {
            let t_last = seq.len() - 1;
            if pred2 == y && y {
                // Confirm hits & strengthen metaplasticity slowly on consistently correct branches
                for b in &mut self.consolidated_branches {
                    if Self::eval_branch_causal_max(b, seq, context) >= self.soma_threshold {
                        b.hits_confirmed += 1;
                        if b.hits_confirmed % 25 == 0 {
                            b.consolidate_metaplasticity(1);
                        }
                    }
                }
            } else if pred2 != y && self.mode == SproutMode::ContinuousSparse {
                let delta = if y { 1.0 } else { -0.5 };
                for b in &mut self.consolidated_branches {
                    b.apply_three_factor_update(
                        seq,
                        t_last,
                        delta,
                        self.lr_three_factor,
                        self.lambda_elig,
                    );
                }
            }
        }

        // Step 3: Sprouting on residual error
        if pred2 != y {
            match self.mode {
                SproutMode::DiscreteEvent => {
                    self.sprout_discrete_candidates(seq, y, sample_id);
                }
                SproutMode::ContinuousSparse => {
                    if y && !seq.is_empty() {
                        self.sprout_continuous_candidate(&seq[seq.len() - 1], sample_id);
                    }
                }
            }
        }

        pred2 == y
    }

    /// Convenience wrapper for static vectors `x`.
    pub fn observe_static(
        &mut self,
        x: &[f64],
        context: &[f64],
        y: bool,
        sample_id: u64,
    ) -> bool {
        let seq = vec![x.to_vec()];
        self.observe_sequence(&seq, context, y, sample_id)
    }

    /// Propose general discrete/temporal candidate branches on residual error (NO task hardcoding!).
    fn sprout_discrete_candidates(&mut self, seq: &[Vec<f64>], y: bool, sample_id: u64) {
        if seq.is_empty() {
            return;
        }
        let t_last = seq.len() - 1;
        let max_lag = self.max_delay.min(t_last);

        // Extract active delayed channels `(idx, delay)` in current observation
        let mut active: Vec<(usize, usize)> = Vec::new();
        for lag in 0..=max_lag {
            let frame = &seq[t_last - lag];
            for (j, &val) in frame.iter().enumerate() {
                if val > 0.5 {
                    active.push((j, lag));
                }
            }
        }

        if y {
            // --- False Negative: sprout excitatory candidate branches ---

            // (1) Pooled sum `dCaAP` band over all input channels at lag 0 (naturally captures
            //     symmetric band counting: XOR, Parity-n, exact AVISOS thresholds).
            if self.allow_pooled_sum && self.max_delay == 0 && self.d_in <= 32 {
                let u_sum: f64 = seq[t_last].iter().copied().sum();
                if u_sum > 0.25 {
                    let syns: Vec<Synapse> = (0..self.d_in)
                        .map(|j| Synapse::new(j, 0, 1.0))
                        .collect();
                    let b = DendriticBranch::new(
                        0,
                        syns,
                        0.0,
                        ActivationKind::DCaAP {
                            theta_low: u_sum - 0.5,
                            theta_high: u_sum + 0.5,
                            graded: false,
                        },
                        true,
                        0,
                    );
                    self.submit_labile(LabileCandidate::ExcitatoryBranch(b), sample_id);
                }
            }

            // (2) Temporal sliding-window adjacent pairs `(j1, lag=1), (j2, lag=0)` when `max_delay > 0`
            if self.max_delay > 0 && seq.len() >= 2 {
                for t in 1..seq.len() {
                    let prev_active: Vec<usize> = seq[t - 1]
                        .iter()
                        .enumerate()
                        .filter_map(|(j, &v)| if v > 0.5 { Some(j) } else { None })
                        .collect();
                    let cur_active: Vec<usize> = seq[t]
                        .iter()
                        .enumerate()
                        .filter_map(|(j, &v)| if v > 0.5 { Some(j) } else { None })
                        .collect();
                    for &a in &prev_active {
                        for &b_idx in &cur_active {
                            let syns = vec![Synapse::new(a, 1, 1.0), Synapse::new(b_idx, 0, 1.0)];
                            let br = DendriticBranch::new(
                                0,
                                syns,
                                0.0,
                                ActivationKind::NMDA {
                                    theta_low: 1.5,
                                    gain: 4.0,
                                    graded: false,
                                },
                                true,
                                self.max_delay,
                            );
                            self.submit_labile(LabileCandidate::ExcitatoryBranch(br), sample_id);
                        }
                    }
                }
            }

            // (3) Sparse pairwise filopodia FIRST (Occam/MDL-cheapest hypotheses: discovers localized
            //     2-feature XOR / dCaAP / NMDA hidden among distractors without clogging ATP!).
            if self.allow_pairwise_filopodia && self.max_delay == 0 && self.d_in >= 2 && self.d_in <= 32 {
                let frame = &seq[t_last];
                let ones: Vec<usize> = frame
                    .iter()
                    .enumerate()
                    .filter_map(|(j, &v)| if v > 0.5 { Some(j) } else { None })
                    .collect();
                let zeros: Vec<usize> = frame
                    .iter()
                    .enumerate()
                    .filter_map(|(j, &v)| if v <= 0.5 { Some(j) } else { None })
                    .collect();
                // Sample up to 3 sparse `(one, zero)` dCaAP [0.5, 1.5] pairs
                if !ones.is_empty() && !zeros.is_empty() {
                    for _ in 0..3 {
                        let a = ones[self.rng.usize_range(ones.len())];
                        let b_idx = zeros[self.rng.usize_range(zeros.len())];
                        let (i0, i1) = if a < b_idx { (a, b_idx) } else { (b_idx, a) };
                        let syns = vec![Synapse::new(i0, 0, 1.0), Synapse::new(i1, 0, 1.0)];
                        let br = DendriticBranch::new(
                            0,
                            syns,
                            0.0,
                            ActivationKind::DCaAP {
                                theta_low: 0.5,
                                theta_high: 1.5,
                                graded: false,
                            },
                            true,
                            0,
                        );
                        self.submit_labile(LabileCandidate::ExcitatoryBranch(br), sample_id);
                    }
                }
                // Sample 1 sparse `(one, one)` NMDA pair
                if ones.len() >= 2 {
                    let p0 = self.rng.usize_range(ones.len());
                    let mut p1 = self.rng.usize_range(ones.len() - 1);
                    if p1 >= p0 {
                        p1 += 1;
                    }
                    let (i0, i1) = if ones[p0] < ones[p1] {
                        (ones[p0], ones[p1])
                    } else {
                        (ones[p1], ones[p0])
                    };
                    let syns = vec![Synapse::new(i0, 0, 1.0), Synapse::new(i1, 0, 1.0)];
                    let br = DendriticBranch::new(
                        0,
                        syns,
                        0.0,
                        ActivationKind::NMDA {
                            theta_low: 1.5,
                            gain: 4.0,
                            graded: false,
                        },
                        true,
                        0,
                    );
                    self.submit_labile(LabileCandidate::ExcitatoryBranch(br), sample_id);
                }
            }

            // (4) Co-active intersections with recent positive errors (strips away distractors!)
            let active_set: HashSet<(usize, usize)> = active.iter().copied().collect();
            let recent_snapshot: Vec<Vec<(usize, usize)>> =
                self.recent_pos_active.iter().cloned().collect();
            for prev in &recent_snapshot {
                let mut inter: Vec<(usize, usize)> = prev
                    .iter()
                    .copied()
                    .filter(|pair| active_set.contains(pair))
                    .collect();
                inter.sort_unstable();
                if (1..=4).contains(&inter.len()) && inter.len() < active.len() {
                    let syns: Vec<Synapse> = inter
                        .iter()
                        .map(|&(j, lag)| Synapse::new(j, lag, 1.0))
                        .collect();
                    let k = syns.len() as f64;
                    let br = DendriticBranch::new(
                        0,
                        syns,
                        0.0,
                        ActivationKind::NMDA {
                            theta_low: k - 0.5,
                            gain: 4.0,
                            graded: false,
                        },
                        true,
                        self.max_delay,
                    );
                    self.submit_labile(LabileCandidate::ExcitatoryBranch(br), sample_id);
                }
            }

            // (5) Exact active conjunction (specific memorizing hypothesis; filtered by Muro 1,
            //     immediately consolidated in unfiltered ablation!)
            if !active.is_empty() && active.len() <= 10 {
                let syns: Vec<Synapse> = active
                    .iter()
                    .map(|&(j, lag)| Synapse::new(j, lag, 1.0))
                    .collect();
                let k = syns.len() as f64;
                let br = DendriticBranch::new(
                    0,
                    syns,
                    0.0,
                    ActivationKind::DCaAP {
                        theta_low: k - 0.5,
                        theta_high: k + 0.5,
                        graded: false,
                    },
                    true,
                    self.max_delay,
                );
                self.submit_labile(LabileCandidate::ExcitatoryBranch(br), sample_id);
            }

            if self.recent_pos_active.len() >= 8 {
                self.recent_pos_active.pop_front();
            }
            self.recent_pos_active.push_back(active);
        } else if self.allow_veto_sprouting && !self.consolidated_branches.is_empty() {
            // --- False Positive on a consolidated branch: sprout a shunting veto spine! ---
            let mut exc_indices: HashSet<usize> = HashSet::new();
            let mut firing_branch_id: Option<u64> = None;
            for b in &self.consolidated_branches {
                if Self::eval_branch_causal_max(b, seq, &[]) >= self.soma_threshold {
                    if firing_branch_id.is_none() {
                        firing_branch_id = Some(b.id);
                    }
                    for syn in &b.synapses {
                        exc_indices.insert(syn.idx);
                    }
                }
            }
            let target_id = if self.max_delay > 0 {
                None // sequence-level PL05 negation veto
            } else {
                firing_branch_id
            };
            // Propose hard shunting veto on active channels not already excitatory
            for frame in seq {
                for (j, &val) in frame.iter().enumerate() {
                    if val > 0.5 && !exc_indices.contains(&j) {
                        let veto = InhSynapse::hard_veto(j, 0, 0.5);
                        self.submit_labile(
                            LabileCandidate::ShuntingVeto {
                                target_branch_id: target_id,
                                synapse: veto,
                            },
                            sample_id,
                        );
                    }
                }
            }
        }
    }

    /// Propose a sparse sign-scaled `dCaAP` prototype branch for continuous vectors `x in R^d`.
    /// Complexity: O(d) partial selection for top-s coordinates, O(s) evaluation thereafter!
    fn sprout_continuous_candidate(&mut self, x: &[f64], sample_id: u64) {
        let s_cap = self.max_synapses_continuous.min(x.len()).max(1);
        let mut idx_mag: Vec<(usize, f64)> = x
            .iter()
            .enumerate()
            .map(|(j, &v)| (j, v.abs()))
            .filter(|&(_, a)| a > 1e-6)
            .collect();
        if idx_mag.is_empty() {
            return;
        }
        // Partial top-k selection in O(d) average time!
        if idx_mag.len() > s_cap {
            idx_mag.select_nth_unstable_by(s_cap, |a, b| {
                b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
            });
            idx_mag.truncate(s_cap);
        }
        idx_mag.sort_unstable_by_key(|&(j, _)| j);

        let l1_norm: f64 = idx_mag.iter().map(|&(_, a)| a).sum();
        if l1_norm <= 1e-10 {
            return;
        }
        // Quantized shared scale so prototype maps cleanly to u(x) ~= 1.0 with canonical signature
        let scale = ((1.0 / l1_norm) * 20.0).round().max(1.0) / 20.0;
        let syns: Vec<Synapse> = idx_mag
            .iter()
            .map(|&(j, _)| {
                let sgn = if x[j] >= 0.0 { 1.0 } else { -1.0 };
                Synapse::new(j, 0, sgn * scale)
            })
            .collect();

        let hw = self.band_half_width_continuous;
        let br = DendriticBranch::with_encoding(
            0,
            syns,
            0.0,
            ActivationKind::DCaAP {
                theta_low: 1.0 - hw,
                theta_high: 1.0 + hw,
                graded: true,
            },
            WeightEncoding::SignScaled,
            0,
        );
        self.submit_labile(LabileCandidate::ExcitatoryBranch(br), sample_id);

        if self.recent_pos_vecs.len() >= 8 {
            self.recent_pos_vecs.pop_front();
        }
        self.recent_pos_vecs.push_back(x.to_vec());
    }
}

/// Multi-class Formal Dendron layer (1 Formal Dendron per class, 0 backpropagation,
/// sparse O(sum |S_k|) inference & updates, metaplasticity freezing for 0-replay continual learning).
#[derive(Clone, Debug)]
pub struct DendronClassifier {
    pub d_in: usize,
    pub num_classes: usize,
    pub dendrons: Vec<FormalDendron>,
    sample_counter: u64,
}

impl DendronClassifier {
    pub fn new(
        d_in: usize,
        num_classes: usize,
        seed: u64,
        muro1: Muro1Config,
        max_synapses: usize,
        band_half_width: f64,
    ) -> Self {
        let mut dendrons = Vec::with_capacity(num_classes);
        for c in 0..num_classes {
            let mut d = FormalDendron::new(
                d_in,
                0,
                seed.wrapping_add((c as u64).wrapping_mul(1009)),
                muro1.clone(),
                SproutMode::ContinuousSparse,
            );
            d.max_synapses_continuous = max_synapses;
            d.band_half_width_continuous = band_half_width;
            d.soma_threshold = 0.45;
            dendrons.push(d);
        }
        Self {
            d_in,
            num_classes,
            dendrons,
            sample_counter: 1,
        }
    }

    pub fn param_count(&self) -> usize {
        self.dendrons.iter().map(|d| d.param_count()).sum()
    }

    pub fn total_consolidated_branches(&self) -> usize {
        self.dendrons
            .iter()
            .map(|d| d.consolidated_branches.len())
            .sum()
    }

    /// Sparse O(sum |S_k|) forward scoring across all class Dendrons.
    pub fn scores(&self, x: &[f64], context: &[f64]) -> Vec<f64> {
        self.dendrons
            .iter()
            .map(|d| d.eval_static(x, context, false).potential)
            .collect()
    }

    pub fn predict(&self, x: &[f64], context: &[f64]) -> usize {
        let mut best_c = 0usize;
        let mut best_s = f64::NEG_INFINITY;
        for (c, d) in self.dendrons.iter().enumerate() {
            let s = d.eval_static(x, context, false).potential;
            if s > best_s {
                best_s = s;
                best_c = c;
            }
        }
        best_c
    }

    /// One continual-learning step on `(x, y)` for a subset of active task classes `active_classes`
    /// (updates ONLY active task Dendrons; previous tasks' Dendrons remain metaplastically frozen!).
    pub fn train_step_task(
        &mut self,
        x: &[f64],
        y: usize,
        active_classes: &[usize],
        sample_id: Option<u64>,
    ) {
        let sid = sample_id.unwrap_or_else(|| {
            let s = self.sample_counter;
            self.sample_counter += 1;
            s
        });
        for &c in active_classes {
            if c < self.num_classes {
                self.dendrons[c].observe_static(x, &[], c == y, sid);
            }
        }
    }

    /// Consolidate all branches learned in `task_id` via discrete metaplasticity freezing (`m = M_MAX_FROZEN`).
    pub fn consolidate_task(&mut self, task_id: usize) {
        for d in &mut self.dendrons {
            d.consolidate_task(task_id);
        }
    }
}

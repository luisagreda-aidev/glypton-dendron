//! Epigenetic eps-LevinTS / PHS* search with guaranteed methylated cold MDL floor (`eps = 0.25`),
//! exact zero-cost methylated macro invariance, adversarial poisoning, and ConsensusGuardedModel.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::time::Instant;

use crate::epigenetic_macros::{EpigeneticMacroLib, WorldGateActivation};
use crate::evocausal_dsl::{
    catalog, schema_compat_templates, CompiledExample, CompiledWorld, Decoder, Outcome, SlotKind,
    SlotVal, StateProgram, N_SCHEMAS, N_TEMPLATES, SCHEMAS,
};
use crate::evocausal_features::extract_equivariant_features;

pub const MAX_RIVALS: usize = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EpigeneticSearchMode {
    /// Glypton 5.1 default: Brújula-Dendrón + Epigenetic / Apical Gated Macros + cold floor `eps`.
    Epigenetic,
    /// Ablation: all macros strictly methylated (`gate = 0`), pure primitives + compass + cold floor.
    EpigeneticNoMacros,
    /// Negative control: unmethylated fixed macros (bypasses epigenetic silencing & shunting).
    EpigeneticUnmethylatedFixed,
    /// Cold pure MDL search (`eps = 1.0`, 0 neural weights, 0 macros).
    ColdMdl,
    /// Adversarial compass + guided macro poisoning WITH cold floor `eps = 0.25`.
    PoisonedEpigenetic,
    /// Adversarial compass + guided macro poisoning WITHOUT cold floor (`eps = 0.0`).
    PoisonedNoEps,
}

impl EpigeneticSearchMode {
    pub fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "epigenetic" | "dendron_epigenetic" | "dendron_compass" | "evocausal" => {
                Ok(EpigeneticSearchMode::Epigenetic)
            }
            "epigenetic_no_macros" | "no_macros" => Ok(EpigeneticSearchMode::EpigeneticNoMacros),
            "epigenetic_unmethylated_fixed" | "unmethylated_fixed" => {
                Ok(EpigeneticSearchMode::EpigeneticUnmethylatedFixed)
            }
            "cold_mdl" => Ok(EpigeneticSearchMode::ColdMdl),
            "poisoned_epigenetic" | "poisoned_dendron" | "poisoned_evocausal" => {
                Ok(EpigeneticSearchMode::PoisonedEpigenetic)
            }
            "poisoned_no_eps" => Ok(EpigeneticSearchMode::PoisonedNoEps),
            other => Err(format!("Unknown epigenetic search mode '{}'", other)),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            EpigeneticSearchMode::Epigenetic => "epigenetic",
            EpigeneticSearchMode::EpigeneticNoMacros => "epigenetic_no_macros",
            EpigeneticSearchMode::EpigeneticUnmethylatedFixed => "epigenetic_unmethylated_fixed",
            EpigeneticSearchMode::ColdMdl => "cold_mdl",
            EpigeneticSearchMode::PoisonedEpigenetic => "poisoned_epigenetic",
            EpigeneticSearchMode::PoisonedNoEps => "poisoned_no_eps",
        }
    }

    pub fn is_poisoned(&self) -> bool {
        matches!(
            self,
            EpigeneticSearchMode::PoisonedEpigenetic | EpigeneticSearchMode::PoisonedNoEps
        )
    }

    pub fn uses_compass(&self) -> bool {
        !matches!(self, EpigeneticSearchMode::ColdMdl)
    }
}

#[derive(Debug, Clone)]
pub struct EpigeneticSearchConfig {
    pub budget: usize,
    pub eps_floor: f64,
    pub mode: EpigeneticSearchMode,
    pub noisy: bool,
}

impl Default for EpigeneticSearchConfig {
    fn default() -> Self {
        Self {
            budget: 240,
            eps_floor: 0.25,
            mode: EpigeneticSearchMode::Epigenetic,
            noisy: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct CompassScores {
    pub schema_logits: [f32; N_SCHEMAS],
    /// `[schema_idx][op_pos][template_idx]`
    pub op_logits: Vec<Vec<[f32; N_TEMPLATES]>>,
}

impl CompassScores {
    pub fn zero(n_ops: usize) -> Self {
        Self {
            schema_logits: [0.0; N_SCHEMAS],
            op_logits: vec![vec![[0.0; N_TEMPLATES]; n_ops]; N_SCHEMAS],
        }
    }

    /// Adversarially poisons compass logits WITHOUT reading any test labels.
    pub fn poisoned(&self) -> Self {
        let mut s_top = 0usize;
        let mut s_best = f32::NEG_INFINITY;
        for (s, &v) in self.schema_logits.iter().enumerate() {
            if v > s_best {
                s_best = v;
                s_top = s;
            }
        }
        let mut s_out = [0.0f32; N_SCHEMAS];
        for s in 0..N_SCHEMAS {
            s_out[s] = -4.0 * self.schema_logits[s];
        }
        s_out[s_top] -= 6.0;
        let top_has_val = matches!(s_top, 0 | 4 | 5 | 7);
        if top_has_val {
            s_out[3] += 6.0;
            s_out[6] += 5.5;
            s_out[2] += 4.5;
        } else {
            s_out[5] += 6.0;
            s_out[0] += 5.5;
            let decoy3 = if s_top != 2 { 2 } else { 4 };
            s_out[decoy3] += 5.0;
        }

        let n_ops = self.op_logits.first().map(|v| v.len()).unwrap_or(0);
        let mut op_out = vec![vec![[0.0f32; N_TEMPLATES]; n_ops]; N_SCHEMAS];
        for s in 0..N_SCHEMAS {
            let compat = schema_compat_templates(s);
            for p in 0..n_ops {
                let mut scored: Vec<(f32, usize)> = compat
                    .iter()
                    .copied()
                    .filter(|&t| t != 0)
                    .map(|t| (self.op_logits[s][p][t], t))
                    .collect();
                for &t in compat {
                    op_out[s][p][t] = -4.0 * self.op_logits[s][p][t];
                }
                op_out[s][p][0] += 6.0;
                scored.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                for &(_, t) in scored.iter().take(2) {
                    op_out[s][p][t] += 5.5;
                }
                for &(_, t) in scored.iter().rev().take(2) {
                    op_out[s][p][t] -= 4.0;
                }
            }
        }
        CompassScores {
            schema_logits: s_out,
            op_logits: op_out,
        }
    }
}

#[derive(Debug, Clone)]
pub struct CandidateModel {
    pub state_prog: StateProgram,
    pub decoder: Decoder,
    pub train_err: usize,
    pub val_err: usize,
    pub total_mdl: f32,
    pub total_score: f32,
    pub rank_found: usize,
}

impl CandidateModel {
    #[inline]
    pub fn predict(&self, ex: &CompiledExample, val_strings: &[String]) -> Outcome {
        let regs = self.state_prog.eval_compiled(ex);
        self.decoder.predict_fast(&regs, ex.q_arg_id, val_strings)
    }
}

#[derive(Debug, Clone)]
pub struct ConsensusGuardedModel {
    pub rivals: Vec<CandidateModel>,
}

impl ConsensusGuardedModel {
    pub fn predict(&self, ex: &CompiledExample, val_strings: &[String]) -> Outcome {
        if self.rivals.is_empty() {
            return Outcome::abstain();
        }
        let y0 = self.rivals[0].predict(ex, val_strings);
        if y0.is_abstain() {
            return Outcome::abstain();
        }
        for rival in &self.rivals[1..] {
            if rival.predict(ex, val_strings) != y0 {
                return Outcome::abstain();
            }
        }
        y0
    }
}

#[derive(Debug, Clone)]
pub struct EpigeneticSynthesizeResult {
    pub world_id: String,
    pub predictions: Vec<Outcome>,
    pub primary_program: String,
    pub primary_state_prog: Option<StateProgram>,
    pub ast_depth: u8,
    pub n_slots: u8,
    pub used_macro: bool,
    pub used_idiom_macro: bool,
    pub active_macros_count: usize,
    pub silenced_macros_count: usize,
    pub total_macros_count: usize,
    pub epigenetic_gate_max: f32,
    pub macro_ids_fired: Vec<String>,
    pub n_rivals: usize,
    pub train_err: usize,
    pub val_err: usize,
    pub first_solution_rank: Option<usize>,
    pub expansions_used: usize,
    pub guided_expansions: usize,
    pub cold_expansions: usize,
    pub cpu_ms: f64,
    pub abstained_count: usize,
}

// =============================================================================
// Exact k-best lazy program stream (identical to v5.0 for exact fairness!)
// =============================================================================

#[derive(Clone)]
struct HeapItem {
    score: f32,
    branch_id: usize,
    ranks: Vec<u16>,
}

impl PartialEq for HeapItem {
    fn eq(&self, other: &Self) -> bool {
        self.score.to_bits() == other.score.to_bits()
            && self.branch_id == other.branch_id
            && self.ranks == other.ranks
    }
}
impl Eq for HeapItem {}

impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        self.score
            .total_cmp(&other.score)
            .then_with(|| other.branch_id.cmp(&self.branch_id))
            .then_with(|| other.ranks.cmp(&self.ranks))
    }
}

struct StreamBranch {
    schema_idx: usize,
    ranked_ops: Vec<Vec<(f32, usize)>>,
}

struct ProgramStream {
    branches: Vec<StreamBranch>,
    heap: BinaryHeap<HeapItem>,
    visited: HashSet<(usize, Vec<u16>)>,
    n_ops: usize,
}

impl ProgramStream {
    fn new(
        n_ops: usize,
        schema_scores: &[f32; N_SCHEMAS],
        op_scores: &[Vec<[f32; N_TEMPLATES]>],
    ) -> Self {
        let mut branches = Vec::new();
        let mut heap = BinaryHeap::new();
        let mut visited = HashSet::new();

        if n_ops == 0 {
            return Self {
                branches,
                heap,
                visited,
                n_ops,
            };
        }

        let cat = catalog();
        let mut push_branch = |s_idx: usize, allowed_per_op: Vec<Vec<usize>>| {
            let mut ranked_ops = Vec::with_capacity(n_ops);
            for (p, allowed) in allowed_per_op.into_iter().enumerate() {
                if allowed.is_empty() {
                    return;
                }
                let mut lst: Vec<(f32, usize)> = allowed
                    .into_iter()
                    .map(|t| (op_scores[s_idx][p][t], t))
                    .collect();
                lst.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                ranked_ops.push(lst);
            }
            let init_score =
                schema_scores[s_idx] + ranked_ops.iter().map(|r| r[0].0).sum::<f32>();
            let b_id = branches.len();
            branches.push(StreamBranch {
                schema_idx: s_idx,
                ranked_ops,
            });
            let init_ranks = vec![0u16; n_ops];
            visited.insert((b_id, init_ranks.clone()));
            heap.push(HeapItem {
                score: init_score,
                branch_id: b_id,
                ranks: init_ranks,
            });
        };

        for s_idx in 0..N_SCHEMAS {
            let compat = schema_compat_templates(s_idx);
            let n_slots = SCHEMAS[s_idx].n_slots;
            if n_slots == 1 {
                for a0 in 0..n_ops {
                    let mut per_op = Vec::with_capacity(n_ops);
                    for p in 0..n_ops {
                        let allowed: Vec<usize> = compat
                            .iter()
                            .copied()
                            .filter(|&t| {
                                let w = cat[t].writes_mask;
                                if p < a0 {
                                    (w & 0b001) == 0
                                } else if p == a0 {
                                    (w & 0b001) != 0
                                } else {
                                    true
                                }
                            })
                            .collect();
                        per_op.push(allowed);
                    }
                    push_branch(s_idx, per_op);
                }
            } else if n_slots == 2 {
                if n_ops <= 6 {
                    for a0 in 0..n_ops {
                        for a1 in 0..n_ops {
                            let mut per_op = Vec::with_capacity(n_ops);
                            let mut ok = true;
                            for p in 0..n_ops {
                                let allowed: Vec<usize> = compat
                                    .iter()
                                    .copied()
                                    .filter(|&t| {
                                        let w = cat[t].writes_mask;
                                        let ok0 = if p < a0 {
                                            (w & 0b001) == 0
                                        } else if p == a0 {
                                            (w & 0b001) != 0
                                        } else {
                                            true
                                        };
                                        let ok1 = if p < a1 {
                                            (w & 0b010) == 0
                                        } else if p == a1 {
                                            (w & 0b010) != 0
                                        } else {
                                            true
                                        };
                                        ok0 && ok1
                                    })
                                    .collect();
                                if allowed.is_empty() {
                                    ok = false;
                                    break;
                                }
                                per_op.push(allowed);
                            }
                            if ok {
                                push_branch(s_idx, per_op);
                            }
                        }
                    }
                } else {
                    for a1 in 0..n_ops {
                        let mut per_op = Vec::with_capacity(n_ops);
                        for p in 0..n_ops {
                            let allowed: Vec<usize> = compat
                                .iter()
                                .copied()
                                .filter(|&t| {
                                    let w = cat[t].writes_mask;
                                    if p < a1 {
                                        (w & 0b010) == 0
                                    } else if p == a1 {
                                        (w & 0b010) != 0
                                    } else {
                                        true
                                    }
                                })
                                .collect();
                            per_op.push(allowed);
                        }
                        push_branch(s_idx, per_op);
                    }
                }
            } else if n_ops <= 5 {
                for a0 in 0..n_ops {
                    for a1 in 0..n_ops {
                        for a2 in 0..n_ops {
                            let mut per_op = Vec::with_capacity(n_ops);
                            let mut ok = true;
                            for p in 0..n_ops {
                                let allowed: Vec<usize> = compat
                                    .iter()
                                    .copied()
                                    .filter(|&t| {
                                        let w = cat[t].writes_mask;
                                        let ok0 = if p < a0 {
                                            (w & 0b001) == 0
                                        } else if p == a0 {
                                            (w & 0b001) != 0
                                        } else {
                                            true
                                        };
                                        let ok1 = if p < a1 {
                                            (w & 0b010) == 0
                                        } else if p == a1 {
                                            (w & 0b010) != 0
                                        } else {
                                            true
                                        };
                                        let ok2 = if p < a2 {
                                            (w & 0b100) == 0
                                        } else if p == a2 {
                                            (w & 0b100) != 0
                                        } else {
                                            true
                                        };
                                        ok0 && ok1 && ok2
                                    })
                                    .collect();
                                if allowed.is_empty() {
                                    ok = false;
                                    break;
                                }
                                per_op.push(allowed);
                            }
                            if ok {
                                push_branch(s_idx, per_op);
                            }
                        }
                    }
                }
            } else {
                for a1 in 0..n_ops {
                    for a2 in 0..n_ops {
                        let mut per_op = Vec::with_capacity(n_ops);
                        let mut ok = true;
                        for p in 0..n_ops {
                            let allowed: Vec<usize> = compat
                                .iter()
                                .copied()
                                .filter(|&t| {
                                    let w = cat[t].writes_mask;
                                    let ok1 = if p < a1 {
                                        (w & 0b010) == 0
                                    } else if p == a1 {
                                        (w & 0b010) != 0
                                    } else {
                                        true
                                    };
                                    let ok2 = if p < a2 {
                                        (w & 0b100) == 0
                                    } else if p == a2 {
                                        (w & 0b100) != 0
                                    } else {
                                        true
                                    };
                                    ok1 && ok2
                                })
                                .collect();
                            if allowed.is_empty() {
                                ok = false;
                                break;
                            }
                            per_op.push(allowed);
                        }
                        if ok {
                            push_branch(s_idx, per_op);
                        }
                    }
                }
            }
        }

        Self {
            branches,
            heap,
            visited,
            n_ops,
        }
    }

    fn next_program(&mut self) -> Option<StateProgram> {
        let cat = catalog();
        while let Some(item) = self.heap.pop() {
            let b_id = item.branch_id;
            let s_idx = self.branches[b_id].schema_idx;
            let mut op_templates = Vec::with_capacity(self.n_ops);
            let mut w_mask = 0u8;
            for p in 0..self.n_ops {
                let t = self.branches[b_id].ranked_ops[p][item.ranks[p] as usize].1;
                w_mask |= cat[t].writes_mask;
                op_templates.push(t);
            }

            for p in 0..self.n_ops {
                let cur_r = item.ranks[p] as usize;
                let nxt_r = cur_r + 1;
                if nxt_r < self.branches[b_id].ranked_ops[p].len() {
                    let mut nxt_ranks = item.ranks.clone();
                    nxt_ranks[p] = nxt_r as u16;
                    if self.visited.insert((b_id, nxt_ranks.clone())) {
                        let old_sc = self.branches[b_id].ranked_ops[p][cur_r].0;
                        let new_sc = self.branches[b_id].ranked_ops[p][nxt_r].0;
                        self.heap.push(HeapItem {
                            score: item.score - old_sc + new_sc,
                            branch_id: b_id,
                            ranks: nxt_ranks,
                        });
                    }
                }
            }

            if w_mask == SCHEMAS[s_idx].full_writes_mask() {
                return Some(StateProgram {
                    schema_idx: s_idx,
                    op_templates,
                });
            }
        }
        None
    }
}

// =============================================================================
// Scoring tables: Cold Pure MDL + Epigenetically Gated LevinTS
// =============================================================================

fn softmax_slice(logits: &[f32]) -> Vec<f32> {
    let mut m = f32::NEG_INFINITY;
    for &v in logits {
        if v > m {
            m = v;
        }
    }
    let mut exps = Vec::with_capacity(logits.len());
    let mut z = 0.0f32;
    for &v in logits {
        let e = (v - m).clamp(-40.0, 40.0).exp();
        exps.push(e);
        z += e;
    }
    let inv = 1.0 / z.max(1e-12);
    for e in &mut exps {
        *e *= inv;
    }
    exps
}

/// Pure base MDL scores (100% methylated: ZERO macro influence, ZERO compass weights).
pub fn build_cold_scores_pure(n_ops: usize) -> ([f32; N_SCHEMAS], Vec<Vec<[f32; N_TEMPLATES]>>) {
    let cat = catalog();
    let mut s_sc = [0.0f32; N_SCHEMAS];
    for s in 0..N_SCHEMAS {
        s_sc[s] = -SCHEMAS[s].mdl_bits;
    }
    let mut base_t = [0.0f32; N_TEMPLATES];
    for t in 0..N_TEMPLATES {
        base_t[t] = -cat[t].base_mdl;
    }
    let op_sc = vec![vec![base_t; n_ops]; N_SCHEMAS];
    (s_sc, op_sc)
}

/// Epigenetically gated LevinTS scoring table.
/// INVARIANT: When `gates.is_all_methylated()`, returns BIT-FOR-BIT identical scores to pure primitives!
pub fn build_levints_scores_epigenetic(
    n_ops: usize,
    compass_scores: &CompassScores,
    eps_mix: f32,
    gates: &WorldGateActivation,
) -> ([f32; N_SCHEMAS], Vec<Vec<[f32; N_TEMPLATES]>>) {
    const T_MDL: f32 = 3.5;
    let eps = eps_mix.clamp(0.0, 1.0);
    let all_meth = gates.is_all_methylated();

    let s_logits_adj: [f32; N_SCHEMAS] = if all_meth {
        compass_scores.schema_logits
    } else {
        std::array::from_fn(|s| compass_scores.schema_logits[s] + gates.schema_lift[s])
    };

    let pi_cmp_s = softmax_slice(&s_logits_adj);
    let mdl_s_logits: [f32; N_SCHEMAS] = std::array::from_fn(|s| -SCHEMAS[s].mdl_bits / T_MDL);
    let pi_mdl_s = softmax_slice(&mdl_s_logits);

    let mut s_sc = [0.0f32; N_SCHEMAS];
    for s in 0..N_SCHEMAS {
        let pi_mix = ((1.0 - eps) * pi_cmp_s[s] + eps * pi_mdl_s[s]).max(1e-9);
        s_sc[s] = pi_mix.ln();
    }

    let mut op_sc = vec![vec![[f32::NEG_INFINITY; N_TEMPLATES]; n_ops]; N_SCHEMAS];
    for s in 0..N_SCHEMAS {
        let compat = schema_compat_templates(s);
        for p in 0..n_ops {
            let mdl_vals: Vec<f32> = compat
                .iter()
                .map(|&t| -gates.effective_mdl(s, p, t) / T_MDL)
                .collect();
            let pi_mdl_t = softmax_slice(&mdl_vals);

            let cmp_vals: Vec<f32> = compat
                .iter()
                .map(|&t| compass_scores.op_logits[s][p][t] + gates.logit_boost(s, p, t))
                .collect();
            let pi_cmp_t = softmax_slice(&cmp_vals);

            for (idx_c, &t) in compat.iter().enumerate() {
                let pi_mix = ((1.0 - eps) * pi_cmp_t[idx_c] + eps * pi_mdl_t[idx_c]).max(1e-9);
                let depth_cost = gates.effective_depth_cost(s, p, t);
                op_sc[s][p][t] = pi_mix.ln() - depth_cost.ln();
            }
        }
    }

    (s_sc, op_sc)
}

// =============================================================================
// Decoder Synthesis + Deterministic / Noisy Evaluation (identical to v5.0!)
// =============================================================================

fn enumerate_parametric_decoders(schema_idx: usize, train_outcomes: &[Outcome]) -> Vec<Decoder> {
    let sc = &SCHEMAS[schema_idx];
    let mut decs = Vec::with_capacity(48);

    for s in 0..sc.n_slots {
        let su = s as u8;
        decs.push(Decoder::ReadSlot(su));
        match sc.slots[s].kind {
            SlotKind::Val => {
                decs.push(Decoder::EqSlotQArg(su));
            }
            SlotKind::Int => {
                for k in 1..=5 {
                    decs.push(Decoder::GeSlotConst(su, k));
                }
                for c in 0..=4 {
                    decs.push(Decoder::EqSlotConst(su, c));
                }
            }
        }
    }

    for s1 in 0..sc.n_slots {
        if sc.slots[s1].kind != SlotKind::Int {
            continue;
        }
        for s2 in (s1 + 1)..sc.n_slots {
            if sc.slots[s2].kind != SlotKind::Int {
                continue;
            }
            decs.push(Decoder::XorSlots(s1 as u8, s2 as u8));
            for k1 in 1..=3 {
                for k2 in 1..=3 {
                    decs.push(Decoder::AndGeSlots(s1 as u8, k1, s2 as u8, k2));
                }
            }
        }
    }

    for y in train_outcomes {
        decs.push(Decoder::Const(y.clone()));
    }

    decs
}

fn try_build_table_decoder_deterministic(
    slot_idx: u8,
    train_regs: &[[SlotVal; 3]],
    train: &[CompiledExample],
) -> Option<Decoder> {
    let mut map: Vec<(SlotVal, Outcome)> = Vec::new();
    for (regs, ex) in train_regs.iter().zip(train.iter()) {
        let Some(ref y) = ex.y else { continue };
        let sv = regs[slot_idx as usize];
        if let Some((_, existing_y)) = map.iter().find(|(k, _)| *k == sv) {
            if existing_y != y {
                return None;
            }
        } else {
            if map.len() >= 6 {
                return None;
            }
            map.push((sv, y.clone()));
        }
    }
    if map.is_empty() {
        return None;
    }
    map.sort_by(|a, b| a.0.cmp(&b.0));
    Some(Decoder::Table(slot_idx, map))
}

fn try_build_table_decoder_noisy(
    slot_idx: u8,
    train_regs: &[[SlotVal; 3]],
    train: &[CompiledExample],
) -> Option<Decoder> {
    let mut buckets: HashMap<SlotVal, HashMap<&Outcome, usize>> = HashMap::new();
    for (regs, ex) in train_regs.iter().zip(train.iter()) {
        let Some(ref y) = ex.y else { continue };
        let sv = regs[slot_idx as usize];
        if !buckets.contains_key(&sv) && buckets.len() >= 6 {
            return None;
        }
        *buckets.entry(sv).or_default().entry(y).or_insert(0) += 1;
    }
    if buckets.is_empty() {
        return None;
    }
    let mut map: Vec<(SlotVal, Outcome)> = buckets
        .into_iter()
        .map(|(sv, counts)| {
            let best_y = counts
                .into_iter()
                .max_by(|a, b| a.1.cmp(&b.1).then_with(|| b.0.cmp(a.0)))
                .unwrap()
                .0
                .clone();
            (sv, best_y)
        })
        .collect();
    map.sort_by(|a, b| a.0.cmp(&b.0));
    Some(Decoder::Table(slot_idx, map))
}

#[inline]
fn count_errors_early_exit(
    dec: &Decoder,
    regs_list: &[[SlotVal; 3]],
    exs: &[CompiledExample],
    val_strings: &[String],
) -> usize {
    for (regs, ex) in regs_list.iter().zip(exs.iter()) {
        if let Some(ref y) = ex.y {
            if dec.predict_fast(regs, ex.q_arg_id, val_strings) != *y {
                return 1;
            }
        }
    }
    0
}

#[inline]
fn count_errors_full(
    dec: &Decoder,
    regs_list: &[[SlotVal; 3]],
    exs: &[CompiledExample],
    val_strings: &[String],
) -> usize {
    let mut errs = 0usize;
    for (regs, ex) in regs_list.iter().zip(exs.iter()) {
        if let Some(ref y) = ex.y {
            if dec.predict_fast(regs, ex.q_arg_id, val_strings) != *y {
                errs += 1;
            }
        }
    }
    errs
}

#[inline]
fn bernoulli_nll_bits(errs: usize, n: usize) -> f32 {
    const BIT_ERR: f32 = 3.321928;
    const BIT_OK: f32 = 0.152003;
    (errs as f32) * BIT_ERR + (n.saturating_sub(errs) as f32) * BIT_OK
}

/// Core Glypton 5.1 synthesis engine with Epigenetic/Apical Gated Macros + cold MDL floor (`eps=0.25`)
/// + deterministic verification + diverse rival collection + ConsensusGuardedModel.
pub fn synthesize_epigenetic(
    world: &CompiledWorld,
    scores: Option<&CompassScores>,
    macros: &EpigeneticMacroLib,
    cfg: &EpigeneticSearchConfig,
    enabled_mask: Option<&[bool]>,
) -> EpigeneticSynthesizeResult {
    let t0 = Instant::now();
    let n_ops = world.ops_sorted.len();
    let n_train = world.train.len();
    let n_val = world.val.len();
    let total_macros = macros.entries.len();

    if n_ops == 0 || n_train == 0 || cfg.budget == 0 {
        let predictions = vec![Outcome::abstain(); world.test.len()];
        return EpigeneticSynthesizeResult {
            world_id: world.world_id.clone(),
            abstained_count: predictions.len(),
            predictions,
            primary_program: "ABSTAIN".to_string(),
            primary_state_prog: None,
            ast_depth: 0,
            n_slots: 0,
            used_macro: false,
            used_idiom_macro: false,
            active_macros_count: 0,
            silenced_macros_count: total_macros,
            total_macros_count: total_macros,
            epigenetic_gate_max: 0.0,
            macro_ids_fired: Vec::new(),
            n_rivals: 0,
            train_err: n_train,
            val_err: n_val,
            first_solution_rank: None,
            expansions_used: 0,
            guided_expansions: 0,
            cold_expansions: 0,
            cpu_ms: t0.elapsed().as_secs_f64() * 1000.0,
        };
    }

    let mut train_outcomes: Vec<Outcome> = Vec::new();
    let mut outcome_counts: HashMap<&Outcome, usize> = HashMap::new();
    for ex in &world.train {
        if let Some(ref y) = ex.y {
            *outcome_counts.entry(y).or_insert(0) += 1;
            if !train_outcomes.contains(y) {
                train_outcomes.push(y.clone());
            }
        }
    }
    train_outcomes.sort();
    let n_outs = train_outcomes.len().max(2);
    let max_class_count = outcome_counts.values().copied().max().unwrap_or(0);
    let majority_train_err_rate = 1.0 - (max_class_count as f32 / n_train.max(1) as f32);

    let param_decs_by_schema: [Vec<Decoder>; N_SCHEMAS] =
        std::array::from_fn(|s| enumerate_parametric_decoders(s, &train_outcomes));

    let effective_eps = match cfg.mode {
        EpigeneticSearchMode::ColdMdl => 1.0,
        EpigeneticSearchMode::PoisonedNoEps => 0.0,
        EpigeneticSearchMode::Epigenetic
        | EpigeneticSearchMode::EpigeneticNoMacros
        | EpigeneticSearchMode::EpigeneticUnmethylatedFixed
        | EpigeneticSearchMode::PoisonedEpigenetic => cfg.eps_floor.clamp(0.0, 1.0),
    };

    let cold_quota = if cfg.mode == EpigeneticSearchMode::ColdMdl {
        cfg.budget
    } else if effective_eps <= 0.0 {
        0
    } else {
        ((cfg.budget as f64 * effective_eps).ceil() as usize).min(cfg.budget)
    };
    let guided_quota = cfg.budget.saturating_sub(cold_quota);

    // Cold stream: ALWAYS 100% methylated (pure base MDL, ZERO compass/macro dependence!)
    let (cold_s, cold_op) = build_cold_scores_pure(n_ops);
    let mut cold_stream = ProgramStream::new(n_ops, &cold_s, &cold_op);

    // Resolve compass scores and epigenetic chromatin gates
    let default_zero = CompassScores::zero(n_ops);
    let raw_scores = scores.unwrap_or(&default_zero);
    let active_scores = if cfg.mode.is_poisoned() {
        raw_scores.poisoned()
    } else {
        raw_scores.clone()
    };

    let gates = match cfg.mode {
        EpigeneticSearchMode::ColdMdl | EpigeneticSearchMode::EpigeneticNoMacros => {
            WorldGateActivation::all_methylated(total_macros, macros.count_unlocked())
        }
        EpigeneticSearchMode::Epigenetic => {
            let (world_ctx, phi_ops) = extract_equivariant_features(world);
            macros.evaluate_world_gates(&world_ctx, &phi_ops, &active_scores, enabled_mask, false)
        }
        EpigeneticSearchMode::EpigeneticUnmethylatedFixed => {
            let (world_ctx, phi_ops) = extract_equivariant_features(world);
            macros.evaluate_world_gates(&world_ctx, &phi_ops, &active_scores, enabled_mask, true)
        }
        EpigeneticSearchMode::PoisonedEpigenetic | EpigeneticSearchMode::PoisonedNoEps => {
            // Fair adversarial poisoning: evaluate gates against the POISONED compass scores!
            let (world_ctx, phi_ops) = extract_equivariant_features(world);
            macros.evaluate_world_gates(&world_ctx, &phi_ops, &active_scores, enabled_mask, false)
        }
    };

    // Bounded 1:1 interleaved epigenetic burst (`Q_macro <= min(100, guided_quota / 2)`):
    //   - When `gates.is_all_methylated()`: `macro_burst_quota == 0` -> BIT-FOR-BIT identical to SIN macros!
    //   - When `gate > 0`: CompositeIdioms fire first (<= 6 steps), then epigenetic_stream interleaves
    //     1:1 with uncorrupted primary guided_stream up to `macro_burst_quota <= 100` (giving deep ASTs
    //     up to 33/90/100 focused steps at bud=90/240/1000 while preserving >= 650 uncorrupted guided
    //     expansions at bud=1000 so false fires can NEVER collapse high-budget search!).
    let is_unmeth_negctrl = cfg.mode == EpigeneticSearchMode::EpigeneticUnmethylatedFixed;
    let use_epigenetic_burst =
        guided_quota > 0 && !is_unmeth_negctrl && !gates.is_all_methylated();

    let macro_burst_quota: usize = if use_epigenetic_burst {
        (guided_quota / 2).min(100).min(guided_quota)
    } else {
        0
    };

    let mut idiom_queue: Vec<StateProgram> = if guided_quota > 0 && !gates.idiom_proposals.is_empty()
    {
        let cap = if is_unmeth_negctrl {
            guided_quota.min(gates.idiom_proposals.len())
        } else {
            gates.idiom_proposals.len().min(macro_burst_quota.min(6))
        };
        gates
            .idiom_proposals
            .iter()
            .take(cap)
            .map(|id| id.program.clone())
            .collect()
    } else {
        Vec::new()
    };
    let mut idiom_cursor = 0usize;

    let mut epigenetic_stream = if use_epigenetic_burst {
        let (e_s, e_op) =
            build_levints_scores_epigenetic(n_ops, &active_scores, effective_eps as f32, &gates);
        Some(ProgramStream::new(n_ops, &e_s, &e_op))
    } else {
        None
    };

    let mut guided_stream = if guided_quota > 0 {
        let base_gates = if is_unmeth_negctrl {
            gates.clone()
        } else {
            WorldGateActivation::all_methylated(total_macros, macros.count_unlocked())
        };
        let (g_s, g_op) = build_levints_scores_epigenetic(
            n_ops,
            &active_scores,
            effective_eps as f32,
            &base_gates,
        );
        Some(ProgramStream::new(n_ops, &g_s, &g_op))
    } else {
        None
    };

    let mut seen: HashSet<StateProgram> = HashSet::with_capacity(cfg.budget * 2);
    let mut train_regs: Vec<[SlotVal; 3]> = vec![[SlotVal::Int(0); 3]; n_train];
    let mut val_regs: Vec<[SlotVal; 3]> = vec![[SlotVal::Int(0); 3]; n_val];

    let mut survivors: Vec<CandidateModel> = Vec::new();
    let mut first_solution_rank: Option<usize> = None;
    let mut expansions_used = 0usize;
    let mut guided_expansions = 0usize;
    let mut macro_burst_used = 0usize;
    let mut base_guided_used = 0usize;
    let mut cold_expansions = 0usize;
    let mut guided_exhausted = guided_stream.is_none();
    let mut cold_exhausted = cold_quota == 0;

    while expansions_used < cfg.budget {
        if guided_exhausted && cold_exhausted {
            break;
        }
        let want_cold = if cold_exhausted {
            false
        } else if guided_exhausted || guided_expansions >= guided_quota {
            true
        } else if cold_expansions >= cold_quota {
            false
        } else {
            cold_expansions * guided_quota < guided_expansions * cold_quota
        };

        let next_prog = if want_cold {
            let mut found = None;
            while let Some(p) = cold_stream.next_program() {
                if seen.insert(p.clone()) {
                    found = Some((p, true));
                    break;
                }
            }
            if found.is_none() {
                cold_exhausted = true;
            }
            found
        } else {
            let mut found = None;
            // 1. Drain bounded demethylated composite idiom proposals (0 when methylated!)
            while idiom_cursor < idiom_queue.len() {
                let p = std::mem::replace(
                    &mut idiom_queue[idiom_cursor],
                    StateProgram {
                        schema_idx: 0,
                        op_templates: Vec::new(),
                    },
                );
                idiom_cursor += 1;
                if seen.insert(p.clone()) {
                    macro_burst_used += 1;
                    found = Some((p, false));
                    break;
                }
            }
            // 2. Interleave 1:1 between epigenetic_stream (capped at macro_burst_quota) and
            //    uncorrupted primary guided_stream (when macro_burst_quota == 0, pure guided_stream!)
            let prefer_epi =
                macro_burst_used < macro_burst_quota && macro_burst_used <= base_guided_used;
            if found.is_none() && prefer_epi {
                if let Some(ref mut es) = epigenetic_stream {
                    while let Some(p) = es.next_program() {
                        if seen.insert(p.clone()) {
                            macro_burst_used += 1;
                            found = Some((p, false));
                            break;
                        }
                    }
                }
            }
            if found.is_none() {
                if let Some(ref mut gs) = guided_stream {
                    while let Some(p) = gs.next_program() {
                        if seen.insert(p.clone()) {
                            base_guided_used += 1;
                            found = Some((p, false));
                            break;
                        }
                    }
                }
            }
            // Fallback to epigenetic_stream if guided_stream ran out early
            if found.is_none() && macro_burst_used < macro_burst_quota {
                if let Some(ref mut es) = epigenetic_stream {
                    while let Some(p) = es.next_program() {
                        if seen.insert(p.clone()) {
                            macro_burst_used += 1;
                            found = Some((p, false));
                            break;
                        }
                    }
                }
            }
            if found.is_none() {
                guided_exhausted = true;
            }
            found
        };

        let Some((sp, is_cold)) = next_prog else {
            continue;
        };

        expansions_used += 1;
        if is_cold {
            cold_expansions += 1;
        } else {
            guided_expansions += 1;
        }

        for (slot_buf, ex) in train_regs.iter_mut().zip(world.train.iter()) {
            *slot_buf = sp.eval_compiled(ex);
        }

        // Preserve exact Occam's Razor base MDL in deterministic rival consensus (`select_diverse_rivals`)
        // so macros accelerate discovery in the guided stream without ever distorting rival safety!
        let sp_eff_mdl = if cfg.mode == EpigeneticSearchMode::EpigeneticUnmethylatedFixed {
            gates.program_effective_mdl(&sp)
        } else {
            sp.base_mdl()
        };
        let n_slots = SCHEMAS[sp.schema_idx].n_slots;

        if !cfg.noisy {
            let mut param_train_ok: Vec<(Decoder, f32)> = Vec::new();
            for dec in &param_decs_by_schema[sp.schema_idx] {
                if count_errors_early_exit(dec, &train_regs, &world.train, &world.val_strings) == 0
                {
                    let d_mdl = dec.mdl_bits(n_slots, n_outs);
                    param_train_ok.push((dec.clone(), d_mdl));
                }
            }

            if !param_train_ok.is_empty() {
                for (slot_buf, ex) in val_regs.iter_mut().zip(world.val.iter()) {
                    *slot_buf = sp.eval_compiled(ex);
                }
                param_train_ok.sort_by(|a, b| a.1.total_cmp(&b.1));
                let mut added_for_sp = 0usize;
                let mut seen_kinds: u16 = 0;
                for (dec, d_mdl) in param_train_ok {
                    if count_errors_early_exit(&dec, &val_regs, &world.val, &world.val_strings) == 0
                    {
                        let tag_bit = 1u16 << dec.kind_tag();
                        if (seen_kinds & tag_bit) != 0 && added_for_sp >= 1 {
                            continue;
                        }
                        seen_kinds |= tag_bit;
                        added_for_sp += 1;
                        if first_solution_rank.is_none() {
                            first_solution_rank = Some(expansions_used);
                        }
                        let tot = sp_eff_mdl + d_mdl;
                        survivors.push(CandidateModel {
                            state_prog: sp.clone(),
                            decoder: dec,
                            train_err: 0,
                            val_err: 0,
                            total_mdl: tot,
                            total_score: tot,
                            rank_found: expansions_used,
                        });
                        if added_for_sp >= 2 {
                            break;
                        }
                    }
                }
            } else {
                let mut val_encoded = false;
                for s in 0..n_slots {
                    if let Some(tbl_dec) =
                        try_build_table_decoder_deterministic(s as u8, &train_regs, &world.train)
                    {
                        if !val_encoded {
                            for (slot_buf, ex) in val_regs.iter_mut().zip(world.val.iter()) {
                                *slot_buf = sp.eval_compiled(ex);
                            }
                            val_encoded = true;
                        }
                        if count_errors_early_exit(
                            &tbl_dec,
                            &val_regs,
                            &world.val,
                            &world.val_strings,
                        ) == 0
                        {
                            if first_solution_rank.is_none() {
                                first_solution_rank = Some(expansions_used);
                            }
                            let d_mdl = tbl_dec.mdl_bits(n_slots, n_outs);
                            let tot = sp_eff_mdl + d_mdl;
                            survivors.push(CandidateModel {
                                state_prog: sp.clone(),
                                decoder: tbl_dec,
                                train_err: 0,
                                val_err: 0,
                                total_mdl: tot,
                                total_score: tot,
                                rank_found: expansions_used,
                            });
                            break;
                        }
                    }
                }
            }
        } else {
            let mut best_dec: Option<(Decoder, usize, f32)> = None;
            for dec in &param_decs_by_schema[sp.schema_idx] {
                let t_err = count_errors_full(dec, &train_regs, &world.train, &world.val_strings);
                let d_mdl = dec.mdl_bits(n_slots, n_outs);
                let sc = bernoulli_nll_bits(t_err, n_train) + d_mdl;
                if best_dec.as_ref().map(|b| sc < b.2).unwrap_or(true) {
                    best_dec = Some((dec.clone(), t_err, sc));
                }
            }
            let best_t_rate = best_dec
                .as_ref()
                .map(|b| b.1 as f32 / n_train.max(1) as f32)
                .unwrap_or(1.0);
            if best_t_rate > 0.22 {
                for s in 0..n_slots {
                    if let Some(tbl_dec) =
                        try_build_table_decoder_noisy(s as u8, &train_regs, &world.train)
                    {
                        let t_err = count_errors_full(
                            &tbl_dec,
                            &train_regs,
                            &world.train,
                            &world.val_strings,
                        );
                        let d_mdl = tbl_dec.mdl_bits(n_slots, n_outs);
                        let sc = bernoulli_nll_bits(t_err, n_train) + d_mdl;
                        if best_dec.as_ref().map(|b| sc < b.2).unwrap_or(true) {
                            best_dec = Some((tbl_dec, t_err, sc));
                        }
                    }
                }
            }

            if let Some((dec, t_err, _)) = best_dec {
                let t_rate = t_err as f32 / n_train.max(1) as f32;
                if t_rate <= 0.26 {
                    for (slot_buf, ex) in val_regs.iter_mut().zip(world.val.iter()) {
                        *slot_buf = sp.eval_compiled(ex);
                    }
                    let v_err = count_errors_full(&dec, &val_regs, &world.val, &world.val_strings);
                    let v_rate = if n_val > 0 {
                        v_err as f32 / n_val as f32
                    } else {
                        t_rate
                    };
                    let tot_rate = (t_err + v_err) as f32 / (n_train + n_val).max(1) as f32;
                    if v_rate <= 0.25 && tot_rate <= 0.23 {
                        let d_mdl = dec.mdl_bits(n_slots, n_outs);
                        let tot_mdl = sp_eff_mdl + d_mdl;
                        let tot_score =
                            bernoulli_nll_bits(t_err + v_err, n_train + n_val) + tot_mdl;
                        if first_solution_rank.is_none() {
                            first_solution_rank = Some(expansions_used);
                        }
                        survivors.push(CandidateModel {
                            state_prog: sp,
                            decoder: dec,
                            train_err: t_err,
                            val_err: v_err,
                            total_mdl: tot_mdl,
                            total_score: tot_score,
                            rank_found: expansions_used,
                        });
                    }
                }
            }
        }
    }

    let rivals =
        select_diverse_rivals(survivors, cfg.noisy, n_train, n_val, majority_train_err_rate);
    let guarded = ConsensusGuardedModel {
        rivals: rivals.clone(),
    };
    let predictions: Vec<Outcome> = world
        .test
        .iter()
        .map(|ex| guarded.predict(ex, &world.val_strings))
        .collect();
    let abstained_count = predictions.iter().filter(|p| p.is_abstain()).count();

    let (
        primary_program,
        primary_state_prog,
        ast_depth,
        n_slots,
        used_macro,
        used_idiom_macro,
        train_err,
        val_err,
    ) = if let Some(p) = rivals.first() {
        let prog_str = format!(
            "{} | {}",
            p.state_prog.pretty(&world.ops_sorted),
            p.decoder.pretty()
        );
        (
            prog_str,
            Some(p.state_prog.clone()),
            p.state_prog.max_ast_depth(),
            SCHEMAS[p.state_prog.schema_idx].n_slots as u8,
            gates.program_used_epigenetic_macro(&p.state_prog),
            gates.program_used_idiom(&p.state_prog),
            p.train_err,
            p.val_err,
        )
    } else {
        (
            "ABSTAIN".to_string(),
            None,
            0,
            0,
            false,
            false,
            n_train,
            n_val,
        )
    };

    EpigeneticSynthesizeResult {
        world_id: world.world_id.clone(),
        predictions,
        primary_program,
        primary_state_prog,
        ast_depth,
        n_slots,
        used_macro,
        used_idiom_macro,
        active_macros_count: gates.active_count(),
        silenced_macros_count: gates.silenced_macros,
        total_macros_count: gates.total_macros,
        epigenetic_gate_max: gates.max_gate,
        macro_ids_fired: gates.fired_macro_ids(),
        n_rivals: rivals.len(),
        train_err,
        val_err,
        first_solution_rank,
        expansions_used,
        guided_expansions,
        cold_expansions,
        cpu_ms: t0.elapsed().as_secs_f64() * 1000.0,
        abstained_count,
    }
}

fn select_diverse_rivals(
    mut survivors: Vec<CandidateModel>,
    noisy: bool,
    n_train: usize,
    n_val: usize,
    majority_train_err_rate: f32,
) -> Vec<CandidateModel> {
    if survivors.is_empty() {
        return Vec::new();
    }

    survivors.sort_by(|a, b| {
        a.total_score
            .total_cmp(&b.total_score)
            .then_with(|| a.total_mdl.total_cmp(&b.total_mdl))
            .then_with(|| a.state_prog.schema_idx.cmp(&b.state_prog.schema_idx))
            .then_with(|| a.rank_found.cmp(&b.rank_found))
    });

    if !noisy {
        let has_clean_param = survivors
            .iter()
            .any(|s| !s.decoder.is_table() && !matches!(s.decoder, Decoder::Const(_)));
        if has_clean_param {
            survivors.retain(|s| !s.decoder.is_table());
        }
    } else {
        let best = &survivors[0];
        let best_rate = (best.train_err + best.val_err) as f32 / (n_train + n_val).max(1) as f32;
        if majority_train_err_rate >= 0.25 && best_rate > majority_train_err_rate - 0.06 {
            return Vec::new();
        }
    }

    if survivors.is_empty() {
        return Vec::new();
    }

    let best_sc = survivors[0].total_score;
    let band = if noisy { 3.5 } else { 9.0 };
    let eligible: Vec<CandidateModel> = survivors
        .into_iter()
        .filter(|s| s.total_score <= best_sc + band)
        .collect();

    let mut chosen: Vec<CandidateModel> = Vec::with_capacity(MAX_RIVALS);
    let mut chosen_idx: Vec<bool> = vec![false; eligible.len()];
    let mut seen_buckets: HashSet<(usize, u8)> = HashSet::new();

    for (i, cand) in eligible.iter().enumerate() {
        let bucket = (cand.state_prog.schema_idx, cand.decoder.kind_tag());
        if i == 0 || seen_buckets.insert(bucket) {
            chosen.push(cand.clone());
            chosen_idx[i] = true;
            if chosen.len() >= MAX_RIVALS {
                break;
            }
        }
    }

    if chosen.len() < MAX_RIVALS {
        for (i, cand) in eligible.iter().enumerate() {
            if !chosen_idx[i] {
                chosen.push(cand.clone());
                if chosen.len() >= MAX_RIVALS {
                    break;
                }
            }
        }
    }

    chosen.sort_by(|a, b| {
        a.total_score
            .total_cmp(&b.total_score)
            .then_with(|| a.total_mdl.total_cmp(&b.total_mdl))
    });
    chosen
}

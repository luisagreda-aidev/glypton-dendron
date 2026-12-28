//! eps-LevinTS / PHS* search with guaranteed cold MDL floor, adversarial compass poisoning,
//! deterministic verification filter, diverse rival collection, and ConsensusGuardedModel.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::time::Instant;

use crate::evocausal_dsl::{
    catalog, schema_compat_templates, CompiledExample, CompiledWorld, Decoder, MacroLib, Outcome,
    SlotKind, SlotVal, StateProgram, N_SCHEMAS, N_TEMPLATES, SCHEMAS,
};

pub const MAX_RIVALS: usize = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SearchMode {
    EvoCausal,
    ColdMdl,
    BestFirstNoEps,
    PoisonedEvoCausal,
    PoisonedNoEps,
}

impl SearchMode {
    pub fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "evocausal" => Ok(SearchMode::EvoCausal),
            "cold_mdl" => Ok(SearchMode::ColdMdl),
            "best_first_no_eps" => Ok(SearchMode::BestFirstNoEps),
            "poisoned_evocausal" => Ok(SearchMode::PoisonedEvoCausal),
            "poisoned_no_eps" => Ok(SearchMode::PoisonedNoEps),
            other => Err(format!("Unknown search mode '{}'", other)),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            SearchMode::EvoCausal => "evocausal",
            SearchMode::ColdMdl => "cold_mdl",
            SearchMode::BestFirstNoEps => "best_first_no_eps",
            SearchMode::PoisonedEvoCausal => "poisoned_evocausal",
            SearchMode::PoisonedNoEps => "poisoned_no_eps",
        }
    }

    pub fn is_poisoned(&self) -> bool {
        matches!(self, SearchMode::PoisonedEvoCausal | SearchMode::PoisonedNoEps)
    }

    pub fn uses_compass(&self) -> bool {
        !matches!(self, SearchMode::ColdMdl)
    }
}

#[derive(Debug, Clone)]
pub struct SearchConfig {
    pub budget: usize,
    pub eps_floor: f64,
    pub mode: SearchMode,
    pub use_macros: bool,
    pub noisy: bool,
}

impl Default for SearchConfig {
    fn default() -> Self {
        Self {
            budget: 240,
            eps_floor: 0.25,
            mode: SearchMode::EvoCausal,
            use_macros: true,
            noisy: false,
        }
    }
}

/// Raw logits produced by the neural compass for a given world (blind to test labels).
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

    /// Adversarially poisons compass logits WITHOUT looking at any test labels:
    /// inverts sign (`-4.0 * logits`) and injects strong `+6.0` bias toward wrong schemas and
    /// `NO_OP`/lowest-scoring templates.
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
        // Actively suppress s_top and bias toward opposite-kind wrong schemas (zero access to test labels)
        s_out[s_top] -= 6.0;
        let top_has_val = matches!(s_top, 0 | 4 | 5 | 7);
        if top_has_val {
            s_out[3] += 6.0; // S2_INT_INT_KEY
            s_out[6] += 5.5; // S3_INT_INT_INT_KEY
            s_out[2] += 4.5; // S1_INT_SCALAR
        } else {
            s_out[5] += 6.0; // S2_VAL_VAL_KEY
            s_out[0] += 5.5; // S1_VAL_KEY
            let decoy3 = if s_top != 2 { 2 } else { 4 };
            s_out[decoy3] += 5.0; // S1_INT_SCALAR (breaks key locality) or S2_VAL_INT_KEY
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
                // Strongly bias toward NO_OP and lowest-scoring templates, suppress top templates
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
pub struct SynthesizeResult {
    pub world_id: String,
    pub predictions: Vec<Outcome>,
    pub primary_program: String,
    pub primary_state_prog: Option<StateProgram>,
    pub ast_depth: u8,
    pub n_slots: u8,
    pub used_macro: bool,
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
// Exact k-best lazy program stream with disjoint active-slot partition (1-3 slots)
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
    /// Per op position: sorted descending `(score, template_idx)`.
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
            let init_score = schema_scores[s_idx]
                + ranked_ops.iter().map(|r| r[0].0).sum::<f32>();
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
                // Disjoint partition by first op index writing s0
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
                // Disjoint partition by (anchor0, anchor1) — exact active writers for s0 & s1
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
                    // Fallback for very large op alphabets: anchor1 only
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
            } else {
                // n_slots == 3: disjoint partition by (anchor0, anchor1, anchor2) for n_ops <= 5,
                // else (anchor1, anchor2) with filter on pop.
                if n_ops <= 5 {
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

            // Expand lattice neighbors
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
// LevinTS / PHS* + Cold MDL scoring tables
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

fn build_cold_scores(
    n_ops: usize,
    macros: &MacroLib,
    use_macros: bool,
) -> ([f32; N_SCHEMAS], Vec<Vec<[f32; N_TEMPLATES]>>) {
    let mut s_sc = [0.0f32; N_SCHEMAS];
    for s in 0..N_SCHEMAS {
        s_sc[s] = -SCHEMAS[s].mdl_bits;
    }
    let mut base_t = [0.0f32; N_TEMPLATES];
    for t in 0..N_TEMPLATES {
        base_t[t] = -macros.effective_mdl(t, use_macros);
    }
    let op_sc = vec![vec![base_t; n_ops]; N_SCHEMAS];
    (s_sc, op_sc)
}

fn build_levints_scores(
    n_ops: usize,
    compass_scores: &CompassScores,
    eps_mix: f32,
    macros: &MacroLib,
    use_macros: bool,
) -> ([f32; N_SCHEMAS], Vec<Vec<[f32; N_TEMPLATES]>>) {
    const T_MDL: f32 = 3.5;
    let eps = eps_mix.clamp(0.0, 1.0);

    // Schema level: pi_mix_s = (1 - eps) * pi_compass_s + eps * pi_mdl_s
    // (SCHEMAS[s].mdl_bits already accounts for slot count; avoid double-penalizing 3-slot schemas)
    let pi_cmp_s = softmax_slice(&compass_scores.schema_logits);
    let mdl_s_logits: [f32; N_SCHEMAS] = std::array::from_fn(|s| -SCHEMAS[s].mdl_bits / T_MDL);
    let pi_mdl_s = softmax_slice(&mdl_s_logits);

    let mut s_sc = [0.0f32; N_SCHEMAS];
    for s in 0..N_SCHEMAS {
        let pi_mix = ((1.0 - eps) * pi_cmp_s[s] + eps * pi_mdl_s[s]).max(1e-9);
        s_sc[s] = pi_mix.ln();
    }

    // Per-op level: restricted to compatible templates per schema
    let mut op_sc = vec![vec![[f32::NEG_INFINITY; N_TEMPLATES]; n_ops]; N_SCHEMAS];
    for s in 0..N_SCHEMAS {
        let compat = schema_compat_templates(s);
        let mdl_vals: Vec<f32> = compat
            .iter()
            .map(|&t| -macros.effective_mdl(t, use_macros) / T_MDL)
            .collect();
        let pi_mdl_t = softmax_slice(&mdl_vals);

        for p in 0..n_ops {
            let cmp_vals: Vec<f32> = compat
                .iter()
                .map(|&t| compass_scores.op_logits[s][p][t] + macros.logit_boost(t, use_macros))
                .collect();
            let pi_cmp_t = softmax_slice(&cmp_vals);

            for (idx_c, &t) in compat.iter().enumerate() {
                let pi_mix = ((1.0 - eps) * pi_cmp_t[idx_c] + eps * pi_mdl_t[idx_c]).max(1e-9);
                let depth_cost = macros.effective_depth_cost(t, use_macros);
                op_sc[s][p][t] = pi_mix.ln() - depth_cost.ln();
            }
        }
    }

    (s_sc, op_sc)
}

// =============================================================================
// Decoder Synthesis + Deterministic / Noisy Evaluation
// =============================================================================

fn enumerate_parametric_decoders(schema_idx: usize, train_outcomes: &[Outcome]) -> Vec<Decoder> {
    let sc = &SCHEMAS[schema_idx];
    let mut decs = Vec::with_capacity(48);

    // Per-slot decoders
    for s in 0..sc.n_slots {
        let su = s as u8;
        decs.push(Decoder::ReadSlot(su));
        match sc.slots[s].kind {
            SlotKind::Val => {
                decs.push(Decoder::EqSlotQArg(su));
            }
            SlotKind::Int => {
                // GeSlotConst(s, 1..=5) is canonical and semantically identical to GtSlotConst(s, 0..=4)
                for k in 1..=5 {
                    decs.push(Decoder::GeSlotConst(su, k));
                }
                for c in 0..=4 {
                    decs.push(Decoder::EqSlotConst(su, c));
                }
            }
        }
    }

    // Cross-slot decoders (XorSlots, AndGeSlots) over pairs of Int slots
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
    const BIT_ERR: f32 = 3.321928; // -log2(0.10)
    const BIT_OK: f32 = 0.152003; // -log2(0.90)
    (errs as f32) * BIT_ERR + (n.saturating_sub(errs) as f32) * BIT_OK
}

/// Core synthesis engine: runs eps-LevinTS / PHS* + guaranteed cold MDL floor + deterministic filter
/// + diverse rival collection + ConsensusGuardedModel.
pub fn synthesize_with_scores(
    world: &CompiledWorld,
    scores: Option<&CompassScores>,
    macros: &MacroLib,
    cfg: &SearchConfig,
) -> SynthesizeResult {
    let t0 = Instant::now();
    let n_ops = world.ops_sorted.len();
    let n_train = world.train.len();
    let n_val = world.val.len();

    if n_ops == 0 || n_train == 0 || cfg.budget == 0 {
        let predictions = vec![Outcome::abstain(); world.test.len()];
        return SynthesizeResult {
            world_id: world.world_id.clone(),
            abstained_count: predictions.len(),
            predictions,
            primary_program: "ABSTAIN".to_string(),
            primary_state_prog: None,
            ast_depth: 0,
            n_slots: 0,
            used_macro: false,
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

    // Distinct observed outcomes in train (strictly isolated from val/test)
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

    // Pre-enumerate parametric decoders per schema
    let param_decs_by_schema: [Vec<Decoder>; N_SCHEMAS] =
        std::array::from_fn(|s| enumerate_parametric_decoders(s, &train_outcomes));

    // Effective mode parameters
    let effective_use_macros = cfg.use_macros && cfg.mode != SearchMode::ColdMdl;
    let effective_eps = match cfg.mode {
        SearchMode::ColdMdl => 1.0,
        SearchMode::BestFirstNoEps | SearchMode::PoisonedNoEps => 0.0,
        SearchMode::EvoCausal | SearchMode::PoisonedEvoCausal => cfg.eps_floor.clamp(0.0, 1.0),
    };

    let cold_quota = if cfg.mode == SearchMode::ColdMdl {
        cfg.budget
    } else if effective_eps <= 0.0 {
        0
    } else {
        ((cfg.budget as f64 * effective_eps).ceil() as usize).min(cfg.budget)
    };
    let guided_quota = cfg.budget.saturating_sub(cold_quota);

    // Cold stream: pure MDL (in ColdMdl mode, zero macros; in EvoCausal/PoisonedEvoCausal, pure base MDL safety floor)
    // Using pure base MDL (`use_macros = false`) for the cold safety floor guarantees 100% independence from learned weights!
    let (cold_s, cold_op) = build_cold_scores(n_ops, macros, false);
    let mut cold_stream = ProgramStream::new(n_ops, &cold_s, &cold_op);

    // Guided stream (if guided_quota > 0)
    let mut guided_stream = if guided_quota > 0 {
        let default_zero = CompassScores::zero(n_ops);
        let raw_scores = scores.unwrap_or(&default_zero);
        let active_scores = if cfg.mode.is_poisoned() {
            raw_scores.poisoned()
        } else {
            raw_scores.clone()
        };
        let (g_s, g_op) = build_levints_scores(
            n_ops,
            &active_scores,
            effective_eps as f32,
            macros,
            effective_use_macros,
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
    let mut cold_expansions = 0usize;
    let mut guided_exhausted = guided_stream.is_none();
    let mut cold_exhausted = cold_quota == 0;

    while expansions_used < cfg.budget {
        if guided_exhausted && cold_exhausted {
            break;
        }
        // Choose queue respecting exact interleaved cold floor quota
        let want_cold = if cold_exhausted {
            false
        } else if guided_exhausted || guided_expansions >= guided_quota {
            true
        } else if cold_expansions >= cold_quota {
            false
        } else {
            // Interleave proportionally: take cold when c * guided_quota < g * cold_quota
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
            if let Some(ref mut gs) = guided_stream {
                while let Some(p) = gs.next_program() {
                    if seen.insert(p.clone()) {
                        found = Some((p, false));
                        break;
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

        // Encode train traces into reusable stack-register buffer
        for (slot_buf, ex) in train_regs.iter_mut().zip(world.train.iter()) {
            *slot_buf = sp.eval_compiled(ex);
        }

        let sp_eff_mdl = sp.effective_mdl(macros, effective_use_macros);
        let n_slots = SCHEMAS[sp.schema_idx].n_slots;

        if !cfg.noisy {
            // Hard deterministic filter: train_err == 0 AND val_err == 0
            let mut param_train_ok: Vec<(Decoder, f32)> = Vec::new();
            for dec in &param_decs_by_schema[sp.schema_idx] {
                if count_errors_early_exit(dec, &train_regs, &world.train, &world.val_strings) == 0
                {
                    let d_mdl = dec.mdl_bits(n_slots, n_outs);
                    param_train_ok.push((dec.clone(), d_mdl));
                }
            }

            if !param_train_ok.is_empty() {
                // Lazily encode val only when train_err == 0!
                for (slot_buf, ex) in val_regs.iter_mut().zip(world.val.iter()) {
                    *slot_buf = sp.eval_compiled(ex);
                }
                param_train_ok.sort_by(|a, b| a.1.total_cmp(&b.1));
                let mut added_for_sp = 0usize;
                let mut seen_kinds: u16 = 0;
                for (dec, d_mdl) in param_train_ok {
                    if count_errors_early_exit(&dec, &val_regs, &world.val, &world.val_strings) == 0
                    {
                        // Keep up to 2 distinct-kind surviving parametric decoders per StateProgram
                        // (e.g. GeSlotConst vs EqSlotConst) to catch extrapolation ambiguity!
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
                // Table(s) ONLY when NO parametric decoder achieves 0 errors on train!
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
            // Noisy mode: Bernoulli NLL + MDL selection with validation error guard
            let mut best_dec: Option<(Decoder, usize, f32)> = None;
            for dec in &param_decs_by_schema[sp.schema_idx] {
                let t_err = count_errors_full(dec, &train_regs, &world.train, &world.val_strings);
                let d_mdl = dec.mdl_bits(n_slots, n_outs);
                let sc = bernoulli_nll_bits(t_err, n_train) + d_mdl;
                if best_dec.as_ref().map(|b| sc < b.2).unwrap_or(true) {
                    best_dec = Some((dec.clone(), t_err, sc));
                }
            }
            // Try Table(s) if no parametric decoder is reasonably accurate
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
                        let tot_score = bernoulli_nll_bits(t_err + v_err, n_train + n_val) + tot_mdl;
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

    // Select diverse rivals up to MAX_RIVALS
    let rivals = select_diverse_rivals(survivors, cfg.noisy, n_train, n_val, majority_train_err_rate);

    let guarded = ConsensusGuardedModel {
        rivals: rivals.clone(),
    };
    let predictions: Vec<Outcome> = world
        .test
        .iter()
        .map(|ex| guarded.predict(ex, &world.val_strings))
        .collect();
    let abstained_count = predictions.iter().filter(|p| p.is_abstain()).count();

    let (primary_program, primary_state_prog, ast_depth, n_slots, used_macro, train_err, val_err) =
        if let Some(p) = rivals.first() {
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
                p.state_prog.uses_any_macro(macros, effective_use_macros),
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
                n_train,
                n_val,
            )
        };

    SynthesizeResult {
        world_id: world.world_id.clone(),
        predictions,
        primary_program,
        primary_state_prog,
        ast_depth,
        n_slots,
        used_macro,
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
        // If clean non-Const parametric survivor exists, exclude Table memorizers
        let has_clean_param = survivors
            .iter()
            .any(|s| !s.decoder.is_table() && !matches!(s.decoder, Decoder::Const(_)));
        if has_clean_param {
            survivors.retain(|s| !s.decoder.is_table());
        }
    } else {
        // In noisy mode, abstain if best model does not beat trivial majority-class baseline
        // on non-trivial balanced datasets.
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

    // Pass 1: diversity across `(schema_idx, decoder.kind_tag())`, always keeping #0 first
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

    // Pass 2: fill remaining rival slots in score order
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

    // Ensure primary is strictly index 0 (lowest score)
    chosen.sort_by(|a, b| {
        a.total_score
            .total_cmp(&b.total_score)
            .then_with(|| a.total_mdl.total_cmp(&b.total_mdl))
    });
    chosen
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::evocausal_dsl::{template_idx_by_id, RawExample};

    fn make_threshold_k_world(k: i32) -> CompiledWorld {
        let ops = vec!["op_a".to_string(), "op_b".to_string()];
        let mut train = Vec::new();
        let mut val = Vec::new();
        let mut test = Vec::new();

        // op_a increments counter (cap 4), op_b resets counter to 0; output = 1 iff s0 >= k
        let traces: Vec<Vec<(&str, &str, &str)>> = vec![
            vec![],
            vec![("op_a", "k1", "v0")],
            vec![("op_a", "k1", "v0"), ("op_a", "k1", "v0")],
            vec![("op_a", "k1", "v0"), ("op_a", "k1", "v0"), ("op_a", "k1", "v0")],
            vec![
                ("op_a", "k1", "v0"),
                ("op_a", "k1", "v0"),
                ("op_a", "k1", "v0"),
                ("op_a", "k1", "v0"),
            ],
            vec![("op_a", "k1", "v0"), ("op_b", "k1", "v0"), ("op_a", "k1", "v0")],
            vec![
                ("op_a", "k1", "v0"),
                ("op_a", "k1", "v0"),
                ("op_b", "k1", "v0"),
                ("op_a", "k1", "v0"),
                ("op_a", "k1", "v0"),
            ],
            vec![
                ("op_a", "k2", "v0"),
                ("op_a", "k2", "v0"),
                ("op_a", "k2", "v0"),
                ("op_a", "k1", "v0"),
            ],
            vec![("op_b", "k1", "v0"), ("op_a", "k1", "v0"), ("op_a", "k1", "v0"), ("op_a", "k1", "v0")],
            vec![
                ("op_a", "k1", "v0"),
                ("op_a", "k1", "v0"),
                ("op_a", "k1", "v0"),
                ("op_b", "k1", "v0"),
            ],
        ];
        let eval_gt = |tr: &[(&str, &str, &str)]| -> Outcome {
            let mut c = 0i32;
            for &(op, key, _) in tr {
                if key == "k1" {
                    if op == "op_a" {
                        c = (c + 1).min(4);
                    } else if op == "op_b" {
                        c = 0;
                    }
                }
            }
            Outcome::Str(if c >= k { "1" } else { "0" }.to_string())
        };

        for (i, tr) in traces.iter().enumerate() {
            let raw = RawExample {
                trace: tr.iter().map(|&(a, b, c)| (a.into(), b.into(), c.into())).collect(),
                query: ("q".into(), "k1".into(), "".into()),
                y: Some(eval_gt(tr)),
            };
            if i < 7 {
                train.push(raw);
            } else {
                val.push(raw);
            }
        }
        // Test traces
        let test_traces: Vec<Vec<(&str, &str, &str)>> = vec![
            vec![("op_a", "k1", "v0")],
            vec![("op_a", "k1", "v0"), ("op_a", "k1", "v0")],
            vec![("op_a", "k1", "v0"), ("op_a", "k1", "v0"), ("op_a", "k1", "v0")],
            vec![("op_a", "k1", "v0"), ("op_a", "k1", "v0"), ("op_a", "k1", "v0"), ("op_a", "k1", "v0")],
        ];
        for tr in &test_traces {
            test.push(RawExample {
                trace: tr.iter().map(|&(a, b, c)| (a.into(), b.into(), c.into())).collect(),
                query: ("q".into(), "k1".into(), "".into()),
                y: Some(eval_gt(tr)),
            });
        }
        CompiledWorld::compile(format!("thresh_k{}", k), &ops, &train, &val, &test)
    }

    #[test]
    fn test_thresholds_k2_k3_k4_and_poison_protection() {
        let macros = MacroLib::new();
        for k in [2, 3, 4] {
            let world = make_threshold_k_world(k);
            // Cold MDL finds threshold k cleanly
            let res_cold = synthesize_with_scores(
                &world,
                None,
                &macros,
                &SearchConfig {
                    budget: 240,
                    eps_floor: 1.0,
                    mode: SearchMode::ColdMdl,
                    use_macros: false,
                    noisy: false,
                },
            );
            assert_eq!(res_cold.train_err, 0, "k={} cold failed train", k);
            assert_eq!(res_cold.val_err, 0, "k={} cold failed val", k);
            assert_eq!(res_cold.guided_expansions, 0);
            for (pred, ex) in res_cold.predictions.iter().zip(world.test.iter()) {
                assert_eq!(Some(pred), ex.y.as_ref(), "k={} wrong pred", k);
            }

            // Build scores that strongly point to the true program, then POISON them!
            let mut good = CompassScores::zero(world.ops_sorted.len());
            good.schema_logits[1] = 4.0; // S1_INT_KEY
            let t_inc = template_idx_by_id("INC_SAT4_S0").unwrap();
            let t_rst = template_idx_by_id("SET_S0_0").unwrap();
            good.op_logits[1][0][t_inc] = 4.0;
            good.op_logits[1][1][t_rst] = 4.0;

            // Under poisoned_evocausal (eps_floor = 0.25): cold floor protects calibration -> 0 errors!
            let res_pois_safe = synthesize_with_scores(
                &world,
                Some(&good),
                &macros,
                &SearchConfig {
                    budget: 240,
                    eps_floor: 0.25,
                    mode: SearchMode::PoisonedEvoCausal,
                    use_macros: false,
                    noisy: false,
                },
            );
            assert_eq!(res_pois_safe.cold_expansions, 60);
            assert_eq!(res_pois_safe.guided_expansions, 180);
            for (pred, ex) in res_pois_safe.predictions.iter().zip(world.test.iter()) {
                if !pred.is_abstain() {
                    assert_eq!(Some(pred), ex.y.as_ref(), "poisoned_evocausal made an error!");
                }
            }
            assert!(
                res_pois_safe.abstained_count < world.test.len(),
                "poisoned_evocausal should still solve threshold k={} via cold floor!",
                k
            );

            // Under poisoned_no_eps (eps_floor = 0.0): guided queue gets sabotaged -> 0 cold expansions!
            let res_pois_unsafe = synthesize_with_scores(
                &world,
                Some(&good),
                &macros,
                &SearchConfig {
                    budget: 80,
                    eps_floor: 0.0,
                    mode: SearchMode::PoisonedNoEps,
                    use_macros: false,
                    noisy: false,
                },
            );
            assert_eq!(res_pois_unsafe.cold_expansions, 0);
            assert_eq!(res_pois_unsafe.n_rivals, 0, "poisoned_no_eps should fail to find solution at bud=80");
        }
    }

    #[test]
    fn test_oog_mod5_abstains_with_zero_errors() {
        // Out-of-grammar world: counter mod 5 == 4 (not representable by IncMod3 or IncSat2/4/8!)
        let ops = vec!["inc".to_string()];
        let mut train = Vec::new();
        let mut val = Vec::new();
        let mut test = Vec::new();
        for len in 0..14 {
            let tr: Vec<(String, String, String)> = (0..len)
                .map(|_| ("inc".into(), "k0".into(), "v0".into()))
                .collect();
            let y = Outcome::Str(if len % 5 == 4 { "1" } else { "0" }.to_string());
            let raw = RawExample {
                trace: tr,
                query: ("q".into(), "k0".into(), "".into()),
                y: Some(y),
            };
            if len < 10 {
                train.push(raw);
            } else if len < 12 {
                val.push(raw);
            } else {
                test.push(raw);
            }
        }
        let world = CompiledWorld::compile("oog_mod5".into(), &ops, &train, &val, &test);
        let res = synthesize_with_scores(&world, None, &MacroLib::new(), &SearchConfig::default());
        assert_eq!(res.n_rivals, 0, "OOG mod-5 must have 0 survivors");
        assert_eq!(res.abstained_count, test.len(), "OOG mod-5 must abstain 100%");
    }

    #[test]
    fn test_depth3_3slot_synthesis_and_macro_ablation() {
        let ops = vec!["step".to_string(), "rst".to_string()];
        let t_d3 = template_idx_by_id("IF_S0_GE2_IF_S1_EQ1_SET_S2_ELSE_INC1_ELSE_INC0").unwrap();
        let t_rst = template_idx_by_id("SET_S0_0").unwrap();
        let sp_true = StateProgram {
            schema_idx: 6, // S3_INT_INT_INT_KEY
            op_templates: vec![t_rst, t_d3], // sorted ops: ["rst", "step"]
        };
        let dec_true = Decoder::GeSlotConst(2, 1);

        let traces_raw: Vec<Vec<&str>> = vec![
            vec![],
            vec!["step"],
            vec!["step", "step"],
            vec!["step", "step", "step"],
            vec!["step", "step", "step", "step"],
            vec!["step", "step", "step", "step", "step"],
            vec!["step", "rst", "step", "step"],
            vec!["step", "step", "rst", "step", "step", "rst", "step", "step", "rst", "step", "step"],
            vec!["step", "step", "step", "rst", "rst", "rst", "step", "step", "step"],
            vec!["step", "step", "step", "step", "rst", "rst", "rst"],
            vec!["rst", "step", "step", "step", "step"],
            vec!["step", "step", "rst", "step", "step", "rst", "step", "step"],
        ];
        let mut raws = Vec::new();
        for tr in &traces_raw {
            raws.push(RawExample {
                trace: tr.iter().map(|&o| (o.into(), "k0".into(), "v0".into())).collect(),
                query: ("q".into(), "k0".into(), "".into()),
                y: None,
            });
        }
        let tmp = CompiledWorld::compile("d3_3slot".into(), &ops, &raws[..8], &raws[8..10], &raws[10..]);
        let label = |exs: &[CompiledExample]| -> Vec<CompiledExample> {
            exs.iter()
                .map(|ex| {
                    let mut c = ex.clone();
                    let regs = sp_true.eval_compiled(ex);
                    c.y = Some(dec_true.predict_fast(&regs, ex.q_arg_id, &tmp.val_strings));
                    c
                })
                .collect()
        };
        let train_l = label(&tmp.train);
        let val_l = label(&tmp.val);
        let test_l = label(&tmp.test);
        let world = CompiledWorld {
            world_id: tmp.world_id,
            ops_sorted: tmp.ops_sorted,
            val_strings: tmp.val_strings,
            val_intern: tmp.val_intern,
            train: train_l,
            val: val_l,
            test: test_l,
        };

        let mut scores = CompassScores::zero(2);
        scores.schema_logits[6] = 4.5;
        scores.op_logits[6][0][t_rst] = 3.5;
        scores.op_logits[6][1][t_d3] = 4.5;

        let mut macros = MacroLib::new();
        macros.add_or_update(t_d3, 12);

        let res_with = synthesize_with_scores(
            &world,
            Some(&scores),
            &macros,
            &SearchConfig {
                budget: 240,
                eps_floor: 0.25,
                mode: SearchMode::EvoCausal,
                use_macros: true,
                noisy: false,
            },
        );
        assert_eq!(res_with.train_err, 0);
        assert_eq!(res_with.val_err, 0);
        assert_eq!(res_with.ast_depth, 3);
        assert_eq!(res_with.n_slots, 3);
        assert!(res_with.used_macro, "Expected used_macro=true when macro is active");
        assert!(res_with.cpu_ms < 50.0, "Synthesis too slow: {} ms", res_with.cpu_ms);
        assert_eq!(res_with.predictions[0], Outcome::Str("1".into()));

        // Fair ablation: use_macros = false disables macro flag and MDL compression
        let res_no = synthesize_with_scores(
            &world,
            Some(&scores),
            &macros,
            &SearchConfig {
                budget: 240,
                eps_floor: 0.25,
                mode: SearchMode::EvoCausal,
                use_macros: false,
                noisy: false,
            },
        );
        assert!(!res_no.used_macro, "use_macros=false must never report used_macro=true");
    }

    #[test]
    fn test_consensus_abstains_on_extrapolation_ambiguity() {
        // Train/val only ever see 0, 1, or 2 presses of `a` (y=1 iff count==2).
        // Both GeSlotConst(0, 2) and EqSlotConst(0, 2) achieve 0 errors on train+val,
        // but disagree on count==3 -> ConsensusGuardedModel MUST abstain on count==3!
        let ops = vec!["a".to_string()];
        let mk = |n: usize, y: &str| RawExample {
            trace: (0..n).map(|_| ("a".into(), "k0".into(), "v0".into())).collect(),
            query: ("q".into(), "k0".into(), "".into()),
            y: Some(Outcome::Str(y.into())),
        };
        let train = vec![mk(0, "0"), mk(1, "0"), mk(2, "1")];
        let val = vec![mk(1, "0"), mk(2, "1")];
        let test = vec![mk(0, "0"), mk(2, "1"), mk(3, "?")];
        let world = CompiledWorld::compile("ambig".into(), &ops, &train, &val, &test);
        let res = synthesize_with_scores(
            &world,
            None,
            &MacroLib::new(),
            &SearchConfig {
                budget: 120,
                eps_floor: 1.0,
                mode: SearchMode::ColdMdl,
                use_macros: false,
                noisy: false,
            },
        );
        assert!(res.n_rivals >= 2, "Expected multiple surviving rivals");
        assert_eq!(res.predictions[0], Outcome::Str("0".into()));
        assert_eq!(res.predictions[1], Outcome::Str("1".into()));
        assert!(
            res.predictions[2].is_abstain(),
            "Expected ABSTAIN on ambiguous extrapolation count=3, got {:?}",
            res.predictions[2]
        );
    }

    #[test]
    fn test_noisy_mode_with_10pct_flips() {
        // 30 train + 10 val examples of XOR parity with 10% label noise (4 flipped labels)
        let ops = vec!["flip".to_string(), "noop_op".to_string()];
        let mut train = Vec::new();
        let mut val = Vec::new();
        let mut test = Vec::new();
        for i in 0..40 {
            let n_flips = i % 5;
            let mut tr = Vec::new();
            for _ in 0..n_flips {
                tr.push(("flip".into(), "k0".into(), "v0".into()));
            }
            if i % 2 == 0 {
                tr.push(("noop_op".into(), "k0".into(), "v0".into()));
            }
            let true_y = n_flips % 2 == 1;
            // Corrupt 10% of train/val labels at coprime indices (spread across distinct n_flips)
            let obs_y = if i % 11 == 2 { !true_y } else { true_y };
            let ex = RawExample {
                trace: tr,
                query: ("q".into(), "k0".into(), "".into()),
                y: Some(Outcome::Str(if obs_y { "1" } else { "0" }.into())),
            };
            if i < 30 {
                train.push(ex);
            } else {
                val.push(ex);
            }
        }
        for n_flips in 0..6 {
            let tr = (0..n_flips)
                .map(|_| ("flip".into(), "k0".into(), "v0".into()))
                .collect();
            let true_y = if n_flips % 2 == 1 { "1" } else { "0" };
            test.push(RawExample {
                trace: tr,
                query: ("q".into(), "k0".into(), "".into()),
                y: Some(Outcome::Str(true_y.into())),
            });
        }
        let world = CompiledWorld::compile("noisy_xor".into(), &ops, &train, &val, &test);
        let res = synthesize_with_scores(
            &world,
            None,
            &MacroLib::new(),
            &SearchConfig {
                budget: 240,
                eps_floor: 1.0,
                mode: SearchMode::ColdMdl,
                use_macros: false,
                noisy: true,
            },
        );
        assert!(res.n_rivals >= 1, "Noisy mode should recover XOR parity under 10% flips");
        for (pred, ex) in res.predictions.iter().zip(world.test.iter()) {
            assert_eq!(Some(pred), ex.y.as_ref(), "Noisy XOR predicted wrong on clean test");
        }
    }
}

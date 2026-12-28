//! Glypton 5.1 · Epigenetic / Apical Gated Macro Library (`EpigeneticMacroLib`)
//!
//! Core biological & algorithmic invariants (0 Backpropagation, 0 W^T, 0 Test Leakage):
//!   1. **Default Methylation (`gate = 0`)**: Every macro is born silenced (`lofo_verified = false`,
//!      `gate = 0.0`). Silenced macros exert EXACTLY ZERO effect on MDL, depth cost, logits,
//!      or search expansions (`methylated_macro_zero_budget_cost`).
//!   2. **Local Fisher + dCaAP Contextual Promoter (0 BP, 0 W^T)**:
//!      Each macro learns strictly from synthetic Sleep `dream_world`s local class-conditional
//!      synaptic statistics `(mean+, var+, mean-, var-)` yielding Fisher dendritic weights
//!      `w_d = (mu+_d - mu-_d) / (var+_d + var-_d + eps)` coupled with a localized Mahalanobis
//!      band-pass gate (`dCaAP` coincidence envelope) that rejects out-of-distribution contexts.
//!   3. **Larkum Basal-Apical Asymmetry + Shunting Lateral Inhibition**:
//!      A macro cannot demethylate without BOTH contextual promoter match AND basal compass
//!      corroboration (`basal == 0 => gate == 0`). Lateral shunting keeps at most top-1 per
//!      `(schema, op)` and a bounded global active set even when library scales `24 -> 200`.
//!   4. **Empirical LOFO Verification in Sleep (Independent Held-Out Sleep Worlds)**:
//!      Only macros with strictly positive Leave-One-Macro-Out net utility (`lofo_utility > 0`)
//!      exceeding expansion opportunity cost unlock (`lofo_verified = true`); all redundant,
//!      spurious, or harmful macros remain permanently methylated (`gate = 0`).
//!   5. **Dynamic Auto-Silencing (Negative Methylation)**:
//!      If an unlocked macro fails to outperform primitives or reduces rival diversity in a
//!      niche, its `negative_methylation` rises toward `1.0`, driving `self_silenced = true`
//!      and `gate -> 0.0`.

use std::collections::{BTreeMap, HashMap};

use crate::epigenetic_search::{
    synthesize_epigenetic, CompassScores, EpigeneticSearchConfig, EpigeneticSearchMode,
};
use crate::evocausal_dsl::{
    catalog, schema_compat_templates, StateProgram, N_SCHEMAS, N_TEMPLATES, SCHEMAS,
};
use crate::evocausal_features::{DreamWorld, D_OP, D_WORLD};
use crate::json_io::JsonVal;
use crate::rng::{sigmoid, softmax_vec};

pub const MAX_ACTIVE_SINGLE_OP_WORLD: usize = 4;
pub const MAX_ACTIVE_IDIOMS_WORLD: usize = 8;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum MacroKind {
    /// Single-operator AST depth 2-3 macro scoped to a specific schema.
    SingleOp {
        schema_idx: usize,
        template_idx: usize,
    },
    /// Multi-operator causal idiom (schema + canonical sorted non-NO_OP roles).
    /// Instantiated via permutation-equivariant bipartite matching on `phi_ops`.
    CompositeIdiom {
        schema_idx: usize,
        active_roles: Vec<usize>,
    },
}

impl MacroKind {
    pub fn schema_idx(&self) -> usize {
        match self {
            MacroKind::SingleOp { schema_idx, .. } => *schema_idx,
            MacroKind::CompositeIdiom { schema_idx, .. } => *schema_idx,
        }
    }

    pub fn is_composite(&self) -> bool {
        matches!(self, MacroKind::CompositeIdiom { .. })
    }

    pub fn role_templates(&self) -> Vec<usize> {
        match self {
            MacroKind::SingleOp { template_idx, .. } => vec![*template_idx],
            MacroKind::CompositeIdiom { active_roles, .. } => active_roles.clone(),
        }
    }

    pub fn kind_str(&self) -> &'static str {
        match self {
            MacroKind::SingleOp { .. } => "single_op",
            MacroKind::CompositeIdiom { .. } => "composite_idiom",
        }
    }
}

/// Purely local Fisher + dCaAP dendritic band-pass promoter (0 BP, 0 W^T).
#[derive(Debug, Clone)]
pub struct EpigeneticPromoter {
    pub world_mean: [f32; D_WORLD],
    pub world_inv_std: [f32; D_WORLD],
    /// Local Fisher discriminative weights: `(mu+ - mu-) / (var+ + var- + 0.04)`, L2-normalized.
    pub world_contrast: [f32; D_WORLD],
    pub world_bias: f32,
    pub role_op_means: Vec<[f32; D_OP]>,
    pub role_op_inv_stds: Vec<[f32; D_OP]>,
    pub role_op_contrasts: Vec<[f32; D_OP]>,
    pub role_op_biases: Vec<f32>,
    pub tau_world: f32,
    pub tau_op: f32,
    pub tau_basal_schema: f32,
    pub tau_basal_op: f32,
}

impl EpigeneticPromoter {
    pub fn empty(n_roles: usize) -> Self {
        Self {
            world_mean: [0.0; D_WORLD],
            world_inv_std: [1.0; D_WORLD],
            world_contrast: [0.0; D_WORLD],
            world_bias: 0.0,
            role_op_means: vec![[0.0; D_OP]; n_roles],
            role_op_inv_stds: vec![[1.0; D_OP]; n_roles],
            role_op_contrasts: vec![[0.0; D_OP]; n_roles],
            role_op_biases: vec![0.0; n_roles],
            tau_world: 0.65,
            tau_op: 0.60,
            tau_basal_schema: 0.015,
            tau_basal_op: 0.010,
        }
    }

    /// Evaluates world contextual match in `[0, 1]` using local Fisher drive * dCaAP band-pass.
    #[inline]
    pub fn score_world(&self, world_ctx: &[f32; D_WORLD], _global_w_mean: &[f32; D_WORLD]) -> f32 {
        let mut lin = self.world_bias;
        let mut w_sq_dist = 0.0f32;
        let mut w_sum = 0.0f32;
        for d in 0..D_WORLD {
            let x = world_ctx[d];
            let m = self.world_mean[d];
            let w = self.world_contrast[d];
            lin += w * x;
            let aw = w.abs() + 0.05;
            let diff = (x - m) * self.world_inv_std[d];
            w_sq_dist += aw * diff * diff;
            w_sum += aw;
        }
        let fisher_prob = sigmoid(lin);
        // Localized dCaAP band-pass envelope prevents linear extrapolation on OOD inputs
        let band = (-0.30 * (w_sq_dist / w_sum.max(1e-5))).exp();
        (fisher_prob * (0.35 + 0.65 * band)).clamp(0.0, 1.0)
    }

    /// Evaluates role-specific op apical match in `[0, 1]` using local Fisher drive * dCaAP band-pass.
    #[inline]
    pub fn score_op(
        &self,
        role_idx: usize,
        phi_op: &[f32; D_OP],
        _global_op_mean: &[f32; D_OP],
    ) -> f32 {
        let mean = &self.role_op_means[role_idx];
        let inv_std = &self.role_op_inv_stds[role_idx];
        let contrast = &self.role_op_contrasts[role_idx];
        let bias = self.role_op_biases.get(role_idx).copied().unwrap_or(0.0);
        let mut lin = bias;
        let mut w_sq_dist = 0.0f32;
        let mut w_sum = 0.0f32;
        for d in 0..D_OP {
            let x = phi_op[d];
            let m = mean[d];
            let w = contrast[d];
            lin += w * x;
            let aw = w.abs() + 0.05;
            let diff = (x - m) * inv_std[d];
            w_sq_dist += aw * diff * diff;
            w_sum += aw;
        }
        let fisher_prob = sigmoid(lin);
        let band = (-0.30 * (w_sq_dist / w_sum.max(1e-5))).exp();
        (fisher_prob * (0.35 + 0.65 * band)).clamp(0.0, 1.0)
    }

    pub fn to_json(&self) -> JsonVal {
        let pack = |v: &[f32]| -> JsonVal {
            JsonVal::Arr(
                v.iter()
                    .map(|&x| JsonVal::Num((x as f64 * 1e5).round() / 1e5))
                    .collect(),
            )
        };
        JsonVal::obj(vec![
            ("world_mean", pack(&self.world_mean)),
            ("world_inv_std", pack(&self.world_inv_std)),
            ("world_contrast", pack(&self.world_contrast)),
            ("world_bias", JsonVal::Num((self.world_bias as f64 * 1e5).round() / 1e5)),
            (
                "role_op_means",
                JsonVal::Arr(self.role_op_means.iter().map(|v| pack(v)).collect()),
            ),
            (
                "role_op_inv_stds",
                JsonVal::Arr(self.role_op_inv_stds.iter().map(|v| pack(v)).collect()),
            ),
            (
                "role_op_contrasts",
                JsonVal::Arr(self.role_op_contrasts.iter().map(|v| pack(v)).collect()),
            ),
            ("role_op_biases", pack(&self.role_op_biases)),
            ("tau_world", JsonVal::Num(self.tau_world as f64)),
            ("tau_op", JsonVal::Num(self.tau_op as f64)),
            ("tau_basal_schema", JsonVal::Num(self.tau_basal_schema as f64)),
            ("tau_basal_op", JsonVal::Num(self.tau_basal_op as f64)),
        ])
    }

    pub fn from_json(v: &JsonVal) -> Result<Self, String> {
        let unpack_w = |k: &str| -> Result<[f32; D_WORLD], String> {
            let arr = v
                .get(k)
                .and_then(|x| x.as_arr())
                .ok_or_else(|| format!("Promoter missing '{}'", k))?;
            if arr.len() != D_WORLD {
                return Err(format!("Promoter '{}' len {} != {}", k, arr.len(), D_WORLD));
            }
            let mut out = [0.0f32; D_WORLD];
            for (i, x) in arr.iter().enumerate() {
                out[i] = x.as_f32().ok_or("Non-num in promoter")?;
            }
            Ok(out)
        };
        let unpack_ops = |k: &str| -> Result<Vec<[f32; D_OP]>, String> {
            let outer = v
                .get(k)
                .and_then(|x| x.as_arr())
                .ok_or_else(|| format!("Promoter missing '{}'", k))?;
            let mut out = Vec::with_capacity(outer.len());
            for inner_v in outer {
                let arr = inner_v.as_arr().ok_or("Inner op vec not array")?;
                if arr.len() != D_OP {
                    return Err(format!("Promoter '{}' op len {} != {}", k, arr.len(), D_OP));
                }
                let mut row = [0.0f32; D_OP];
                for (i, x) in arr.iter().enumerate() {
                    row[i] = x.as_f32().ok_or("Non-num in op vec")?;
                }
                out.push(row);
            }
            Ok(out)
        };

        let role_op_means = unpack_ops("role_op_means")?;
        let n_roles = role_op_means.len();
        let role_op_biases = match v.get("role_op_biases").and_then(|x| x.as_arr()) {
            Some(arr) => arr.iter().map(|x| x.as_f32().unwrap_or(0.0)).collect(),
            None => vec![0.0; n_roles],
        };

        Ok(Self {
            world_mean: unpack_w("world_mean")?,
            world_inv_std: unpack_w("world_inv_std")?,
            world_contrast: unpack_w("world_contrast")?,
            world_bias: v.get("world_bias").and_then(|x| x.as_f32()).unwrap_or(0.0),
            role_op_means,
            role_op_inv_stds: unpack_ops("role_op_inv_stds")?,
            role_op_contrasts: unpack_ops("role_op_contrasts")?,
            role_op_biases,
            tau_world: v.get("tau_world").and_then(|x| x.as_f32()).unwrap_or(0.65),
            tau_op: v.get("tau_op").and_then(|x| x.as_f32()).unwrap_or(0.60),
            tau_basal_schema: v
                .get("tau_basal_schema")
                .and_then(|x| x.as_f32())
                .unwrap_or(0.015),
            tau_basal_op: v
                .get("tau_basal_op")
                .and_then(|x| x.as_f32())
                .unwrap_or(0.010),
        })
    }
}

#[derive(Debug, Clone)]
pub struct EpigeneticMacro {
    pub macro_id: String,
    pub kind: MacroKind,
    pub ast_pretty: String,
    pub depth: u8,
    pub base_mdl: f32,
    pub macro_mdl: f32,
    pub priority_boost: f32,
    pub support_count: usize,
    pub methylated_default: bool,
    pub lofo_verified: bool,
    pub lofo_delta_solve: f32,
    pub lofo_delta_rank: f32,
    pub lofo_utility: f32,
    pub negative_methylation: f32,
    pub self_silenced: bool,
    pub niche_fires: usize,
    pub niche_wins: usize,
    pub niche_failures: usize,
    pub promoter: EpigeneticPromoter,
}

impl EpigeneticMacro {
    /// Every macro is born methylated (`gate = 0`, `lofo_verified = false`, 0 budget cost).
    pub fn new_methylated(
        macro_id: String,
        kind: MacroKind,
        support_count: usize,
        promoter: EpigeneticPromoter,
    ) -> Self {
        let cat = catalog();
        let (ast_pretty, depth, base_mdl, macro_mdl) = match &kind {
            MacroKind::SingleOp {
                schema_idx,
                template_idx,
            } => {
                let tmpl = &cat[*template_idx];
                let m_mdl = (3.8 + 0.30 * (tmpl.depth.saturating_sub(2)) as f32)
                    .min((tmpl.base_mdl - 1.5).max(3.2));
                (
                    format!("{}::{}", SCHEMAS[*schema_idx].id, tmpl.ast.pretty()),
                    tmpl.depth,
                    tmpl.base_mdl,
                    m_mdl,
                )
            }
            MacroKind::CompositeIdiom {
                schema_idx,
                active_roles,
            } => {
                let max_d = active_roles.iter().map(|&t| cat[t].depth).max().unwrap_or(1);
                let b_mdl: f32 = SCHEMAS[*schema_idx].mdl_bits
                    + active_roles.iter().map(|&t| cat[t].base_mdl).sum::<f32>();
                let names: Vec<String> = active_roles
                    .iter()
                    .map(|&t| cat[t].id.to_string())
                    .collect();
                let m_mdl = (b_mdl - 2.4).max(SCHEMAS[*schema_idx].mdl_bits + 2.0);
                (
                    format!("{}::[{}]", SCHEMAS[*schema_idx].id, names.join(", ")),
                    max_d,
                    b_mdl,
                    m_mdl,
                )
            }
        };
        let priority_boost = (0.85 + 0.18 * (support_count as f32).ln_1p()).min(1.65);
        Self {
            macro_id,
            kind,
            ast_pretty,
            depth,
            base_mdl,
            macro_mdl,
            priority_boost,
            support_count,
            methylated_default: true,
            lofo_verified: false,
            lofo_delta_solve: 0.0,
            lofo_delta_rank: 0.0,
            lofo_utility: 0.0,
            negative_methylation: 0.0,
            self_silenced: false,
            niche_fires: 0,
            niche_wins: 0,
            niche_failures: 0,
            promoter,
        }
    }

    #[inline]
    pub fn is_demethylatable(&self) -> bool {
        self.lofo_verified
            && !self.self_silenced
            && self.lofo_utility > 0.0
            && self.negative_methylation < 0.99
    }

    /// Dynamic auto-silencing (negative methylation): closes chromatin (`gate -> 0`)
    /// whenever firing fails to outperform primitives or degrades rival diversity.
    pub fn record_niche_outcome(
        &mut self,
        outperformed_primitives: bool,
        preserved_diversity: bool,
    ) {
        self.niche_fires += 1;
        if !outperformed_primitives || !preserved_diversity {
            self.niche_failures += 1;
            let mut penalty = 0.35f32;
            if !preserved_diversity {
                penalty += 0.25;
            }
            self.negative_methylation = (self.negative_methylation + penalty).min(1.0);
            if self.negative_methylation >= 0.99 {
                self.self_silenced = true;
            }
        } else {
            self.niche_wins += 1;
            if !self.self_silenced {
                self.negative_methylation = (self.negative_methylation - 0.08).max(0.0);
            }
        }
    }

    pub fn to_json(&self) -> JsonVal {
        let mut fields = vec![
            ("macro_id", JsonVal::Str(self.macro_id.clone())),
            ("kind", JsonVal::Str(self.kind.kind_str().to_string())),
            ("schema_idx", JsonVal::Num(self.kind.schema_idx() as f64)),
            ("ast_pretty", JsonVal::Str(self.ast_pretty.clone())),
            ("depth", JsonVal::Num(self.depth as f64)),
            ("base_mdl", JsonVal::Num(self.base_mdl as f64)),
            ("macro_mdl", JsonVal::Num(self.macro_mdl as f64)),
            ("priority_boost", JsonVal::Num(self.priority_boost as f64)),
            ("support_count", JsonVal::Num(self.support_count as f64)),
            ("methylated_default", JsonVal::Bool(self.methylated_default)),
            ("lofo_verified", JsonVal::Bool(self.lofo_verified)),
            ("lofo_delta_solve", JsonVal::Num(self.lofo_delta_solve as f64)),
            ("lofo_delta_rank", JsonVal::Num(self.lofo_delta_rank as f64)),
            ("lofo_utility", JsonVal::Num(self.lofo_utility as f64)),
            (
                "negative_methylation",
                JsonVal::Num(self.negative_methylation as f64),
            ),
            ("self_silenced", JsonVal::Bool(self.self_silenced)),
            ("niche_fires", JsonVal::Num(self.niche_fires as f64)),
            ("niche_wins", JsonVal::Num(self.niche_wins as f64)),
            ("niche_failures", JsonVal::Num(self.niche_failures as f64)),
            ("promoter", self.promoter.to_json()),
        ];
        match &self.kind {
            MacroKind::SingleOp { template_idx, .. } => {
                fields.push(("template_idx", JsonVal::Num(*template_idx as f64)));
            }
            MacroKind::CompositeIdiom { active_roles, .. } => {
                fields.push((
                    "active_roles",
                    JsonVal::Arr(active_roles.iter().map(|&r| JsonVal::Num(r as f64)).collect()),
                ));
            }
        }
        JsonVal::obj(fields)
    }

    pub fn from_json(v: &JsonVal) -> Result<Self, String> {
        let macro_id = v
            .get("macro_id")
            .and_then(|x| x.as_str())
            .ok_or("EpigeneticMacro missing macro_id")?
            .to_string();
        let kind_s = v
            .get("kind")
            .and_then(|x| x.as_str())
            .ok_or("EpigeneticMacro missing kind")?;
        let schema_idx = v
            .get("schema_idx")
            .and_then(|x| x.as_usize())
            .ok_or("EpigeneticMacro missing schema_idx")?;
        if schema_idx >= N_SCHEMAS {
            return Err(format!("Invalid schema_idx {}", schema_idx));
        }
        let kind = match kind_s {
            "single_op" => {
                let template_idx = v
                    .get("template_idx")
                    .and_then(|x| x.as_usize())
                    .ok_or("single_op missing template_idx")?;
                if template_idx >= N_TEMPLATES {
                    return Err(format!("Invalid template_idx {}", template_idx));
                }
                MacroKind::SingleOp {
                    schema_idx,
                    template_idx,
                }
            }
            "composite_idiom" => {
                let arr = v
                    .get("active_roles")
                    .and_then(|x| x.as_arr())
                    .ok_or("composite_idiom missing active_roles")?;
                let mut roles = Vec::with_capacity(arr.len());
                for r in arr {
                    let t = r.as_usize().ok_or("Invalid role template_idx")?;
                    if t >= N_TEMPLATES {
                        return Err(format!("Invalid role template_idx {}", t));
                    }
                    roles.push(t);
                }
                MacroKind::CompositeIdiom {
                    schema_idx,
                    active_roles: roles,
                }
            }
            other => return Err(format!("Unknown MacroKind '{}'", other)),
        };

        let promoter = EpigeneticPromoter::from_json(
            v.get("promoter").ok_or("EpigeneticMacro missing promoter")?,
        )?;
        let support_count = v.get("support_count").and_then(|x| x.as_usize()).unwrap_or(1);
        let mut entry = Self::new_methylated(macro_id, kind, support_count, promoter);
        if let Some(m) = v.get("macro_mdl").and_then(|x| x.as_f32()) {
            entry.macro_mdl = m;
        }
        if let Some(p) = v.get("priority_boost").and_then(|x| x.as_f32()) {
            entry.priority_boost = p;
        }
        entry.methylated_default = v
            .get("methylated_default")
            .and_then(|x| x.as_bool())
            .unwrap_or(true);
        entry.lofo_verified = v
            .get("lofo_verified")
            .and_then(|x| x.as_bool())
            .unwrap_or(false);
        entry.lofo_delta_solve = v
            .get("lofo_delta_solve")
            .and_then(|x| x.as_f32())
            .unwrap_or(0.0);
        entry.lofo_delta_rank = v
            .get("lofo_delta_rank")
            .and_then(|x| x.as_f32())
            .unwrap_or(0.0);
        entry.lofo_utility = v
            .get("lofo_utility")
            .and_then(|x| x.as_f32())
            .unwrap_or(0.0);
        entry.negative_methylation = v
            .get("negative_methylation")
            .and_then(|x| x.as_f32())
            .unwrap_or(0.0);
        entry.self_silenced = v
            .get("self_silenced")
            .and_then(|x| x.as_bool())
            .unwrap_or(false);
        entry.niche_fires = v.get("niche_fires").and_then(|x| x.as_usize()).unwrap_or(0);
        entry.niche_wins = v.get("niche_wins").and_then(|x| x.as_usize()).unwrap_or(0);
        entry.niche_failures = v
            .get("niche_failures")
            .and_then(|x| x.as_usize())
            .unwrap_or(0);
        Ok(entry)
    }
}

#[derive(Debug, Clone)]
pub struct EpigeneticMacroLib {
    pub entries: Vec<EpigeneticMacro>,
    pub global_world_mean: [f32; D_WORLD],
    pub global_op_mean: [f32; D_OP],
    pub lofo_val_worlds: usize,
    pub lofo_base_solve_rate: f64,
    pub lofo_final_solve_rate: f64,
    pub lofo_base_mean_rank: f64,
    pub lofo_final_mean_rank: f64,
}

impl Default for EpigeneticMacroLib {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Debug, Clone)]
pub struct SingleOpActivation {
    pub macro_idx: usize,
    pub macro_id: String,
    pub schema_idx: usize,
    pub op_pos: usize,
    pub template_idx: usize,
    pub gate: f32,
    pub macro_mdl: f32,
    pub priority_boost: f32,
}

#[derive(Debug, Clone)]
pub struct IdiomActivation {
    pub macro_idx: usize,
    pub macro_id: String,
    pub program: StateProgram,
    pub gate: f32,
    pub joint_score: f32,
    pub mdl_discount: f32,
}

#[derive(Debug, Clone)]
pub struct WorldGateActivation {
    pub single_op_gates: Vec<SingleOpActivation>,
    pub idiom_proposals: Vec<IdiomActivation>,
    pub total_macros: usize,
    pub lofo_unlocked_macros: usize,
    pub silenced_macros: usize,
    pub max_gate: f32,
    single_lookup: HashMap<(usize, usize, usize), (f32, f32, f32, usize)>,
    pub schema_lift: [f32; N_SCHEMAS],
}

impl WorldGateActivation {
    pub fn all_methylated(total_macros: usize, lofo_unlocked: usize) -> Self {
        Self {
            single_op_gates: Vec::new(),
            idiom_proposals: Vec::new(),
            total_macros,
            lofo_unlocked_macros: lofo_unlocked,
            silenced_macros: total_macros,
            max_gate: 0.0,
            single_lookup: HashMap::new(),
            schema_lift: [0.0; N_SCHEMAS],
        }
    }

    #[inline]
    pub fn is_all_methylated(&self) -> bool {
        self.single_op_gates.is_empty() && self.idiom_proposals.is_empty()
    }

    #[inline]
    pub fn active_count(&self) -> usize {
        self.single_op_gates.len() + self.idiom_proposals.len()
    }

    #[inline]
    pub fn single_gate(
        &self,
        schema_idx: usize,
        op_pos: usize,
        template_idx: usize,
    ) -> Option<(f32, f32, f32, usize)> {
        self.single_lookup
            .get(&(schema_idx, op_pos, template_idx))
            .copied()
    }

    #[inline]
    pub fn effective_mdl(&self, schema_idx: usize, op_pos: usize, template_idx: usize) -> f32 {
        let base = catalog()[template_idx].base_mdl;
        if let Some((gate, macro_mdl, _, _)) = self.single_gate(schema_idx, op_pos, template_idx) {
            if gate > 0.0 {
                return base - gate * (base - macro_mdl);
            }
        }
        base
    }

    #[inline]
    pub fn effective_depth_cost(&self, schema_idx: usize, op_pos: usize, template_idx: usize) -> f32 {
        let tmpl = &catalog()[template_idx];
        if tmpl.idx == 0 {
            return 1.0;
        }
        let base_dc = match tmpl.depth {
            1 => 1.35f32,
            2 => 2.25f32,
            _ => 3.30f32,
        };
        if let Some((gate, _, _, _)) = self.single_gate(schema_idx, op_pos, template_idx) {
            if gate > 0.0 {
                // Strictly >= depth-1 cost (1.35) so depth-2/3 macros NEVER artificially outscore depth-1 primitives!
                let macro_dc = 1.45f32;
                return base_dc.powf(1.0 - gate) * macro_dc.powf(gate);
            }
        }
        base_dc
    }

    #[inline]
    pub fn logit_boost(&self, schema_idx: usize, op_pos: usize, template_idx: usize) -> f32 {
        if let Some((gate, _, boost, _)) = self.single_gate(schema_idx, op_pos, template_idx) {
            if gate > 0.0 {
                return gate * boost;
            }
        }
        0.0
    }

    #[inline]
    pub fn program_used_epigenetic_macro(&self, sp: &StateProgram) -> bool {
        if self.is_all_methylated() {
            return false;
        }
        for id in &self.idiom_proposals {
            if id.gate > 0.0 && id.program == *sp {
                return true;
            }
        }
        for (p, &t) in sp.op_templates.iter().enumerate() {
            if let Some((g, _, _, _)) = self.single_gate(sp.schema_idx, p, t) {
                if g > 0.0 {
                    return true;
                }
            }
        }
        false
    }

    #[inline]
    pub fn program_used_idiom(&self, sp: &StateProgram) -> bool {
        self.idiom_proposals
            .iter()
            .any(|id| id.gate > 0.0 && id.program == *sp)
    }

    /// Bounded MDL compression ONLY for actively demethylated macros (`gate > 0`).
    /// When all macros are methylated (`gate == 0`), returns exact `sp.base_mdl()`.
    #[inline]
    pub fn program_effective_mdl(&self, sp: &StateProgram) -> f32 {
        if self.is_all_methylated() {
            return sp.base_mdl();
        }
        let mut mdl = SCHEMAS[sp.schema_idx].mdl_bits;
        for (p, &t) in sp.op_templates.iter().enumerate() {
            mdl += self.effective_mdl(sp.schema_idx, p, t);
        }
        for id in &self.idiom_proposals {
            if id.gate > 0.0 && id.program == *sp {
                mdl = (mdl - id.gate * id.mdl_discount).max(SCHEMAS[sp.schema_idx].mdl_bits + 2.0);
                break;
            }
        }
        mdl
    }

    pub fn fired_macro_ids(&self) -> Vec<String> {
        let mut ids = Vec::with_capacity(self.active_count());
        for s in &self.single_op_gates {
            ids.push(s.macro_id.clone());
        }
        for id in &self.idiom_proposals {
            ids.push(id.macro_id.clone());
        }
        ids
    }
}

fn best_injective_assignment(
    n_ops: usize,
    op_sims: &[Vec<f32>],
    edge_scores: &[Vec<f32>],
    noop_scores: &[f32],
) -> Option<(Vec<usize>, f32, f32, f32)> {
    let n_roles = op_sims.len();
    if n_roles == 0 || n_roles > n_ops {
        return None;
    }

    let mut used = vec![false; n_ops];
    let mut cur = vec![0usize; n_roles];
    let mut best_assign: Option<Vec<usize>> = None;
    let mut best_score = f32::NEG_INFINITY;
    let mut best_min_sim = 0.0f32;
    let mut best_mean_sim = 0.0f32;

    #[allow(clippy::too_many_arguments)]
    fn dfs(
        r: usize,
        n_roles: usize,
        n_ops: usize,
        used: &mut [bool],
        cur: &mut [usize],
        acc_score: f32,
        min_sim: f32,
        sum_sim: f32,
        op_sims: &[Vec<f32>],
        edge_scores: &[Vec<f32>],
        noop_scores: &[f32],
        best_assign: &mut Option<Vec<usize>>,
        best_score: &mut f32,
        best_min_sim: &mut f32,
        best_mean_sim: &mut f32,
    ) {
        if r == n_roles {
            let mut total = acc_score;
            for p in 0..n_ops {
                if !used[p] {
                    total += noop_scores[p];
                }
            }
            if total > *best_score {
                *best_score = total;
                *best_assign = Some(cur.to_vec());
                *best_min_sim = min_sim;
                *best_mean_sim = sum_sim / (n_roles as f32);
            }
            return;
        }
        for p in 0..n_ops {
            if used[p] {
                continue;
            }
            used[p] = true;
            cur[r] = p;
            let sim = op_sims[r][p];
            dfs(
                r + 1,
                n_roles,
                n_ops,
                used,
                cur,
                acc_score + edge_scores[r][p],
                min_sim.min(sim),
                sum_sim + sim,
                op_sims,
                edge_scores,
                noop_scores,
                best_assign,
                best_score,
                best_min_sim,
                best_mean_sim,
            );
            used[p] = false;
        }
    }

    dfs(
        0,
        n_roles,
        n_ops,
        &mut used,
        &mut cur,
        0.0,
        f32::INFINITY,
        0.0,
        op_sims,
        edge_scores,
        noop_scores,
        &mut best_assign,
        &mut best_score,
        &mut best_min_sim,
        &mut best_mean_sim,
    );

    best_assign.map(|a| (a, best_score, best_min_sim, best_mean_sim))
}

impl EpigeneticMacroLib {
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
            global_world_mean: [0.0; D_WORLD],
            global_op_mean: [0.0; D_OP],
            lofo_val_worlds: 0,
            lofo_base_solve_rate: 0.0,
            lofo_final_solve_rate: 0.0,
            lofo_base_mean_rank: 0.0,
            lofo_final_mean_rank: 0.0,
        }
    }

    pub fn count_unlocked(&self) -> usize {
        self.entries.iter().filter(|e| e.is_demethylatable()).count()
    }

    pub fn count_methylated(&self) -> usize {
        self.entries.len().saturating_sub(self.count_unlocked())
    }

    pub fn count_self_silenced(&self) -> usize {
        self.entries.iter().filter(|e| e.self_silenced).count()
    }

    pub fn evaluate_world_gates(
        &self,
        world_ctx: &[f32; D_WORLD],
        phi_ops: &[[f32; D_OP]],
        compass_scores: &CompassScores,
        enabled_mask: Option<&[bool]>,
        force_unmethylated: bool,
    ) -> WorldGateActivation {
        let n_ops = phi_ops.len();
        let total = self.entries.len();
        let unlocked = self.count_unlocked();

        if total == 0 || n_ops == 0 {
            return WorldGateActivation::all_methylated(total, unlocked);
        }

        let (pi_schema, _) = softmax_vec(&compass_scores.schema_logits);
        let mut pi_ops: Vec<Vec<[f32; N_TEMPLATES]>> =
            vec![vec![[0.0f32; N_TEMPLATES]; n_ops]; N_SCHEMAS];
        for s in 0..N_SCHEMAS {
            let compat = schema_compat_templates(s);
            for p in 0..n_ops {
                let raw: Vec<f32> = compat
                    .iter()
                    .map(|&t| compass_scores.op_logits[s][p][t])
                    .collect();
                let (probs, _) = softmax_vec(&raw);
                for (ci, &t) in compat.iter().enumerate() {
                    pi_ops[s][p][t] = probs[ci];
                }
            }
        }

        // Negative control: unmethylated fixed macros (bypasses epigenetic silencing & shunting!)
        if force_unmethylated {
            let mut single_op_gates = Vec::new();
            let mut single_lookup = HashMap::new();
            let mut idiom_proposals = Vec::new();
            let mut seen_progs: HashMap<StateProgram, usize> = HashMap::new();
            let cat = catalog();
            for (idx, m) in self.entries.iter().enumerate() {
                if let Some(mask) = enabled_mask {
                    if !mask[idx] {
                        continue;
                    }
                }
                match &m.kind {
                    MacroKind::SingleOp {
                        schema_idx,
                        template_idx,
                    } => {
                        for p in 0..n_ops {
                            let key = (*schema_idx, p, *template_idx);
                            if !single_lookup.contains_key(&key) {
                                single_lookup.insert(key, (1.0, m.macro_mdl, m.priority_boost, idx));
                                single_op_gates.push(SingleOpActivation {
                                    macro_idx: idx,
                                    macro_id: m.macro_id.clone(),
                                    schema_idx: *schema_idx,
                                    op_pos: p,
                                    template_idx: *template_idx,
                                    gate: 1.0,
                                    macro_mdl: m.macro_mdl,
                                    priority_boost: m.priority_boost,
                                });
                            }
                        }
                    }
                    MacroKind::CompositeIdiom {
                        schema_idx,
                        active_roles,
                    } => {
                        if active_roles.len() <= n_ops {
                            let mut op_templates = vec![0usize; n_ops];
                            for (r, &t) in active_roles.iter().enumerate() {
                                op_templates[r] = t;
                            }
                            let mask_w: u8 = op_templates
                                .iter()
                                .fold(0, |acc, &t| acc | cat[t].writes_mask);
                            if mask_w == SCHEMAS[*schema_idx].full_writes_mask() {
                                let sp = StateProgram {
                                    schema_idx: *schema_idx,
                                    op_templates,
                                };
                                if !seen_progs.contains_key(&sp) {
                                    seen_progs.insert(sp.clone(), idx);
                                    idiom_proposals.push(IdiomActivation {
                                        macro_idx: idx,
                                        macro_id: m.macro_id.clone(),
                                        program: sp,
                                        gate: 1.0,
                                        joint_score: 1.0,
                                        mdl_discount: 2.0,
                                    });
                                }
                            }
                        }
                    }
                }
            }
            let active_n = single_op_gates.len() + idiom_proposals.len();
            return WorldGateActivation {
                single_op_gates,
                idiom_proposals,
                total_macros: total,
                lofo_unlocked_macros: total,
                silenced_macros: total.saturating_sub(active_n.min(total)),
                max_gate: if active_n > 0 { 1.0 } else { 0.0 },
                single_lookup,
                schema_lift: [0.0; N_SCHEMAS],
            };
        }

        // Standard Epigenetic / Apical Gating Mode
        let mut raw_singles: Vec<(f32, SingleOpActivation)> = Vec::new();
        let mut raw_idioms: Vec<(f32, IdiomActivation)> = Vec::new();
        let cat = catalog();
        let max_pi_schema = pi_schema.iter().copied().fold(0.0f32, f32::max);

        for (idx, m) in self.entries.iter().enumerate() {
            if let Some(mask) = enabled_mask {
                if !mask[idx] {
                    continue;
                }
                if m.self_silenced || m.negative_methylation >= 0.99 {
                    continue;
                }
            } else if !m.is_demethylatable() {
                continue;
            }

            let s_idx = m.kind.schema_idx();
            let basal_s = pi_schema[s_idx];
            // Larkum Basal Schema Dominance: a macro CANNOT hijack a world whose basal compass
            // strongly favors a different schema!
            let min_abs_s = m.promoter.tau_basal_schema.max(0.04);
            if basal_s < min_abs_s || basal_s < 0.20 * max_pi_schema {
                continue;
            }

            let sw = m.promoter.score_world(world_ctx, &self.global_world_mean);
            if sw < m.promoter.tau_world {
                continue;
            }
            let w_excess = ((sw - m.promoter.tau_world) / (1.0 - m.promoter.tau_world).max(0.05))
                .clamp(0.0, 1.0);
            let methyl_factor = (1.0 - m.negative_methylation).clamp(0.0, 1.0);
            let lofo_weight = 1.0 + m.lofo_utility.max(0.0).min(2.5);

            match &m.kind {
                MacroKind::SingleOp {
                    schema_idx,
                    template_idx,
                } => {
                    let mut best_p: Option<(usize, f32, f32)> = None;
                    for p in 0..n_ops {
                        let basal_op = pi_ops[*schema_idx][p][*template_idx];
                        if basal_op < m.promoter.tau_basal_op {
                            continue;
                        }
                        let sop = m.promoter.score_op(0, &phi_ops[p], &self.global_op_mean);
                        if sop < m.promoter.tau_op {
                            continue;
                        }
                        let op_excess = ((sop - m.promoter.tau_op)
                            / (1.0 - m.promoter.tau_op).max(0.05))
                            .clamp(0.0, 1.0);
                        let gate = ((0.45 + 0.55 * (0.45 * w_excess + 0.55 * op_excess))
                            * methyl_factor)
                            .clamp(0.0, 1.0);
                        let rank_sc = gate * lofo_weight * (0.35 + basal_s) * (0.35 + basal_op);
                        if best_p.map(|b| rank_sc > b.2).unwrap_or(true) {
                            best_p = Some((p, gate, rank_sc));
                        }
                    }
                    if let Some((p_win, gate, rank_sc)) = best_p {
                        if gate > 0.0 {
                            raw_singles.push((
                                rank_sc,
                                SingleOpActivation {
                                    macro_idx: idx,
                                    macro_id: m.macro_id.clone(),
                                    schema_idx: *schema_idx,
                                    op_pos: p_win,
                                    template_idx: *template_idx,
                                    gate,
                                    macro_mdl: m.macro_mdl,
                                    priority_boost: m.priority_boost,
                                },
                            ));
                        }
                    }
                }
                MacroKind::CompositeIdiom {
                    schema_idx,
                    active_roles,
                } => {
                    let n_roles = active_roles.len();
                    if n_roles == 0 || n_roles > n_ops || n_roles != m.promoter.role_op_means.len()
                    {
                        continue;
                    }
                    let mut op_sims = vec![vec![0.0f32; n_ops]; n_roles];
                    let mut edge_scores = vec![vec![-50.0f32; n_ops]; n_roles];
                    let mut noop_scores = vec![0.0f32; n_ops];
                    for p in 0..n_ops {
                        noop_scores[p] = 0.35 * pi_ops[*schema_idx][p][0].max(1e-6).ln();
                    }
                    for (r, &t_r) in active_roles.iter().enumerate() {
                        for p in 0..n_ops {
                            let sim = m.promoter.score_op(r, &phi_ops[p], &self.global_op_mean);
                            op_sims[r][p] = sim;
                            let b_prob = pi_ops[*schema_idx][p][t_r].max(1e-6);
                            edge_scores[r][p] = 2.8 * sim + 1.0 * b_prob.ln();
                        }
                    }
                    let Some((assign, joint_edge, min_sim, mean_sim)) =
                        best_injective_assignment(n_ops, &op_sims, &edge_scores, &noop_scores)
                    else {
                        continue;
                    };
                    if mean_sim < m.promoter.tau_op || min_sim < 0.72 * m.promoter.tau_op {
                        continue;
                    }
                    let mut basal_joint_lp = basal_s.max(1e-6).ln();
                    let mut all_basal_ok = true;
                    let mut op_templates = vec![0usize; n_ops];
                    for (r, &t_r) in active_roles.iter().enumerate() {
                        let p = assign[r];
                        let bp = pi_ops[*schema_idx][p][t_r];
                        if bp < m.promoter.tau_basal_op * 0.5 {
                            all_basal_ok = false;
                            break;
                        }
                        basal_joint_lp += bp.max(1e-6).ln();
                        op_templates[p] = t_r;
                    }
                    if !all_basal_ok {
                        continue;
                    }
                    let mask_w: u8 = op_templates
                        .iter()
                        .fold(0, |acc, &t| acc | cat[t].writes_mask);
                    if mask_w != SCHEMAS[*schema_idx].full_writes_mask() {
                        continue;
                    }
                    let op_excess = ((mean_sim - m.promoter.tau_op)
                        / (1.0 - m.promoter.tau_op).max(0.05))
                        .clamp(0.0, 1.0);
                    let gate = ((0.45 + 0.55 * (0.45 * w_excess + 0.55 * op_excess))
                        * methyl_factor)
                        .clamp(0.0, 1.0);
                    if gate > 0.0 {
                        let sp = StateProgram {
                            schema_idx: *schema_idx,
                            op_templates,
                        };
                        let rank_sc =
                            basal_joint_lp + 0.40 * joint_edge + 1.6 * gate * lofo_weight;
                        let mdl_disc = (m.base_mdl - m.macro_mdl).clamp(0.0, 2.4);
                        raw_idioms.push((
                            rank_sc,
                            IdiomActivation {
                                macro_idx: idx,
                                macro_id: m.macro_id.clone(),
                                program: sp,
                                gate,
                                joint_score: rank_sc,
                                mdl_discount: mdl_disc,
                            },
                        ));
                    }
                }
            }
        }

        // Lateral Shunting Inhibition — SingleOp
        raw_singles.sort_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then_with(|| a.1.macro_idx.cmp(&b.1.macro_idx))
        });
        let mut single_op_gates: Vec<SingleOpActivation> = Vec::new();
        let mut single_lookup: HashMap<(usize, usize, usize), (f32, f32, f32, usize)> =
            HashMap::new();
        let mut seen_sp_pos: HashMap<(usize, usize), bool> = HashMap::new();
        let mut schema_lift = [0.0f32; N_SCHEMAS];
        let mut max_gate = 0.0f32;

        for (_, act) in raw_singles {
            if seen_sp_pos.contains_key(&(act.schema_idx, act.op_pos)) {
                continue;
            }
            seen_sp_pos.insert((act.schema_idx, act.op_pos), true);
            single_lookup.insert(
                (act.schema_idx, act.op_pos, act.template_idx),
                (act.gate, act.macro_mdl, act.priority_boost, act.macro_idx),
            );
            // Focused schema lift inside the strictly bounded epigenetic burst stream!
            let lift = (0.55 * act.gate).min(0.65);
            if lift > schema_lift[act.schema_idx] {
                schema_lift[act.schema_idx] = lift;
            }
            max_gate = max_gate.max(act.gate);
            single_op_gates.push(act);
            if single_op_gates.len() >= MAX_ACTIVE_SINGLE_OP_WORLD {
                break;
            }
        }

        // Lateral Shunting Inhibition — CompositeIdiom
        raw_idioms.sort_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then_with(|| a.1.macro_idx.cmp(&b.1.macro_idx))
        });
        let mut idiom_proposals: Vec<IdiomActivation> = Vec::new();
        let mut seen_progs: HashMap<StateProgram, bool> = HashMap::new();
        for (_, act) in raw_idioms {
            if seen_progs.contains_key(&act.program) {
                continue;
            }
            seen_progs.insert(act.program.clone(), true);
            max_gate = max_gate.max(act.gate);
            idiom_proposals.push(act);
            if idiom_proposals.len() >= MAX_ACTIVE_IDIOMS_WORLD {
                break;
            }
        }

        let fired_unique = single_op_gates.len() + idiom_proposals.len();
        WorldGateActivation {
            single_op_gates,
            idiom_proposals,
            total_macros: total,
            lofo_unlocked_macros: unlocked,
            silenced_macros: total.saturating_sub(fired_unique.min(total)),
            max_gate,
            single_lookup,
            schema_lift,
        }
    }

    pub fn to_json(&self) -> JsonVal {
        let pack = |v: &[f32]| -> JsonVal {
            JsonVal::Arr(
                v.iter()
                    .map(|&x| JsonVal::Num((x as f64 * 1e5).round() / 1e5))
                    .collect(),
            )
        };
        JsonVal::obj(vec![
            ("total_macros", JsonVal::Num(self.entries.len() as f64)),
            ("unlocked_macros", JsonVal::Num(self.count_unlocked() as f64)),
            ("methylated_macros", JsonVal::Num(self.count_methylated() as f64)),
            (
                "self_silenced_macros",
                JsonVal::Num(self.count_self_silenced() as f64),
            ),
            ("lofo_val_worlds", JsonVal::Num(self.lofo_val_worlds as f64)),
            ("lofo_base_solve_rate", JsonVal::Num(self.lofo_base_solve_rate)),
            ("lofo_final_solve_rate", JsonVal::Num(self.lofo_final_solve_rate)),
            ("lofo_base_mean_rank", JsonVal::Num(self.lofo_base_mean_rank)),
            ("lofo_final_mean_rank", JsonVal::Num(self.lofo_final_mean_rank)),
            ("global_world_mean", pack(&self.global_world_mean)),
            ("global_op_mean", pack(&self.global_op_mean)),
            (
                "entries",
                JsonVal::Arr(self.entries.iter().map(|e| e.to_json()).collect()),
            ),
        ])
    }

    pub fn from_json(v: &JsonVal) -> Result<Self, String> {
        let arr = v
            .get("entries")
            .and_then(|x| x.as_arr())
            .ok_or("EpigeneticMacroLib missing entries")?;
        let mut entries = Vec::with_capacity(arr.len());
        for item in arr {
            entries.push(EpigeneticMacro::from_json(item)?);
        }
        let unpack_w = |k: &str| -> [f32; D_WORLD] {
            let mut out = [0.0f32; D_WORLD];
            if let Some(a) = v.get(k).and_then(|x| x.as_arr()) {
                for (i, x) in a.iter().take(D_WORLD).enumerate() {
                    out[i] = x.as_f32().unwrap_or(0.0);
                }
            }
            out
        };
        let unpack_o = |k: &str| -> [f32; D_OP] {
            let mut out = [0.0f32; D_OP];
            if let Some(a) = v.get(k).and_then(|x| x.as_arr()) {
                for (i, x) in a.iter().take(D_OP).enumerate() {
                    out[i] = x.as_f32().unwrap_or(0.0);
                }
            }
            out
        };
        Ok(Self {
            entries,
            global_world_mean: unpack_w("global_world_mean"),
            global_op_mean: unpack_o("global_op_mean"),
            lofo_val_worlds: v.get("lofo_val_worlds").and_then(|x| x.as_usize()).unwrap_or(0),
            lofo_base_solve_rate: v
                .get("lofo_base_solve_rate")
                .and_then(|x| x.as_f64())
                .unwrap_or(0.0),
            lofo_final_solve_rate: v
                .get("lofo_final_solve_rate")
                .and_then(|x| x.as_f64())
                .unwrap_or(0.0),
            lofo_base_mean_rank: v
                .get("lofo_base_mean_rank")
                .and_then(|x| x.as_f64())
                .unwrap_or(0.0),
            lofo_final_mean_rank: v
                .get("lofo_final_mean_rank")
                .and_then(|x| x.as_f64())
                .unwrap_or(0.0),
        })
    }
}

// =============================================================================
// Local Fisher + dCaAP Promoter Fitting + Sleep LOFO Induction
// (100% synthetic Sleep worlds, 0 BP, 0 W^T, 0 Test Leakage!)
// =============================================================================

fn compute_mean_var<const D: usize>(samples: &[[f32; D]]) -> ([f32; D], [f32; D]) {
    let mut mean = [0.0f32; D];
    let mut var = [0.04f32; D];
    if samples.is_empty() {
        return (mean, var);
    }
    let inv_n = 1.0 / (samples.len() as f32);
    for s in samples {
        for d in 0..D {
            mean[d] += s[d] * inv_n;
        }
    }
    var.fill(0.0);
    for s in samples {
        for d in 0..D {
            let diff = s[d] - mean[d];
            var[d] += diff * diff * inv_n;
        }
    }
    (mean, var)
}

/// Purely local closed-form Fisher linear discriminant weights & bias (0 BP, 0 W^T!).
fn fit_local_fisher<const D: usize>(
    pos_samples: &[[f32; D]],
    neg_mean: &[f32; D],
    neg_var: &[f32; D],
) -> ([f32; D], [f32; D], [f32; D], f32) {
    let (pos_mean, pos_var) = compute_mean_var(pos_samples);
    let mut inv_std = [1.0f32; D];
    let mut w = [0.0f32; D];
    let mut norm_sq = 0.0f32;
    for d in 0..D {
        inv_std[d] = (1.0 / (pos_var[d].sqrt() + 0.14)).clamp(0.6, 5.5);
        let wd = (pos_mean[d] - neg_mean[d]) / (pos_var[d] + neg_var[d] + 0.04);
        w[d] = wd.clamp(-12.0, 12.0);
        norm_sq += w[d] * w[d];
    }
    // Rescale so projection variance is well-conditioned for sigmoid
    let norm = norm_sq.sqrt().max(1e-6);
    let target_norm = 4.2f32;
    for d in 0..D {
        w[d] = w[d] * (target_norm / norm);
    }
    // Center bias at midpoint between positive and negative projections
    let mut mu_p = 0.0f32;
    let mut mu_n = 0.0f32;
    for d in 0..D {
        mu_p += w[d] * pos_mean[d];
        mu_n += w[d] * neg_mean[d];
    }
    let bias = -0.5 * (mu_p + mu_n);
    (pos_mean, inv_std, w, bias)
}

fn calibrate_threshold(
    pos_scores: &[f32],
    neg_scores: &[f32],
    default_tau: f32,
    min_tau: f32,
) -> f32 {
    if pos_scores.is_empty() {
        return default_tau;
    }
    let mut best_tau = default_tau;
    let mut best_f = -1.0f32;
    let n_pos = pos_scores.len() as f32;
    let n_neg = neg_scores.len().max(1) as f32;
    for step in 0..28 {
        let tau = min_tau + (step as f32) * ((0.88 - min_tau) / 27.0);
        let tp = pos_scores.iter().filter(|&&s| s >= tau).count() as f32;
        let fp = neg_scores.iter().filter(|&&s| s >= tau).count() as f32;
        if tp <= 0.0 {
            continue;
        }
        let recall = tp / n_pos;
        let fpr = fp / n_neg;
        // Precision-weighted F_0.6 under 2.5:1 negative prior suppresses false fires
        let prec = recall / (recall + 2.5 * fpr + 1e-6);
        let beta2 = 0.36f32;
        let f_sc = (1.0 + beta2) * prec * recall / (beta2 * prec + recall + 1e-6);
        if f_sc > best_f {
            best_f = f_sc;
            best_tau = tau;
        }
    }
    best_tau.clamp(min_tau, 0.88)
}

/// Induces candidate macros (SingleOp depth 2-3 + CompositeIdiom multi-op motifs) strictly from
/// synthetic Sleep `train_dreams`, fits local Fisher+dCaAP promoters (0 BP, 0 W^T), and runs
/// exact empirical Leave-One-Macro-Out (`LOFO`) on independent held-out `lofo_val_dreams`!
pub fn induce_and_lofo_verify_macros(
    train_dreams: &[DreamWorld],
    lofo_val_dreams: &[DreamWorld],
    val_scores: &[CompassScores],
    target_macros: usize,
    lofo_budget: usize,
) -> EpigeneticMacroLib {
    let target_macros = target_macros.max(1);
    let cat = catalog();

    let mut all_w: Vec<[f32; D_WORLD]> = Vec::with_capacity(train_dreams.len());
    let mut all_o: Vec<[f32; D_OP]> = Vec::with_capacity(train_dreams.len() * 3);
    for dw in train_dreams {
        all_w.push(dw.world_ctx);
        for op_f in &dw.phi_ops {
            all_o.push(*op_f);
        }
    }
    let (global_world_mean, global_world_var) = compute_mean_var(&all_w);
    let (global_op_mean, global_op_var) = compute_mean_var(&all_o);

    // 1. Harvest SingleOp (depth >= 2) and CompositeIdiom (all regimes, weighted by MDL complexity!)
    let mut single_buckets: BTreeMap<(usize, usize), Vec<(usize, usize)>> = BTreeMap::new();
    let mut idiom_buckets: BTreeMap<(usize, Vec<usize>), Vec<(usize, Vec<(usize, usize)>)>> =
        BTreeMap::new();

    for (wi, dw) in train_dreams.iter().enumerate() {
        let s = dw.true_prog.schema_idx;
        let mut active_pairs: Vec<(usize, usize)> = Vec::new();
        for (p, &t) in dw.true_prog.op_templates.iter().enumerate() {
            if t != 0 {
                active_pairs.push((t, p));
                if cat[t].depth >= 2 {
                    single_buckets.entry((s, t)).or_default().push((wi, p));
                }
            }
        }
        if !active_pairs.is_empty() && active_pairs.len() <= 4 {
            active_pairs.sort_by_key(|&(t, _)| t);
            let roles: Vec<usize> = active_pairs.iter().map(|&(t, _)| t).collect();
            let mask_w: u8 = roles.iter().fold(0, |acc, &t| acc | cat[t].writes_mask);
            if mask_w == SCHEMAS[s].full_writes_mask() {
                idiom_buckets
                    .entry((s, roles))
                    .or_default()
                    .push((wi, active_pairs));
            }
        }
    }

    // MDL-compression priority ranking (prioritizes high-savings depth 2-3 & multi-op idioms
    // over trivial 1-op depth-1 primitives, using ONLY synthetic Sleep dreams!)
    let mut single_ranked: Vec<(f32, (usize, usize), Vec<(usize, usize)>)> = single_buckets
        .into_iter()
        .map(|((s, t), occs)| {
            let prio = (occs.len() as f32) * (cat[t].base_mdl - 3.5).max(1.0);
            (prio, (s, t), occs)
        })
        .collect();
    single_ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    let mut idiom_ranked: Vec<(f32, (usize, Vec<usize>), Vec<(usize, Vec<(usize, usize)>)>)> =
        idiom_buckets
            .into_iter()
            .map(|((s, roles), occs)| {
                let max_d = roles.iter().map(|&t| cat[t].depth).max().unwrap_or(1);
                let role_mdl: f32 = roles.iter().map(|&t| cat[t].base_mdl).sum();
                let complexity_w = (role_mdl + 2.5 * (max_d as f32 - 1.0) + 1.5 * (roles.len() as f32 - 1.0)).max(1.0);
                // Require non-trivial mechanisms (>=2 roles OR depth >= 2) to rank ahead of single-op d1
                let nontrivial = if roles.len() >= 2 || max_d >= 2 { 1.0 } else { 0.15 };
                let prio = (occs.len() as f32) * complexity_w * nontrivial;
                (prio, (s, roles), occs)
            })
            .collect();
    idiom_ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    // Priority-ordered selection with mild schema representation:
    // keep top high-MDL SingleOps (depth 2-3 across S2/S3 schemas) and high-complexity CompositeIdioms
    // (across S1/S2/S3 schemas), strictly mined from synthetic Sleep dreams (0 test leakage!).
    let max_singles = if target_macros <= 32 {
        (target_macros * 7 / 12).max(14) // 14 SingleOp + 10 CompositeIdiom for target=24
    } else {
        single_ranked.len().min(48)
    };
    let max_idioms = target_macros.saturating_sub(max_singles.min(single_ranked.len()));

    let mut entries: Vec<EpigeneticMacro> = Vec::with_capacity(target_macros);

    for (_, (s, t), occs) in single_ranked.into_iter().take(max_singles) {
        if target_macros <= 32 && occs.len() < 2 {
            continue;
        }
        let mut pos_w = Vec::with_capacity(occs.len());
        let mut pos_o = Vec::with_capacity(occs.len());
        let mut pos_world_set: HashMap<usize, bool> = HashMap::new();
        for &(wi, p) in &occs {
            pos_w.push(train_dreams[wi].world_ctx);
            pos_o.push(train_dreams[wi].phi_ops[p]);
            pos_world_set.insert(wi, true);
        }
        let (w_mean, w_inv_std, w_contrast, w_bias) =
            fit_local_fisher(&pos_w, &global_world_mean, &global_world_var);
        let (o_mean, o_inv_std, o_contrast, o_bias) =
            fit_local_fisher(&pos_o, &global_op_mean, &global_op_var);

        let mut prom = EpigeneticPromoter {
            world_mean: w_mean,
            world_inv_std: w_inv_std,
            world_contrast: w_contrast,
            world_bias: w_bias,
            role_op_means: vec![o_mean],
            role_op_inv_stds: vec![o_inv_std],
            role_op_contrasts: vec![o_contrast],
            role_op_biases: vec![o_bias],
            tau_world: 0.58,
            tau_op: 0.55,
            tau_basal_schema: 0.015,
            tau_basal_op: 0.010,
        };

        let mut pos_ws = Vec::with_capacity(pos_w.len());
        let mut neg_ws = Vec::new();
        for (wi, dw) in train_dreams.iter().enumerate() {
            let sc = prom.score_world(&dw.world_ctx, &global_world_mean);
            if pos_world_set.contains_key(&wi) {
                pos_ws.push(sc);
            } else if wi % 4 == 0 {
                neg_ws.push(sc);
            }
        }
        let mut pos_os = Vec::with_capacity(pos_o.len());
        let mut neg_os = Vec::new();
        for &(wi, p) in &occs {
            pos_os.push(prom.score_op(0, &train_dreams[wi].phi_ops[p], &global_op_mean));
            for (op_i, phi) in train_dreams[wi].phi_ops.iter().enumerate() {
                if op_i != p {
                    neg_os.push(prom.score_op(0, phi, &global_op_mean));
                }
            }
        }
        prom.tau_world = calibrate_threshold(&pos_ws, &neg_ws, 0.58, 0.42);
        prom.tau_op = calibrate_threshold(&pos_os, &neg_os, 0.55, 0.42);

        let mid = format!("ES{}_S{}_{}", entries.len(), s, cat[t].id);
        entries.push(EpigeneticMacro::new_methylated(
            mid,
            MacroKind::SingleOp {
                schema_idx: s,
                template_idx: t,
            },
            occs.len(),
            prom,
        ));
    }

    for (_, (s, roles), occs) in idiom_ranked.into_iter().take(max_idioms) {
        if target_macros <= 32 && occs.len() < 2 {
            continue;
        }
        let n_roles = roles.len();
        let mut pos_w = Vec::with_capacity(occs.len());
        let mut role_pos_o: Vec<Vec<[f32; D_OP]>> = vec![Vec::with_capacity(occs.len()); n_roles];
        let mut pos_world_set: HashMap<usize, bool> = HashMap::new();
        for (wi, pairs) in &occs {
            pos_w.push(train_dreams[*wi].world_ctx);
            pos_world_set.insert(*wi, true);
            for (r, &(_, p)) in pairs.iter().enumerate() {
                role_pos_o[r].push(train_dreams[*wi].phi_ops[p]);
            }
        }
        let (w_mean, w_inv_std, w_contrast, w_bias) =
            fit_local_fisher(&pos_w, &global_world_mean, &global_world_var);
        let mut r_means = Vec::with_capacity(n_roles);
        let mut r_inv_stds = Vec::with_capacity(n_roles);
        let mut r_contrasts = Vec::with_capacity(n_roles);
        let mut r_biases = Vec::with_capacity(n_roles);
        for r in 0..n_roles {
            let (om, oi, oc, ob) = fit_local_fisher(&role_pos_o[r], &global_op_mean, &global_op_var);
            r_means.push(om);
            r_inv_stds.push(oi);
            r_contrasts.push(oc);
            r_biases.push(ob);
        }

        let mut prom = EpigeneticPromoter {
            world_mean: w_mean,
            world_inv_std: w_inv_std,
            world_contrast: w_contrast,
            world_bias: w_bias,
            role_op_means: r_means,
            role_op_inv_stds: r_inv_stds,
            role_op_contrasts: r_contrasts,
            role_op_biases: r_biases,
            tau_world: 0.55,
            tau_op: 0.52,
            tau_basal_schema: 0.012,
            tau_basal_op: 0.008,
        };

        let mut pos_ws = Vec::with_capacity(pos_w.len());
        let mut neg_ws = Vec::new();
        for (wi, dw) in train_dreams.iter().enumerate() {
            let sc = prom.score_world(&dw.world_ctx, &global_world_mean);
            if pos_world_set.contains_key(&wi) {
                pos_ws.push(sc);
            } else if wi % 4 == 0 {
                neg_ws.push(sc);
            }
        }
        let mut pos_os = Vec::new();
        let mut neg_os = Vec::new();
        for (wi, pairs) in &occs {
            for (r, &(_, p)) in pairs.iter().enumerate() {
                pos_os.push(prom.score_op(r, &train_dreams[*wi].phi_ops[p], &global_op_mean));
                for (op_i, phi) in train_dreams[*wi].phi_ops.iter().enumerate() {
                    if op_i != p {
                        neg_os.push(prom.score_op(r, phi, &global_op_mean));
                    }
                }
            }
        }
        prom.tau_world = calibrate_threshold(&pos_ws, &neg_ws, 0.55, 0.40);
        prom.tau_op = calibrate_threshold(&pos_os, &neg_os, 0.52, 0.40);

        let mid = format!("EC{}_S{}_R{}", entries.len(), s, n_roles);
        entries.push(EpigeneticMacro::new_methylated(
            mid,
            MacroKind::CompositeIdiom {
                schema_idx: s,
                active_roles: roles,
            },
            occs.len(),
            prom,
        ));
        if entries.len() >= target_macros {
            break;
        }
    }

    // Fill scaling stress slots up to `target_macros` (e.g. 200) with real executable Sleep tail/niche variants
    if entries.len() < target_macros && !train_dreams.is_empty() {
        let mut cursor = 0usize;
        while entries.len() < target_macros && cursor < train_dreams.len() * 3 {
            let dw = &train_dreams[cursor % train_dreams.len()];
            let s = dw.true_prog.schema_idx;
            let compat_d23: Vec<usize> = schema_compat_templates(s)
                .iter()
                .copied()
                .filter(|&t| cat[t].depth >= 2)
                .collect();
            let mut active_roles: Vec<usize> = dw
                .true_prog
                .op_templates
                .iter()
                .copied()
                .filter(|&t| t != 0)
                .collect();
            if !compat_d23.is_empty() && !active_roles.is_empty() {
                let alt_t = compat_d23[cursor % compat_d23.len()];
                active_roles[0] = alt_t;
                active_roles.sort_unstable();
                let mask_w: u8 = active_roles.iter().fold(0, |acc, &t| acc | cat[t].writes_mask);
                if mask_w == SCHEMAS[s].full_writes_mask() && active_roles.len() <= 4 {
                    let n_roles = active_roles.len();
                    let (wm, wi_s, wc, wb) =
                        fit_local_fisher(&[dw.world_ctx], &global_world_mean, &global_world_var);
                    let mut r_means = Vec::with_capacity(n_roles);
                    let mut r_inv = Vec::with_capacity(n_roles);
                    let mut r_ctr = Vec::with_capacity(n_roles);
                    let mut r_b = Vec::with_capacity(n_roles);
                    for r in 0..n_roles {
                        let phi = dw.phi_ops[r % dw.phi_ops.len()];
                        let (om, oi, oc, ob) =
                            fit_local_fisher(&[phi], &global_op_mean, &global_op_var);
                        r_means.push(om);
                        r_inv.push(oi);
                        r_ctr.push(oc);
                        r_b.push(ob);
                    }
                    let prom = EpigeneticPromoter {
                        world_mean: wm,
                        world_inv_std: wi_s,
                        world_contrast: wc,
                        world_bias: wb,
                        role_op_means: r_means,
                        role_op_inv_stds: r_inv,
                        role_op_contrasts: r_ctr,
                        role_op_biases: r_b,
                        tau_world: 0.58,
                        tau_op: 0.54,
                        tau_basal_schema: 0.015,
                        tau_basal_op: 0.010,
                    };
                    let mid = format!("EN{}_S{}_R{}", entries.len(), s, n_roles);
                    entries.push(EpigeneticMacro::new_methylated(
                        mid,
                        MacroKind::CompositeIdiom {
                            schema_idx: s,
                            active_roles,
                        },
                        1,
                        prom,
                    ));
                }
            }
            cursor += 1;
        }
    }

    let mut lib = EpigeneticMacroLib {
        entries,
        global_world_mean,
        global_op_mean,
        lofo_val_worlds: lofo_val_dreams.len(),
        lofo_base_solve_rate: 0.0,
        lofo_final_solve_rate: 0.0,
        lofo_base_mean_rank: 0.0,
        lofo_final_mean_rank: 0.0,
    };

    if lofo_val_dreams.is_empty() || lib.entries.is_empty() {
        return lib;
    }

    // =========================================================================
    // 2. Empirical LOFO Verification on Independent Held-Out Sleep Validation Set
    // =========================================================================
    let n_val = lofo_val_dreams.len();
    let base_cfg = EpigeneticSearchConfig {
        budget: lofo_budget,
        eps_floor: 0.25,
        mode: EpigeneticSearchMode::EpigeneticNoMacros,
        noisy: false,
    };
    let epi_cfg = EpigeneticSearchConfig {
        budget: lofo_budget,
        eps_floor: 0.25,
        mode: EpigeneticSearchMode::Epigenetic,
        noisy: false,
    };

    let mut base_solved = vec![false; n_val];
    let mut base_rank = vec![lofo_budget + 1; n_val];
    let mut base_rivals = vec![0usize; n_val];
    for (wi, dw) in lofo_val_dreams.iter().enumerate() {
        let res = synthesize_epigenetic(&dw.world, Some(&val_scores[wi]), &lib, &base_cfg, None);
        let ok = res.n_rivals > 0 && res.train_err == 0 && res.val_err == 0;
        base_solved[wi] = ok;
        base_rank[wi] = res.first_solution_rank.unwrap_or(lofo_budget + 1);
        base_rivals[wi] = res.n_rivals;
    }
    lib.lofo_base_solve_rate =
        base_solved.iter().filter(|&&b| b).count() as f64 / (n_val as f64);
    lib.lofo_base_mean_rank =
        base_rank.iter().map(|&r| r as f64).sum::<f64>() / (n_val as f64);

    let world_utility = |ok: bool, rank: usize, rivals: usize, base_riv: usize| -> f32 {
        let s = if ok { 1.0f32 } else { 0.0f32 };
        let r_gain = ((lofo_budget + 1).saturating_sub(rank)) as f32 / (lofo_budget as f32);
        let div_pen = if ok && rivals < base_riv && base_riv > 1 {
            0.04
        } else {
            0.0
        };
        s + 0.50 * r_gain - div_pen
    };
    let base_util: Vec<f32> = (0..n_val)
        .map(|w| world_utility(base_solved[w], base_rank[w], base_rivals[w], base_rivals[w]))
        .collect();

    // Stage 1: Marginal screening with Anti-Interference Per-Regime Guard (Zero-Cost Invariant!)
    let m_len = lib.entries.len();
    let mut mask = vec![false; m_len];
    let mut stage1_survivors: Vec<usize> = Vec::new();

    for mi in 0..m_len {
        mask[mi] = true;
        let mut fired_cnt = 0usize;
        let mut helpful_cnt = 0usize;
        let mut harmful_cnt = 0usize;
        let mut delta_solve = 0.0f32;
        let mut delta_rank = 0.0f32;
        let mut delta_util = 0.0f32;
        let mut reg_delta_solve = [0.0f32; 4];

        for (wi, dw) in lofo_val_dreams.iter().enumerate() {
            let gates = lib.evaluate_world_gates(
                &dw.world_ctx,
                &dw.phi_ops,
                &val_scores[wi],
                Some(&mask),
                false,
            );
            if gates.is_all_methylated() {
                continue;
            }
            fired_cnt += 1;
            let res =
                synthesize_epigenetic(&dw.world, Some(&val_scores[wi]), &lib, &epi_cfg, Some(&mask));
            let ok = res.n_rivals > 0 && res.train_err == 0 && res.val_err == 0;
            let rk = res.first_solution_rank.unwrap_or(lofo_budget + 1);
            let u = world_utility(ok, rk, res.n_rivals, base_rivals[wi]);
            let du = u - base_util[wi];
            let ds = (if ok { 1.0 } else { 0.0 }) - (if base_solved[wi] { 1.0 } else { 0.0 });
            delta_util += du;
            delta_solve += ds;
            reg_delta_solve[dw.regime.min(3)] += ds;
            delta_rank += (base_rank[wi] as f32 - rk as f32) / (lofo_budget as f32);
            if du > 0.008 {
                helpful_cnt += 1;
            } else if du < -0.005 {
                harmful_cnt += 1;
            }
        }
        mask[mi] = false;

        let non_helpful = fired_cnt.saturating_sub(helpful_cnt);
        let opp_cost = 0.012 * (non_helpful as f32) + 0.15 * (harmful_cnt as f32);
        let net_u = delta_util - opp_cost;
        // Anti-Interference Guard: forbid net regression on primitive/threshold regimes (0+1)
        // or severe regression (> 1 world) on any regime!
        let depth1_regressed = (reg_delta_solve[0] + reg_delta_solve[1]) < -1e-4;
        let severe_reg_regression = reg_delta_solve.iter().any(|&ds| ds < -1.01);
        let any_regime_regressed = depth1_regressed || severe_reg_regression;
        lib.entries[mi].lofo_delta_solve = delta_solve;
        lib.entries[mi].lofo_delta_rank = delta_rank;
        lib.entries[mi].lofo_utility = if any_regime_regressed {
            net_u.min(-0.01)
        } else {
            net_u
        };

        if !any_regime_regressed && net_u > 0.0 && helpful_cnt >= 1 {
            stage1_survivors.push(mi);
        }
    }

    // Stage 2: Joint Leave-One-Macro-Out (`LOFO`) verification
    let mut active_mask = vec![false; m_len];
    for &mi in &stage1_survivors {
        active_mask[mi] = true;
    }

    for _pass in 0..2 {
        let mut joint_util = vec![0.0f32; n_val];
        let mut joint_solved = vec![false; n_val];
        let mut joint_rank = vec![lofo_budget + 1; n_val];
        let mut world_fired_macros: Vec<Vec<usize>> = vec![Vec::new(); n_val];

        for (wi, dw) in lofo_val_dreams.iter().enumerate() {
            let gates = lib.evaluate_world_gates(
                &dw.world_ctx,
                &dw.phi_ops,
                &val_scores[wi],
                Some(&active_mask),
                false,
            );
            for s in &gates.single_op_gates {
                world_fired_macros[wi].push(s.macro_idx);
            }
            for id in &gates.idiom_proposals {
                world_fired_macros[wi].push(id.macro_idx);
            }
            if gates.is_all_methylated() {
                joint_util[wi] = base_util[wi];
                joint_solved[wi] = base_solved[wi];
                joint_rank[wi] = base_rank[wi];
            } else {
                let res = synthesize_epigenetic(
                    &dw.world,
                    Some(&val_scores[wi]),
                    &lib,
                    &epi_cfg,
                    Some(&active_mask),
                );
                let ok = res.n_rivals > 0 && res.train_err == 0 && res.val_err == 0;
                let rk = res.first_solution_rank.unwrap_or(lofo_budget + 1);
                joint_solved[wi] = ok;
                joint_rank[wi] = rk;
                joint_util[wi] = world_utility(ok, rk, res.n_rivals, base_rivals[wi]);
            }
        }

        let mut to_methylate: Vec<usize> = Vec::new();
        for mi in 0..m_len {
            if !active_mask[mi] {
                continue;
            }
            let affected: Vec<usize> = (0..n_val)
                .filter(|&wi| world_fired_macros[wi].contains(&mi))
                .collect();
            if affected.is_empty() {
                lib.entries[mi].lofo_utility = 0.0;
                to_methylate.push(mi);
                continue;
            }
            active_mask[mi] = false;
            let mut lofo_u = 0.0f32;
            let mut lofo_s = 0.0f32;
            let mut lofo_r = 0.0f32;
            let mut wasted = 0usize;
            for &wi in &affected {
                let dw = &lofo_val_dreams[wi];
                let res_wo = synthesize_epigenetic(
                    &dw.world,
                    Some(&val_scores[wi]),
                    &lib,
                    &epi_cfg,
                    Some(&active_mask),
                );
                let ok_wo = res_wo.n_rivals > 0 && res_wo.train_err == 0 && res_wo.val_err == 0;
                let rk_wo = res_wo.first_solution_rank.unwrap_or(lofo_budget + 1);
                let u_wo = world_utility(ok_wo, rk_wo, res_wo.n_rivals, base_rivals[wi]);
                let diff_u = joint_util[wi] - u_wo;
                lofo_u += diff_u;
                lofo_s += (if joint_solved[wi] { 1.0 } else { 0.0 })
                    - (if ok_wo { 1.0 } else { 0.0 });
                lofo_r += (rk_wo as f32 - joint_rank[wi] as f32) / (lofo_budget as f32);
                if diff_u <= 0.004 {
                    wasted += 1;
                }
            }
            active_mask[mi] = true;

            let net_lofo = lofo_u - 0.010 * (wasted as f32);
            lib.entries[mi].lofo_delta_solve = lofo_s;
            lib.entries[mi].lofo_delta_rank = lofo_r;
            lib.entries[mi].lofo_utility = net_lofo;
            if net_lofo <= 0.0 {
                to_methylate.push(mi);
            }
        }
        if to_methylate.is_empty() {
            break;
        }
        for mi in to_methylate {
            active_mask[mi] = false;
        }
    }

    for mi in 0..m_len {
        lib.entries[mi].lofo_verified = active_mask[mi] && lib.entries[mi].lofo_utility > 0.0;
    }

    let mut final_solved = 0usize;
    let mut final_rank_sum = 0usize;
    for (wi, dw) in lofo_val_dreams.iter().enumerate() {
        let res = synthesize_epigenetic(&dw.world, Some(&val_scores[wi]), &lib, &epi_cfg, None);
        if res.n_rivals > 0 && res.train_err == 0 && res.val_err == 0 {
            final_solved += 1;
        }
        final_rank_sum += res.first_solution_rank.unwrap_or(lofo_budget + 1);
    }
    lib.lofo_final_solve_rate = final_solved as f64 / (n_val as f64);
    lib.lofo_final_mean_rank = final_rank_sum as f64 / (n_val as f64);

    if lib.lofo_final_solve_rate + 1e-6 < lib.lofo_base_solve_rate {
        for e in &mut lib.entries {
            e.lofo_verified = false;
        }
        lib.lofo_final_solve_rate = lib.lofo_base_solve_rate;
        lib.lofo_final_mean_rank = lib.lofo_base_mean_rank;
    }

    lib
}

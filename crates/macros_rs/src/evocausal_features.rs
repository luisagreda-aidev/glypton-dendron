//! Exact EvoCausal Equivariant Behavioral Feature Extractor (D_WORLD=32, D_OP=48)
//! and Universal 4-Regime Synthetic DSL Dream Generator (read-only physics compatibility
//! for EXP-D5, zero test world leakage).

use std::collections::{HashMap, HashSet};

use crate::evocausal_dsl::{
    catalog, schema_compat_templates, CompiledWorld, Decoder, Outcome, RawExample, SlotKind,
    SlotVal, StateProgram, N_SCHEMAS, N_TEMPLATES, SCHEMAS,
};
use crate::rng::Rng;

pub const D_OP: usize = 48;
pub const D_WORLD: usize = 32;
// 1. Equivariant Behavioral Feature Extractor (D_WORLD = 32, D_OP = 48)
// =============================================================================

#[inline]
fn safe_rate(num: f32, den: f32, default: f32) -> f32 {
    if den > 0.0 {
        num / den
    } else {
        default
    }
}

fn outcome_entropy(counts: &HashMap<&Outcome, usize>, total: usize) -> f32 {
    if total == 0 {
        return 0.0;
    }
    let mut vals: Vec<usize> = counts.values().copied().filter(|&c| c > 0).collect();
    vals.sort_unstable();
    let n = total as f32;
    let mut h = 0.0f32;
    for c in vals {
        let p = c as f32 / n;
        h -= p * p.log2();
    }
    h
}

/// Extracts `(world_ctx [32], phi_ops [n_ops][48])` strictly invariant/equivariant to any
/// renaming or permutation of `ops`, `keys`, and `vals`. Uses ONLY `world.train`.
pub fn extract_equivariant_features(world: &CompiledWorld) -> ([f32; D_WORLD], Vec<[f32; D_OP]>) {
    let n_ops = world.ops_sorted.len();
    let obs = &world.train;
    if n_ops == 0 || obs.is_empty() {
        return ([0.0; D_WORLD], vec![[0.0; D_OP]; n_ops]);
    }

    let n_obs = obs.len();
    // Collect outcomes and determine renaming-invariant binary projection `ys`
    let mut out_counts: HashMap<&Outcome, usize> = HashMap::new();
    let mut has_null_y = 0usize;
    let mut all_binary_01 = true;
    for ex in obs {
        if let Some(ref y) = ex.y {
            *out_counts.entry(y).or_insert(0) += 1;
            match y {
                Outcome::Null => {
                    has_null_y += 1;
                    all_binary_01 = false;
                }
                Outcome::Str(s) if s == "0" || s == "1" => {}
                _ => {
                    all_binary_01 = false;
                }
            }
        }
    }

    let n_distinct_y = out_counts.len();
    let total_entropy = outcome_entropy(&out_counts, n_obs);

    // Build ys in {0.0, 1.0} strictly invariant to op/key/val renaming!
    let mut ys: Vec<f32> = Vec::with_capacity(n_obs);
    for ex in obs {
        let val = match &ex.y {
            Some(Outcome::Str(s)) if all_binary_01 => {
                if s == "1" {
                    1.0
                } else {
                    0.0
                }
            }
            Some(Outcome::Null) => 0.0,
            Some(Outcome::Str(s)) => {
                if has_null_y > 0 {
                    1.0
                } else if let Some(&(_, last_v)) = ex.key_evs.last() {
                    if world.val_strings[last_v as usize] == *s {
                        1.0
                    } else {
                        0.0
                    }
                } else {
                    0.0
                }
            }
            None => 0.0,
        };
        ys.push(val);
    }
    let mean_y: f32 = ys.iter().sum::<f32>() / (n_obs as f32);

    // Global accumulators
    let mut has_qarg_cnt = 0usize;
    let mut last_val_qarg_ok = 0usize;
    let mut last_val_qarg_den = 0usize;
    let mut last_val_eq_y_cnt = 0usize;
    let mut first_val_eq_y_cnt = 0usize;
    let mut prev_dist_val_eq_y_cnt = 0usize;
    let mut total_key_evs = 0usize;
    let mut other_key_frac_acc = 0.0f32;
    let mut rep_y1 = 0.0f32;
    let mut rep_n = 0.0f32;
    let mut norep_y1 = 0.0f32;
    let mut norep_n = 0.0f32;
    let mut len0_y1 = 0.0f32;
    let mut len0_n = 0.0f32;
    let mut len1_y1 = 0.0f32;
    let mut len1_n = 0.0f32;
    let mut len3p_y1 = 0.0f32;
    let mut len3p_n = 0.0f32;

    // Collision group tables (equivalence classes invariant to bijections of op/key/val)
    let mut r0_groups: HashMap<(Option<u16>, u16, Option<u16>), Vec<usize>> = HashMap::new();
    let mut ms_groups: HashMap<(Vec<(u16, u16, u16)>, u16, Option<u16>), Vec<usize>> =
        HashMap::new();
    let mut seq_groups: HashMap<(Vec<(u16, u16)>, u16, Option<u16>), Vec<usize>> = HashMap::new();
    let mut full_ms_groups: HashMap<(Vec<(u16, u16, u16)>, u16, Option<u16>), Vec<usize>> =
        HashMap::new();

    // Per-op accumulators (indexed by 0..n_ops)
    let mut op_tot_c = vec![0.0f32; n_ops];
    let mut op_pres_n = vec![0.0f32; n_ops];
    let mut op_pres_y = vec![0.0f32; n_ops];
    let mut op_abs_n = vec![0.0f32; n_ops];
    let mut op_abs_y = vec![0.0f32; n_ops];
    let mut op_last_n = vec![0.0f32; n_ops];
    let mut op_last_y = vec![0.0f32; n_ops];
    let mut op_first_n = vec![0.0f32; n_ops];
    let mut op_first_y = vec![0.0f32; n_ops];
    let mut op_odd_n = vec![0.0f32; n_ops];
    let mut op_odd_y = vec![0.0f32; n_ops];
    let mut op_even_n = vec![0.0f32; n_ops];
    let mut op_even_y = vec![0.0f32; n_ops];

    let mut op_pure_n = vec![[0.0f32; 4]; n_ops]; // pure len 1, 2, 3, >=4
    let mut op_pure_y = vec![[0.0f32; 4]; n_ops];
    let mut op_c_n = vec![[0.0f32; 5]; n_ops]; // c == 0, 1, 2, 3, >=4
    let mut op_c_y = vec![[0.0f32; 5]; n_ops];
    let mut op_mod3_n = vec![[0.0f32; 3]; n_ops];
    let mut op_mod3_y = vec![[0.0f32; 3]; n_ops];

    let mut op_after_n = vec![0.0f32; n_ops];
    let mut op_after_y = vec![0.0f32; n_ops];
    let mut op_before_n = vec![0.0f32; n_ops];
    let mut op_before_y = vec![0.0f32; n_ops];

    let mut op_repval_n = vec![0.0f32; n_ops];
    let mut op_repval_y = vec![0.0f32; n_ops];
    let mut op_qarg_n = vec![0.0f32; n_ops];
    let mut op_qarg_y = vec![0.0f32; n_ops];
    let mut op_val_match_y_n = vec![0.0f32; n_ops];
    let mut op_val_match_y_ok = vec![0.0f32; n_ops];
    let mut op_first_val_match_ok = vec![0.0f32; n_ops];
    let mut op_prev_val_match_n = vec![0.0f32; n_ops];
    let mut op_prev_val_match_ok = vec![0.0f32; n_ops];
    let mut op_clr_n = vec![0.0f32; n_ops];
    let mut op_clr_ok = vec![0.0f32; n_ops];

    let mut op_mono_xy = vec![0.0f32; n_ops];
    let mut op_mono_xx = vec![0.0f32; n_ops];
    let mut op_bal_xy = vec![0.0f32; n_ops];
    let mut op_bal_xx = vec![0.0f32; n_ops];

    let mut op_other_key_n = vec![0.0f32; n_ops];
    let mut op_other_key_y = vec![0.0f32; n_ops];
    let mut op_all_odd_n = vec![0.0f32; n_ops];
    let mut op_all_odd_y = vec![0.0f32; n_ops];
    let mut op_all_even_n = vec![0.0f32; n_ops];
    let mut op_all_even_y = vec![0.0f32; n_ops];

    let mut op_pres_out_counts: Vec<HashMap<&Outcome, usize>> = vec![HashMap::new(); n_ops];

    // Pairwise interaction tables `[a * n_ops + b]`
    let nn = n_ops * n_ops;
    let mut pair_adj_n = vec![0.0f32; nn];
    let mut pair_adj_y = vec![0.0f32; nn];
    let mut pair_ord_n = vec![0.0f32; nn];
    let mut pair_ord_y = vec![0.0f32; nn];
    let mut pair_noprior_n = vec![0.0f32; nn];
    let mut pair_noprior_y = vec![0.0f32; nn];
    let mut pair_ge2_prior_n = vec![0.0f32; nn];
    let mut pair_ge2_prior_y = vec![0.0f32; nn];
    let mut pair_le1_prior_n = vec![0.0f32; nn];
    let mut pair_le1_prior_y = vec![0.0f32; nn];

    let mut counts_buf = vec![0usize; n_ops];
    let mut all_counts_buf = vec![0usize; n_ops];
    let mut other_counts_buf = vec![0usize; n_ops];
    let mut first_pos_buf = vec![usize::MAX; n_ops];
    let mut last_pos_buf = vec![usize::MAX; n_ops];
    let mut has_qarg_buf = vec![false; n_ops];
    let mut has_rep_buf = vec![false; n_ops];
    let mut last_val_of_op: Vec<Option<u16>> = vec![None; n_ops];
    let mut first_val_of_op: Vec<Option<u16>> = vec![None; n_ops];

    for (idx, ex) in obs.iter().enumerate() {
        let y = ys[idx];
        let y_opt = ex.y.as_ref();
        let n_ke = ex.key_evs.len();
        total_key_evs += n_ke;
        let other_evs = ex.all_evs.len().saturating_sub(n_ke);
        other_key_frac_acc += other_evs as f32 / (ex.all_evs.len().max(1) as f32);

        if ex.q_arg_id.is_some() {
            has_qarg_cnt += 1;
        }
        if n_ke == 0 {
            len0_n += 1.0;
            len0_y1 += y;
        } else if n_ke == 1 {
            len1_n += 1.0;
            len1_y1 += y;
        } else if n_ke >= 3 {
            len3p_n += 1.0;
            len3p_y1 += y;
        }

        // Group signatures for R0, multiset, key-seq, full-multiset collisions
        let last_val_opt = ex.key_evs.last().map(|&(_, v)| v);
        r0_groups
            .entry((last_val_opt, ex.q_key_id, ex.q_arg_id))
            .or_default()
            .push(idx);
        seq_groups
            .entry((ex.key_evs.clone(), ex.q_key_id, ex.q_arg_id))
            .or_default()
            .push(idx);

        // Multiset signature of key_evs
        let mut ms_map: HashMap<(u16, u16), u16> = HashMap::new();
        for &(op, v) in &ex.key_evs {
            *ms_map.entry((op, v)).or_insert(0) += 1;
        }
        let mut ms_vec: Vec<(u16, u16, u16)> =
            ms_map.into_iter().map(|((o, v), c)| (o, v, c)).collect();
        ms_vec.sort_unstable();
        ms_groups
            .entry((ms_vec, ex.q_key_id, ex.q_arg_id))
            .or_default()
            .push(idx);

        // Full trace multiset signature
        let mut fms_map: HashMap<(u16, u16), u16> = HashMap::new();
        for &(op, v) in &ex.all_evs {
            *fms_map.entry((op, v)).or_insert(0) += 1;
        }
        let mut fms_vec: Vec<(u16, u16, u16)> =
            fms_map.into_iter().map(|((o, v), c)| (o, v, c)).collect();
        fms_vec.sort_unstable();
        full_ms_groups
            .entry((fms_vec, ex.q_key_id, ex.q_arg_id))
            .or_default()
            .push(idx);

        // First/last/prev distinct val matches against y and q_arg
        let mut prev_distinct_val: Option<u16> = None;
        let mut cur_distinct_val: Option<u16> = None;
        for &(_, v) in &ex.key_evs {
            if cur_distinct_val != Some(v) {
                prev_distinct_val = cur_distinct_val;
                cur_distinct_val = Some(v);
            }
        }
        if let Some((last_op, last_v)) = ex.key_evs.last().copied() {
            let lop = last_op as usize;
            op_last_n[lop] += 1.0;
            op_last_y[lop] += y;
            if let Some(qa) = ex.q_arg_id {
                last_val_qarg_den += 1;
                if (last_v == qa) == (y > 0.5) {
                    last_val_qarg_ok += 1;
                }
            }
            if let Some(Outcome::Str(ref ys_str)) = y_opt {
                if world.val_strings[last_v as usize] == *ys_str {
                    last_val_eq_y_cnt += 1;
                }
                if let Some(pv) = prev_distinct_val {
                    op_prev_val_match_n[lop] += 1.0;
                    if world.val_strings[pv as usize] == *ys_str {
                        prev_dist_val_eq_y_cnt += 1;
                        op_prev_val_match_ok[lop] += 1.0;
                    }
                }
            }
            // Check ClrIfEqVal signal: last event has val == second-to-last event val
            if n_ke >= 2 && ex.key_evs[n_ke - 2].1 == last_v {
                op_clr_n[lop] += 1.0;
                if matches!(y_opt, Some(Outcome::Null)) || y < 0.5 {
                    op_clr_ok[lop] += 1.0;
                }
            }
        }
        if let Some((first_op, first_v)) = ex.key_evs.first().copied() {
            op_first_n[first_op as usize] += 1.0;
            op_first_y[first_op as usize] += y;
            if let Some(Outcome::Str(ref ys_str)) = y_opt {
                if world.val_strings[first_v as usize] == *ys_str {
                    first_val_eq_y_cnt += 1;
                }
            }
        }

        // Reset per-example scratch buffers
        counts_buf.fill(0);
        all_counts_buf.fill(0);
        other_counts_buf.fill(0);
        first_pos_buf.fill(usize::MAX);
        last_pos_buf.fill(usize::MAX);
        has_qarg_buf.fill(false);
        has_rep_buf.fill(false);
        last_val_of_op.fill(None);
        first_val_of_op.fill(None);

        for &(op, k, _) in &ex.full_evs {
            let o = op as usize;
            if o < n_ops {
                all_counts_buf[o] += 1;
                if k != ex.q_key_id {
                    other_counts_buf[o] += 1;
                }
            }
        }

        let mut has_consec_rep = false;
        for (t_i, &(op, v)) in ex.key_evs.iter().enumerate() {
            let o = op as usize;
            if o >= n_ops {
                continue;
            }
            counts_buf[o] += 1;
            if first_pos_buf[o] == usize::MAX {
                first_pos_buf[o] = t_i;
                first_val_of_op[o] = Some(v);
            }
            last_pos_buf[o] = t_i;
            last_val_of_op[o] = Some(v);
            if ex.q_arg_id == Some(v) {
                has_qarg_buf[o] = true;
            }
            if t_i > 0 && ex.key_evs[t_i - 1].1 == v {
                has_consec_rep = true;
                has_rep_buf[o] = true;
            }
        }

        if has_consec_rep {
            rep_n += 1.0;
            rep_y1 += y;
        } else {
            norep_n += 1.0;
            norep_y1 += y;
        }

        // Count distinct active ops in key_evs
        let mut distinct_ops = 0usize;
        let mut sole_op = 0usize;
        let mut min_fp = usize::MAX;
        let mut max_lp = 0usize;
        for o in 0..n_ops {
            let c = counts_buf[o];
            op_tot_c[o] += c as f32;
            if c > 0 {
                distinct_ops += 1;
                sole_op = o;
                min_fp = min_fp.min(first_pos_buf[o]);
                max_lp = max_lp.max(last_pos_buf[o]);
                op_pres_n[o] += 1.0;
                op_pres_y[o] += y;
                if let Some(yo) = y_opt {
                    *op_pres_out_counts[o].entry(yo).or_insert(0) += 1;
                }
                if let Some(lv) = last_val_of_op[o] {
                    op_val_match_y_n[o] += 1.0;
                    if let Some(Outcome::Str(ref ys_str)) = y_opt {
                        if world.val_strings[lv as usize] == *ys_str {
                            op_val_match_y_ok[o] += 1.0;
                        }
                    }
                }
                if let Some(fv) = first_val_of_op[o] {
                    if let Some(Outcome::Str(ref ys_str)) = y_opt {
                        if world.val_strings[fv as usize] == *ys_str {
                            op_first_val_match_ok[o] += 1.0;
                        }
                    }
                }
            } else {
                op_abs_n[o] += 1.0;
                op_abs_y[o] += y;
            }

            if c % 2 == 1 {
                op_odd_n[o] += 1.0;
                op_odd_y[o] += y;
            } else {
                op_even_n[o] += 1.0;
                op_even_y[o] += y;
            }
            let cb = c.min(4);
            op_c_n[o][cb] += 1.0;
            op_c_y[o][cb] += y;
            op_mod3_n[o][c % 3] += 1.0;
            op_mod3_y[o][c % 3] += y;

            if has_rep_buf[o] {
                op_repval_n[o] += 1.0;
                op_repval_y[o] += y;
            }
            if has_qarg_buf[o] {
                op_qarg_n[o] += 1.0;
                op_qarg_y[o] += y;
            }

            let c_cap = (c.min(5)) as f32;
            op_mono_xy[o] += (c_cap - 1.0) * (y - mean_y);
            op_mono_xx[o] += (c_cap - 1.0) * (c_cap - 1.0);

            let bal = (2.0 * c as f32 - n_ke as f32) / (n_ke.max(1) as f32);
            op_bal_xy[o] += bal * (y - mean_y);
            op_bal_xx[o] += bal * bal;

            if other_counts_buf[o] > 0 {
                op_other_key_n[o] += 1.0;
                op_other_key_y[o] += y;
            }
            if all_counts_buf[o] % 2 == 1 {
                op_all_odd_n[o] += 1.0;
                op_all_odd_y[o] += y;
            } else {
                op_all_even_n[o] += 1.0;
                op_all_even_y[o] += y;
            }
        }

        // Pure single-op traces (1x, 2x, 3x, 4+x repeat impulses!)
        if distinct_ops == 1 && n_ke >= 1 {
            let bin = (n_ke - 1).min(3);
            op_pure_n[sole_op][bin] += 1.0;
            op_pure_y[sole_op][bin] += y;
        }

        // Order relative to other ops
        if distinct_ops >= 2 {
            for o in 0..n_ops {
                if counts_buf[o] > 0 {
                    if last_pos_buf[o] == max_lp {
                        op_after_n[o] += 1.0;
                        op_after_y[o] += y;
                    }
                    if first_pos_buf[o] == min_fp {
                        op_before_n[o] += 1.0;
                        op_before_y[o] += y;
                    }
                }
            }
        }

        // Adjacent pairs `(oa, ob)`
        for t_i in 0..n_ke.saturating_sub(1) {
            let oa = ex.key_evs[t_i].0 as usize;
            let ob = ex.key_evs[t_i + 1].0 as usize;
            if oa != ob && oa < n_ops && ob < n_ops {
                pair_adj_n[oa * n_ops + ob] += 1.0;
                pair_adj_y[oa * n_ops + ob] += y;
            }
        }

        // General causal precedence & >=2 prior threshold gating: count of `oa` strictly before `last_pos[ob]`
        for ob in 0..n_ops {
            if counts_buf[ob] == 0 {
                continue;
            }
            let lp_b = last_pos_buf[ob];
            let mut prior_cts = [0usize; 16];
            for t_i in 0..lp_b {
                let oa = ex.key_evs[t_i].0 as usize;
                if oa < n_ops && oa < 16 {
                    prior_cts[oa] += 1;
                }
            }
            for oa in 0..n_ops {
                if oa == ob {
                    continue;
                }
                let idx_p = oa * n_ops + ob;
                let pc = if oa < 16 {
                    prior_cts[oa]
                } else {
                    ex.key_evs[..lp_b]
                        .iter()
                        .filter(|&&(o, _)| o as usize == oa)
                        .count()
                };
                if pc >= 1 {
                    pair_ord_n[idx_p] += 1.0;
                    pair_ord_y[idx_p] += y;
                } else {
                    pair_noprior_n[idx_p] += 1.0;
                    pair_noprior_y[idx_p] += y;
                }
                if pc >= 2 {
                    pair_ge2_prior_n[idx_p] += 1.0;
                    pair_ge2_prior_y[idx_p] += y;
                } else {
                    pair_le1_prior_n[idx_p] += 1.0;
                    pair_le1_prior_y[idx_p] += y;
                }
            }
        }
    }

    // Collision statistics (100% invariant to symbol renaming)
    let mut r0_col_groups = 0usize;
    let mut ms_col_groups = 0usize;
    let mut seq_col_groups = 0usize;
    let mut full_ms_col_groups = 0usize;
    let mut op_r0_diff = vec![0.0f32; n_ops];
    let mut op_ord_col = vec![0.0f32; n_ops];

    let has_conflict = |idxs: &[usize]| -> Option<(usize, usize)> {
        let y0 = &obs[idxs[0]].y;
        for &j in &idxs[1..] {
            if &obs[j].y != y0 {
                return Some((idxs[0], j));
            }
        }
        None
    };

    for idxs in r0_groups.values() {
        if let Some((i0, i1)) = has_conflict(idxs) {
            r0_col_groups += 1;
            let mut c0 = vec![0usize; n_ops];
            let mut c1 = vec![0usize; n_ops];
            for &(op, _) in &obs[i0].key_evs {
                c0[op as usize] += 1;
            }
            for &(op, _) in &obs[i1].key_evs {
                c1[op as usize] += 1;
            }
            for o in 0..n_ops {
                if c0[o] != c1[o] {
                    op_r0_diff[o] += 1.0;
                }
            }
        }
    }

    for idxs in ms_groups.values() {
        if let Some((i0, i1)) = has_conflict(idxs) {
            ms_col_groups += 1;
            for (&(a, _), &(b, _)) in obs[i0].key_evs.iter().zip(obs[i1].key_evs.iter()) {
                if a != b {
                    op_ord_col[a as usize] += 1.0;
                    op_ord_col[b as usize] += 1.0;
                }
            }
        }
    }

    for idxs in seq_groups.values() {
        if has_conflict(idxs).is_some() {
            seq_col_groups += 1;
        }
    }

    for idxs in full_ms_groups.values() {
        if has_conflict(idxs).is_some() {
            full_ms_col_groups += 1;
        }
    }

    // Assemble per-op feature vectors `phi_ops` (48 dims each)
    let mut phi_ops = vec![[0.0f32; D_OP]; n_ops];
    let mut last_vars: Vec<f32> = Vec::new();
    let mut max_parity_abs = 0.0f32;
    let mut max_mod3_spread = 0.0f32;
    let mut max_step12 = 0.0f32;
    let mut max_step23 = 0.0f32;
    let mut max_step34 = 0.0f32;
    let mut max_adj_asym_g = 0.0f32;
    let mut max_gate_en_g = 0.0f32;
    let mut max_gate_ge2_g = 0.0f32;
    let mut max_net_corr_g = 0.0f32;
    let mut max_scalar_delta_g = 0.0f32;
    let mut active_ops_cnt = 0usize;
    let mut non_comm_pairs = 0usize;
    let mut total_pairs = 0usize;

    for o in 0..n_ops {
        let freq_ratio = op_tot_c[o] / (total_key_evs.max(1) as f32);
        let pres_delta = safe_rate(op_pres_y[o], op_pres_n[o], mean_y) - mean_y;
        let abs_delta = safe_rate(op_abs_y[o], op_abs_n[o], mean_y) - mean_y;
        let last_rate = safe_rate(op_last_y[o], op_last_n[o], mean_y);
        let last_delta = last_rate - mean_y;
        let last_var = if op_last_n[o] >= 2.0 {
            let v = last_rate * (1.0 - last_rate);
            last_vars.push(v);
            v
        } else {
            0.25
        };
        let first_delta = safe_rate(op_first_y[o], op_first_n[o], mean_y) - mean_y;
        let parity_delta = safe_rate(op_odd_y[o], op_odd_n[o], mean_y)
            - safe_rate(op_even_y[o], op_even_n[o], mean_y);

        let pure1_d = safe_rate(op_pure_y[o][0], op_pure_n[o][0], mean_y) - mean_y;
        let pure2_d = safe_rate(op_pure_y[o][1], op_pure_n[o][1], mean_y) - mean_y;
        let pure3_d = safe_rate(op_pure_y[o][2], op_pure_n[o][2], mean_y) - mean_y;
        let pure4_d = safe_rate(op_pure_y[o][3], op_pure_n[o][3], mean_y) - mean_y;

        let r_c1 = safe_rate(op_c_y[o][1], op_c_n[o][1], mean_y);
        let r_c2 = safe_rate(op_c_y[o][2], op_c_n[o][2], mean_y);
        let r_c3 = safe_rate(op_c_y[o][3], op_c_n[o][3], mean_y);
        let r_c4p = safe_rate(op_c_y[o][4], op_c_n[o][4], mean_y);
        let r_ge2 = safe_rate(
            op_c_y[o][2] + op_c_y[o][3] + op_c_y[o][4],
            op_c_n[o][2] + op_c_n[o][3] + op_c_n[o][4],
            mean_y,
        );
        let r_ge3 = safe_rate(
            op_c_y[o][3] + op_c_y[o][4],
            op_c_n[o][3] + op_c_n[o][4],
            mean_y,
        );
        let step_1_2 = r_ge2 - r_c1;
        let step_2_3 = r_ge3 - r_c2;
        let step_3_4 = r_c4p - r_c3;

        let mono_slope =
            (op_mono_xy[o] / (op_mono_xx[o] * n_obs as f32).sqrt().max(0.1)).clamp(-1.0, 1.0);

        let mut m3_min = 1.0f32;
        let mut m3_max = 0.0f32;
        let mut m3_cnt = 0usize;
        for r in 0..3 {
            if op_mod3_n[o][r] > 0.0 {
                let rate = op_mod3_y[o][r] / op_mod3_n[o][r];
                m3_min = m3_min.min(rate);
                m3_max = m3_max.max(rate);
                m3_cnt += 1;
            }
        }
        let mod3_spread = if m3_cnt >= 2 { m3_max - m3_min } else { 0.0 };
        let mod3_r1_0 = safe_rate(op_mod3_y[o][1], op_mod3_n[o][1], mean_y)
            - safe_rate(op_mod3_y[o][0], op_mod3_n[o][0], mean_y);
        let mod3_r2_0 = safe_rate(op_mod3_y[o][2], op_mod3_n[o][2], mean_y)
            - safe_rate(op_mod3_y[o][0], op_mod3_n[o][0], mean_y);

        let order_asym = safe_rate(op_after_y[o], op_after_n[o], mean_y)
            - safe_rate(op_before_y[o], op_before_n[o], mean_y);

        // Pairwise order/gating statistics (sorted before averaging for exact permutation invariance!)
        let mut adj_diffs = Vec::new();
        let mut ord_diffs = Vec::new();
        let mut en_diffs = Vec::new();
        let mut rec_diffs = Vec::new();
        let mut en_ge2_max = 0.0f32;
        let mut rec_ge2_max = 0.0f32;

        for other in 0..n_ops {
            if other == o {
                continue;
            }
            let ab = o * n_ops + other;
            let ba = other * n_ops + o;
            if pair_adj_n[ab] > 0.0 && pair_adj_n[ba] > 0.0 {
                let d = (pair_adj_y[ab] / pair_adj_n[ab]) - (pair_adj_y[ba] / pair_adj_n[ba]);
                adj_diffs.push(d);
                total_pairs += 1;
                if d.abs() > 0.15 {
                    non_comm_pairs += 1;
                }
            }
            if pair_ord_n[ab] > 0.0 && pair_ord_n[ba] > 0.0 {
                let d = (pair_ord_y[ab] / pair_ord_n[ab]) - (pair_ord_y[ba] / pair_ord_n[ba]);
                ord_diffs.push(d);
            }
            if pair_ord_n[ab] > 0.0 && pair_noprior_n[ab] > 0.0 {
                let d =
                    (pair_ord_y[ab] / pair_ord_n[ab]) - (pair_noprior_y[ab] / pair_noprior_n[ab]);
                en_diffs.push(d);
            }
            if pair_ord_n[ba] > 0.0 && pair_noprior_n[ba] > 0.0 {
                let d =
                    (pair_ord_y[ba] / pair_ord_n[ba]) - (pair_noprior_y[ba] / pair_noprior_n[ba]);
                rec_diffs.push(d);
            }
            if pair_ge2_prior_n[ab] > 0.0 && pair_le1_prior_n[ab] > 0.0 {
                let d = ((pair_ge2_prior_y[ab] / pair_ge2_prior_n[ab])
                    - (pair_le1_prior_y[ab] / pair_le1_prior_n[ab]))
                    .abs();
                en_ge2_max = en_ge2_max.max(d);
            }
            if pair_ge2_prior_n[ba] > 0.0 && pair_le1_prior_n[ba] > 0.0 {
                let d = ((pair_ge2_prior_y[ba] / pair_ge2_prior_n[ba])
                    - (pair_le1_prior_y[ba] / pair_le1_prior_n[ba]))
                    .abs();
                rec_ge2_max = rec_ge2_max.max(d);
            }
        }

        let agg_stats = |v: &mut Vec<f32>| -> (f32, f32) {
            if v.is_empty() {
                return (0.0, 0.0);
            }
            v.sort_by(|a, b| a.total_cmp(b));
            let max_abs = v.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
            let mean = v.iter().sum::<f32>() / (v.len() as f32);
            (max_abs, mean)
        };
        let (max_adj_asym, mean_adj_asym) = agg_stats(&mut adj_diffs);
        let (max_ord_asym, mean_ord_asym) = agg_stats(&mut ord_diffs);
        let (gate_en_max, gate_en_mean) = agg_stats(&mut en_diffs);
        let (gate_rec_max, gate_rec_mean) = agg_stats(&mut rec_diffs);

        let repval_delta = safe_rate(op_repval_y[o], op_repval_n[o], mean_y) - mean_y;
        let qarg_delta = safe_rate(op_qarg_y[o], op_qarg_n[o], mean_y) - mean_y;
        let val_to_y = safe_rate(op_val_match_y_ok[o], op_val_match_y_n[o], 0.0);
        let first_val_to_y = safe_rate(op_first_val_match_ok[o], op_val_match_y_n[o], 0.0);
        let prev_val_to_y = safe_rate(op_prev_val_match_ok[o], op_prev_val_match_n[o], 0.0);
        let clr_rate = safe_rate(op_clr_ok[o], op_clr_n[o], 0.0);
        let net_corr =
            (op_bal_xy[o] / (op_bal_xx[o] * n_obs as f32).sqrt().max(0.1)).clamp(-1.0, 1.0);
        let scalar_pres_delta = safe_rate(op_other_key_y[o], op_other_key_n[o], mean_y) - mean_y;
        let scalar_parity_delta = safe_rate(op_all_odd_y[o], op_all_odd_n[o], mean_y)
            - safe_rate(op_all_even_y[o], op_all_even_n[o], mean_y);
        let r0_diff_rate = op_r0_diff[o] / (r0_col_groups.max(1) as f32);
        let ord_col_rate = (op_ord_col[o] / (2.0 * ms_col_groups.max(1) as f32)).min(1.0);
        let cond_h = outcome_entropy(&op_pres_out_counts[o], op_pres_n[o] as usize);
        let ent_drop = if op_pres_n[o] > 0.0 {
            (total_entropy - cond_h).clamp(-1.0, 2.0)
        } else {
            0.0
        };
        let activity = pres_delta
            .abs()
            .max(last_delta.abs())
            .max(parity_delta.abs())
            .max(max_ord_asym)
            .max(gate_en_max)
            .max(gate_rec_max)
            .max(scalar_pres_delta.abs())
            .max(step_1_2.abs())
            .max(step_2_3.abs())
            .max(step_3_4.abs())
            .max(val_to_y * 0.5);
        let is_silent_proxy = (1.0 - activity).clamp(0.0, 1.0);
        if is_silent_proxy < 0.85 {
            active_ops_cnt += 1;
        }

        max_parity_abs = max_parity_abs.max(parity_delta.abs());
        max_mod3_spread = max_mod3_spread.max(mod3_spread);
        max_step12 = max_step12.max(step_1_2.abs());
        max_step23 = max_step23.max(step_2_3.abs());
        max_step34 = max_step34.max(step_3_4.abs());
        max_adj_asym_g = max_adj_asym_g.max(max_adj_asym);
        max_gate_en_g = max_gate_en_g.max(gate_en_max);
        max_gate_ge2_g = max_gate_ge2_g.max(en_ge2_max);
        max_net_corr_g = max_net_corr_g.max(net_corr.abs());
        max_scalar_delta_g = max_scalar_delta_g.max(scalar_pres_delta.abs());

        phi_ops[o] = [
            freq_ratio,
            pres_delta,
            abs_delta,
            last_delta,
            last_var * 4.0,
            first_delta,
            parity_delta,
            parity_delta.abs(),
            pure1_d,
            pure2_d,
            pure3_d,
            pure4_d,
            r_c1 - mean_y,
            r_c2 - mean_y,
            r_c3 - mean_y,
            r_c4p - mean_y,
            step_1_2,
            step_2_3,
            step_3_4,
            mono_slope,
            mod3_spread,
            mod3_r1_0,
            mod3_r2_0,
            order_asym,
            order_asym.abs(),
            max_adj_asym,
            mean_adj_asym,
            max_ord_asym,
            mean_ord_asym,
            gate_en_max,
            gate_en_mean,
            gate_rec_max,
            gate_rec_mean,
            en_ge2_max,
            rec_ge2_max,
            repval_delta,
            qarg_delta,
            val_to_y,
            first_val_to_y,
            prev_val_to_y,
            clr_rate,
            net_corr,
            scalar_pres_delta,
            scalar_parity_delta,
            r0_diff_rate,
            ord_col_rate,
            ent_drop,
            is_silent_proxy,
        ];
    }

    last_vars.sort_by(|a, b| a.total_cmp(b));
    let mean_last_var = if last_vars.is_empty() {
        0.25
    } else {
        last_vars.iter().sum::<f32>() / (last_vars.len() as f32)
    };

    let world_ctx: [f32; D_WORLD] = [
        mean_y,
        4.0 * mean_y * (1.0 - mean_y),
        ((n_distinct_y.saturating_sub(1)) as f32 / 5.0).min(1.0),
        has_null_y as f32 / n_obs as f32,
        has_qarg_cnt as f32 / n_obs as f32,
        safe_rate(last_val_qarg_ok as f32, last_val_qarg_den as f32, 0.5),
        last_val_eq_y_cnt as f32 / n_obs as f32,
        prev_dist_val_eq_y_cnt as f32 / n_obs as f32,
        first_val_eq_y_cnt as f32 / n_obs as f32,
        r0_col_groups as f32 / r0_groups.len().max(1) as f32,
        ms_col_groups as f32 / ms_groups.len().max(1) as f32,
        seq_col_groups as f32 / seq_groups.len().max(1) as f32,
        full_ms_col_groups as f32 / full_ms_groups.len().max(1) as f32,
        ((total_key_evs as f32 / n_obs as f32) / 8.0).min(1.0),
        other_key_frac_acc / n_obs as f32,
        safe_rate(rep_y1, rep_n, mean_y) - safe_rate(norep_y1, norep_n, mean_y),
        mean_last_var * 4.0,
        (n_ops as f32 / 6.0).min(1.0),
        active_ops_cnt as f32 / n_ops.max(1) as f32,
        max_parity_abs,
        max_mod3_spread,
        max_step12,
        max_step23,
        max_step34,
        max_adj_asym_g,
        max_gate_en_g,
        max_gate_ge2_g,
        max_net_corr_g,
        max_scalar_delta_g,
        safe_rate(len0_y1, len0_n, mean_y),
        safe_rate(len3p_y1, len3p_n, mean_y) - safe_rate(len1_y1, len1_n, mean_y),
        safe_rate(non_comm_pairs as f32, total_pairs as f32, 0.0),
    ];

    (world_ctx, phi_ops)
}

// =============================================================================
// 3. Synthetic World Dreamer + GFlowNet TB + Mini-AZR Sleep Training
// =============================================================================

#[derive(Debug, Clone)]
pub struct DreamWorld {
    pub world: CompiledWorld,
    pub world_ctx: [f32; D_WORLD],
    pub phi_ops: Vec<[f32; D_OP]>,
    pub true_prog: StateProgram,
    pub regime: usize, // 0: depth-1, 1: threshold-k, 2: depth-2, 3: depth-3
}

fn pick_from<T: Copy>(rng: &mut Rng, slice: &[T]) -> T {
    slice[rng.gen_range(slice.len())]
}

/// Generates a non-degenerate synthetic world directly from our universal DSL (zero domain rules).
pub fn dream_world(rng: &mut Rng, regime: usize, id_num: usize) -> Option<DreamWorld> {
    let cat = catalog();
    let n_ops = match regime {
        0 | 1 => 2 + rng.gen_range(3), // 2..=4 (covers 3-op and 4-op counters/thresholds)
        _ => if rng.next_f32() < 0.75 { 2 + rng.gen_range(2) } else { 4 }, // 2..=4 weighted toward 2..3 for deep ASTs
    };
    let ops: Vec<String> = (0..n_ops).map(|i| format!("op_{}", i)).collect();
    let keys = ["k0", "k1"];
    let vals = ["v0", "v1", "v2"];

    for _attempt in 0..18 {
        let (schema_idx, op_templates, decoder) = match regime {
            0 => {
                // Depth-1 basic across Val / Int / Scalar / 2-slot Val
                let s_idx = pick_from(rng, &[0usize, 1, 2, 4, 5]);
                let compat_d1: Vec<usize> = schema_compat_templates(s_idx)
                    .iter()
                    .copied()
                    .filter(|&t| cat[t].depth == 1)
                    .collect();
                let mut binds = vec![0usize; n_ops];
                for b in &mut binds {
                    *b = pick_from(rng, &compat_d1);
                }
                let mask: u8 = binds.iter().fold(0, |acc, &t| acc | cat[t].writes_mask);
                if mask != SCHEMAS[s_idx].full_writes_mask() {
                    continue;
                }
                let dec = sample_decoder_for_schema(rng, s_idx, false);
                (s_idx, binds, dec)
            }
            1 => {
                // Threshold-k (k in {2, 3, 4}) on 1-slot or 2-slot counters
                let k = pick_from(rng, &[2i32, 3, 4]);
                let use_2slot = rng.next_f32() < 0.35;
                if !use_2slot {
                    let s_idx = if rng.next_f32() < 0.8 { 1 } else { 2 };
                    let inc_t = if k == 4 {
                        cat.iter().find(|t| t.id == "INC_SAT8_S0").unwrap().idx
                    } else {
                        cat.iter().find(|t| t.id == "INC_SAT4_S0").unwrap().idx
                    };
                    let aux_pool: Vec<usize> = ["SET_S0_0", "DEC_SAT_S0", "NO_OP"]
                        .iter()
                        .map(|name| cat.iter().find(|t| t.id == *name).unwrap().idx)
                        .collect();
                    let mut binds = vec![0usize; n_ops];
                    let inc_pos = rng.gen_range(n_ops);
                    if n_ops == 4 && rng.next_f32() < 0.55 {
                        let mut perm_aux = aux_pool.clone();
                        rng.shuffle(&mut perm_aux);
                        let mut a_i = 0usize;
                        for p in 0..n_ops {
                            if p == inc_pos {
                                binds[p] = inc_t;
                            } else {
                                binds[p] = perm_aux[a_i];
                                a_i += 1;
                            }
                        }
                    } else {
                        for p in 0..n_ops {
                            binds[p] = if p == inc_pos {
                                inc_t
                            } else {
                                pick_from(rng, &aux_pool)
                            };
                        }
                    }
                    let dec = if rng.next_f32() < 0.8 {
                        Decoder::GeSlotConst(0, k)
                    } else {
                        Decoder::EqSlotConst(0, k)
                    };
                    (s_idx, binds, dec)
                } else {
                    let s_idx = 3; // S2_INT_INT_KEY
                    let d2_thr: Vec<usize> = schema_compat_templates(s_idx)
                        .iter()
                        .copied()
                        .filter(|&t| {
                            cat[t].id.contains("GE2")
                                || cat[t].id.contains("GE3")
                                || cat[t].id.contains("GE4")
                        })
                        .collect();
                    let inc_t = cat.iter().find(|t| t.id == "INC_SAT4_S0").unwrap().idx;
                    let rst_t = cat.iter().find(|t| t.id == "SET_S0_0").unwrap().idx;
                    let mut binds = vec![0usize; n_ops];
                    let p_thr = rng.gen_range(n_ops);
                    let chosen_thr = pick_from(rng, &d2_thr);
                    binds[p_thr] = chosen_thr;
                    for p in 0..n_ops {
                        if p != p_thr {
                            binds[p] = if (cat[chosen_thr].writes_mask & 1) == 0 && p == (p_thr + 1) % n_ops {
                                inc_t
                            } else {
                                pick_from(rng, &[inc_t, rst_t, 0])
                            };
                        }
                    }
                    let mask: u8 = binds.iter().fold(0, |acc, &t| acc | cat[t].writes_mask);
                    if mask != SCHEMAS[s_idx].full_writes_mask() {
                        continue;
                    }
                    (s_idx, binds, Decoder::GeSlotConst(1, 1))
                }
            }
            2 => {
                // Depth-2 coupled 2-slot and 3-slot mechanisms (uniform over ALL depth-2 templates!)
                let all_d2: Vec<usize> = (0..N_TEMPLATES).filter(|&t| cat[t].depth == 2).collect();
                let chosen_d2 = pick_from(rng, &all_d2);
                // Pick minimal-slot compatible schema for chosen_d2
                let compat_schemas: Vec<usize> = (0..N_SCHEMAS)
                    .filter(|&s| cat[chosen_d2].compat_schemas[s])
                    .collect();
                let min_slots = compat_schemas.iter().map(|&s| SCHEMAS[s].n_slots).min().unwrap_or(2);
                let min_s: Vec<usize> = compat_schemas
                    .into_iter()
                    .filter(|&s| SCHEMAS[s].n_slots == min_slots)
                    .collect();
                let s_idx = pick_from(rng, &min_s);
                let compat = schema_compat_templates(s_idx);
                let d2: Vec<usize> = compat.iter().copied().filter(|&t| cat[t].depth == 2).collect();
                let d1: Vec<usize> = compat.iter().copied().filter(|&t| cat[t].depth == 1).collect();
                let mut binds = vec![0usize; n_ops];
                let p_d2 = rng.gen_range(n_ops);
                binds[p_d2] = chosen_d2;
                for p in 0..n_ops {
                    if p != p_d2 {
                        let pool = if !d2.is_empty() && rng.next_f32() < 0.25 { &d2 } else { &d1 };
                        binds[p] = pick_from(rng, pool);
                    }
                }
                ensure_slot_writers(rng, s_idx, &mut binds);
                let mask: u8 = binds.iter().fold(0, |acc, &t| acc | cat[t].writes_mask);
                if mask != SCHEMAS[s_idx].full_writes_mask() {
                    continue;
                }
                let dec = sample_decoder_for_schema(rng, s_idx, true);
                (s_idx, binds, dec)
            }
            _ => {
                // Depth-3 nested If/Seq & 3-slot coupled cascades (uniform over ALL depth-3 templates!)
                let all_d3: Vec<usize> = (0..N_TEMPLATES).filter(|&t| cat[t].depth == 3).collect();
                let chosen_d3 = pick_from(rng, &all_d3);
                let compat_schemas: Vec<usize> = (0..N_SCHEMAS)
                    .filter(|&s| cat[chosen_d3].compat_schemas[s])
                    .collect();
                let min_slots = compat_schemas.iter().map(|&s| SCHEMAS[s].n_slots).min().unwrap_or(2);
                let min_s: Vec<usize> = compat_schemas
                    .into_iter()
                    .filter(|&s| SCHEMAS[s].n_slots == min_slots)
                    .collect();
                let s_idx = pick_from(rng, &min_s);
                let compat = schema_compat_templates(s_idx);
                let d2: Vec<usize> = compat.iter().copied().filter(|&t| cat[t].depth == 2).collect();
                let d1: Vec<usize> = compat.iter().copied().filter(|&t| cat[t].depth == 1).collect();
                let mut binds = vec![0usize; n_ops];
                let p_d3 = rng.gen_range(n_ops);
                binds[p_d3] = chosen_d3;
                for p in 0..n_ops {
                    if p != p_d3 {
                        let pool = if !d2.is_empty() && rng.next_f32() < 0.30 {
                            &d2
                        } else {
                            &d1
                        };
                        binds[p] = pick_from(rng, pool);
                    }
                }
                ensure_slot_writers(rng, s_idx, &mut binds);
                let mask: u8 = binds.iter().fold(0, |acc, &t| acc | cat[t].writes_mask);
                if mask != SCHEMAS[s_idx].full_writes_mask() {
                    continue;
                }
                let dec = sample_decoder_for_schema(rng, s_idx, true);
                (s_idx, binds, dec)
            }
        };

        let sp = StateProgram {
            schema_idx,
            op_templates,
        };

        // Generate 36 rich diagnostic traces (28 train + 8 val)
        let mut raws = Vec::with_capacity(36);
        let q_uses_arg = matches!(decoder, Decoder::EqSlotQArg(_));

        // Deterministic impulse + repeat probes (1..=5 covers threshold k in {2,3,4} & 3-slot cascades!)
        let mut traces_spec: Vec<Vec<(usize, usize, usize)>> = Vec::with_capacity(36);
        traces_spec.push(vec![]);
        for o in 0..n_ops {
            traces_spec.push(vec![(o, 0, 0)]);
            traces_spec.push(vec![(o, 0, 0), (o, 0, 0)]);
            traces_spec.push(vec![(o, 0, 0), (o, 0, 0), (o, 0, 0)]);
            traces_spec.push(vec![(o, 0, 0), (o, 0, 0), (o, 0, 0), (o, 0, 0)]);
            traces_spec.push(vec![(o, 0, 0), (o, 0, 0), (o, 0, 0), (o, 0, 0), (o, 0, 0)]);
        }
        // Ordered pairs (a, b) and threshold-2 gated triples (a, a, b)
        for a in 0..n_ops {
            for b in 0..n_ops {
                if a != b && traces_spec.len() < 26 {
                    traces_spec.push(vec![(a, 0, 0), (b, 0, 1)]);
                    if traces_spec.len() < 26 {
                        traces_spec.push(vec![(a, 0, 0), (a, 0, 0), (b, 0, 1)]);
                    }
                }
            }
        }
        // Random diverse traces up to 36 total
        while traces_spec.len() < 36 {
            let len = 3 + rng.gen_range(8);
            let mut tr = Vec::with_capacity(len);
            for _ in 0..len {
                let o = rng.gen_range(n_ops);
                let k = if rng.next_f32() < 0.80 { 0 } else { 1 };
                let v = rng.gen_range(vals.len());
                tr.push((o, k, v));
            }
            traces_spec.push(tr);
        }
        rng.shuffle(&mut traces_spec);

        for tr_spec in &traces_spec {
            let trace: Vec<(String, String, String)> = tr_spec
                .iter()
                .map(|&(o, k, v)| (ops[o].clone(), keys[k].to_string(), vals[v].to_string()))
                .collect();
            let q_arg = if q_uses_arg {
                vals[rng.gen_range(vals.len())].to_string()
            } else {
                String::new()
            };
            raws.push(RawExample {
                trace,
                query: ("q".to_string(), keys[0].to_string(), q_arg),
                y: None,
            });
        }

        // Compile temporarily to compute exact ground-truth labels
        let tmp_world = CompiledWorld::compile(
            format!("dream_r{}_{}", regime, id_num),
            &ops,
            &raws[..28],
            &raws[28..],
            &[],
        );
        let mut train_labeled = tmp_world.train.clone();
        let mut distinct_train: HashSet<Outcome> = HashSet::new();
        for ex in &mut train_labeled {
            let regs = sp.eval_compiled(ex);
            let y = decoder.predict_fast(&regs, ex.q_arg_id, &tmp_world.val_strings);
            distinct_train.insert(y.clone());
            ex.y = Some(y);
        }
        // Require non-degenerate world (>= 2 distinct outcomes in train!)
        if distinct_train.len() < 2 {
            continue;
        }
        let mut val_labeled = tmp_world.val.clone();
        for ex in &mut val_labeled {
            let regs = sp.eval_compiled(ex);
            let y = decoder.predict_fast(&regs, ex.q_arg_id, &tmp_world.val_strings);
            ex.y = Some(y);
        }

        let world = CompiledWorld {
            world_id: tmp_world.world_id,
            ops_sorted: tmp_world.ops_sorted,
            val_strings: tmp_world.val_strings,
            val_intern: tmp_world.val_intern,
            train: train_labeled,
            val: val_labeled,
            test: Vec::new(),
        };
        let (world_ctx, phi_ops) = extract_equivariant_features(&world);
        return Some(DreamWorld {
            world,
            world_ctx,
            phi_ops,
            true_prog: sp,
            regime,
        });
    }
    None
}

fn ensure_slot_writers(rng: &mut Rng, schema_idx: usize, binds: &mut [usize]) {
    let cat = catalog();
    let sc = &SCHEMAS[schema_idx];
    let compat = schema_compat_templates(schema_idx);
    let needed = sc.full_writes_mask();
    let mut cur_mask: u8 = binds.iter().fold(0, |acc, &t| acc | cat[t].writes_mask);
    if cur_mask == needed {
        return;
    }
    for slot in 0..sc.n_slots {
        let bit = 1u8 << slot;
        if (cur_mask & bit) != 0 {
            continue;
        }
        let writers: Vec<usize> = compat
            .iter()
            .copied()
            .filter(|&t| (cat[t].writes_mask & bit) != 0 && cat[t].depth == 1)
            .collect();
        if writers.is_empty() {
            continue;
        }
        // Pick an op slot that isn't uniquely covering another needed bit (prefer NO_OP or depth 1)
        if let Some(pos) = binds.iter().position(|&t| t == 0 || cat[t].depth == 1) {
            binds[pos] = pick_from(rng, &writers);
            cur_mask = binds.iter().fold(0, |acc, &t| acc | cat[t].writes_mask);
        }
    }
}

fn sample_decoder_for_schema(rng: &mut Rng, schema_idx: usize, prefer_last_slot: bool) -> Decoder {
    let sc = &SCHEMAS[schema_idx];
    let last_s = (sc.n_slots - 1) as u8;
    if sc.n_slots == 1 {
        match sc.slots[0].kind {
            SlotKind::Val => {
                if rng.next_f32() < 0.55 {
                    Decoder::EqSlotQArg(0)
                } else {
                    Decoder::ReadSlot(0)
                }
            }
            SlotKind::Int => match rng.gen_range(4) {
                0 => Decoder::GeSlotConst(0, 1),
                1 => Decoder::GeSlotConst(0, 2),
                2 => Decoder::EqSlotConst(0, 1),
                _ => Decoder::EqSlotConst(0, 2),
            },
        }
    } else if sc.n_slots == 2 {
        match (sc.slots[0].kind, sc.slots[1].kind) {
            (SlotKind::Val, SlotKind::Val) => {
                if rng.next_f32() < 0.6 {
                    Decoder::ReadSlot(1)
                } else {
                    Decoder::EqSlotQArg(1)
                }
            }
            (SlotKind::Val, SlotKind::Int) => match rng.gen_range(3) {
                0 => Decoder::GeSlotConst(1, 1),
                1 => Decoder::GeSlotConst(1, 2),
                _ => Decoder::EqSlotConst(1, 1),
            },
            _ => match rng.gen_range(4) {
                0 => Decoder::GeSlotConst(1, 1),
                1 => Decoder::EqSlotConst(1, 1),
                2 => Decoder::XorSlots(0, 1),
                _ => Decoder::AndGeSlots(0, 1, 1, 1),
            },
        }
    } else {
        // 3 slots: prefer reading slot 2 (terminal cascade slot)
        if prefer_last_slot || rng.next_f32() < 0.75 {
            match rng.gen_range(3) {
                0 => Decoder::GeSlotConst(last_s, 1),
                1 => Decoder::EqSlotConst(last_s, 1),
                _ => Decoder::XorSlots(1, 2),
            }
        } else {
            Decoder::AndGeSlots(1, 1, 2, 1)
        }
    }
}

/// Auxiliary training reward `log R(p) = beta * acc(p) - gamma * mdl(p)` for GFlowNet TB ONLY
/// (NEVER used in verification or synthesis!).
pub fn aux_program_log_reward(sp: &StateProgram, world: &CompiledWorld) -> f32 {
    const BETA: f32 = 6.0;
    const GAMMA: f32 = 0.22;
    let n = world.train.len();
    if n == 0 {
        return -GAMMA * sp.base_mdl();
    }
    let regs: Vec<[SlotVal; 3]> = world.train.iter().map(|ex| sp.eval_compiled(ex)).collect();
    let sc = &SCHEMAS[sp.schema_idx];

    // Fast accuracy proxy over core slot decoders (last slot & slot 0)
    let mut best_acc = 0.0f32;
    let slots_to_check: Vec<u8> = if sc.n_slots == 1 {
        vec![0]
    } else {
        vec![(sc.n_slots - 1) as u8, 0]
    };

    for s in slots_to_check {
        let su = s as usize;
        let cand_decs: Vec<Decoder> = match sc.slots[su].kind {
            SlotKind::Val => vec![Decoder::ReadSlot(s), Decoder::EqSlotQArg(s)],
            SlotKind::Int => vec![
                Decoder::GeSlotConst(s, 1),
                Decoder::GeSlotConst(s, 2),
                Decoder::GeSlotConst(s, 3),
                Decoder::GeSlotConst(s, 4),
                Decoder::EqSlotConst(s, 1),
            ],
        };
        for dec in cand_decs {
            let mut ok = 0usize;
            for (r, ex) in regs.iter().zip(world.train.iter()) {
                if let Some(ref y) = ex.y {
                    if dec.predict_fast(r, ex.q_arg_id, &world.val_strings) == *y {
                        ok += 1;
                    }
                }
            }
            let acc = ok as f32 / n as f32;
            if acc > best_acc {
                best_acc = acc;
                if best_acc >= 0.999 {
                    break;
                }
            }
        }
    }

    BETA * best_acc - GAMMA * sp.base_mdl()
}

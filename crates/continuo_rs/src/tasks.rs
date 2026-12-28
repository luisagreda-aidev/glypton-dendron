//! EXP-51A Benchmark Tasks (5 Codex Tests) with STRUCTURAL ZERO-CTX ISOLATION.
//!
//! ANTI-LEAKAGE TYPE GUARANTEE:
//!   - `BlindSample` contains ONLY sensory features `x: Vec<f32>` and label `y: usize`.
//!     It physically HAS NO `ctx` field and NO `task_id` field!
//!   - Every dataset applies a dense seed-specific global orthogonal rotation `Q_global in O(D)`
//!     across ALL input coordinates so NO coordinate is ever an axis-aligned task indicator!
//!   - Every task has EXACT 0 linear separability (`linear_baseline_acc ~ 0.25`, pure chance):
//!     within every task, `E[x | y = c, T = t]` is IDENTICAL across all 4 classes `c in 0..4`.

use crate::rng::{argmax, mat_vec_mul, random_orthogonal_matrix, softmax_inplace, Rng};

pub const D_OUT: usize = 4;

/// Strictly blind sample seen by `Hybrid-Auto`, `Hybrid-SinRouter`, and `ResNet-BP`.
/// Contains ZERO task ID and ZERO `ctx` vector!
#[derive(Debug, Clone)]
pub struct BlindSample {
    pub x: Vec<f32>,
    pub y: usize,
}

/// A task dataset with pure blind samples + metadata kept OUTSIDE the model (only used by
/// the evaluation harness and the `Hybrid-Oracle` upper-bound control).
#[derive(Debug, Clone)]
pub struct TaskDataset {
    pub task_id: usize,
    pub family_id: usize,
    pub dim: usize,
    pub name: String,
    pub train: Vec<BlindSample>,
    pub test: Vec<BlindSample>,
}

/// Partial-interference dataset for Test 4:
/// Task A and Task B share the EXACT SAME sensory distribution `P(x)` (zero mean shift!).
/// On the shared 50% sub-regime (`g > 0`, hidden along a dense rotated direction `v = Q e_6`),
/// Task B preserves 100% of Task A's rule; on the conflicting 50% (`g < 0`), Task B inverts
/// both XOR output bits of Task A!
#[derive(Debug, Clone)]
pub struct PartialInterferencePair {
    pub dim: usize,
    pub task_a_train: Vec<BlindSample>,
    pub task_a_test_shared: Vec<BlindSample>,
    pub task_a_test_conflict: Vec<BlindSample>,
    pub task_b_train: Vec<BlindSample>,
    pub task_b_test_shared: Vec<BlindSample>,
    pub task_b_test_conflict: Vec<BlindSample>,
}

/// Positive-transfer pair for Test 5:
/// Task A (rich pretraining) and Task B (few-shot) share the exact same rotated latent
/// quadratic primitives `(b0*b1, b2*b3, b4*b5, b0*b2)` and routing bits `(b6, b7)`,
/// while having ZERO label correlation `P(y_A = y_B) = 0.25` and ZERO linear separability!
#[derive(Debug, Clone)]
pub struct TransferPair {
    pub dim: usize,
    pub task_a: TaskDataset,
    pub task_b_fewshot: TaskDataset,
    pub empirical_label_agreement: f64,
}

/// Pairwise XOR rule specification: two signed products of latent bits `b_0..b_5`.
#[derive(Debug, Clone, Copy)]
struct XorRule {
    i0: usize,
    j0: usize,
    s0: f32,
    i1: usize,
    j1: usize,
    s1: f32,
}

fn build_rule_catalog(n_rules: usize) -> Vec<XorRule> {
    // All 15 distinct pairs among bits 0..6, combined with conflicting signs -> >100 distinct rules!
    let mut pairs = Vec::new();
    for i in 0..6usize {
        for j in (i + 1)..6usize {
            pairs.push((i, j));
        }
    }
    let mut rules = Vec::with_capacity(n_rules);
    // First 4 match v5.0 continual_deep_stream exact conflicts:
    //   0: (+b0*b1, +b2*b3)
    //   1: (+b1*b2, +b3*b4)
    //   2: (-b0*b1, +b4*b5)  (inverts task 0 bit 0!)
    //   3: (+b2*b5, -b2*b3)  (inverts task 0 bit 1!)
    let base = [
        XorRule { i0: 0, j0: 1, s0: 1.0, i1: 2, j1: 3, s1: 1.0 },
        XorRule { i0: 1, j0: 2, s0: 1.0, i1: 3, j1: 4, s1: 1.0 },
        XorRule { i0: 0, j0: 1, s0: -1.0, i1: 4, j1: 5, s1: 1.0 },
        XorRule { i0: 2, j0: 5, s0: 1.0, i1: 2, j1: 3, s1: -1.0 },
    ];
    for r in 0..n_rules {
        if r < base.len() {
            rules.push(base[r]);
        } else {
            let p0 = pairs[(r * 5 + 3) % pairs.len()];
            let p1 = pairs[(r * 7 + 11) % pairs.len()];
            let (p1a, p1b) = if p1 == p0 {
                pairs[(r * 7 + 12) % pairs.len()]
            } else {
                p1
            };
            let s0 = if (r % 2) == 0 { 1.0 } else { -1.0 };
            let s1 = if ((r / 2) % 2) == 0 { 1.0 } else { -1.0 };
            rules.push(XorRule {
                i0: p0.0,
                j0: p0.1,
                s0,
                i1: p1a,
                j1: p1b,
                s1,
            });
        }
    }
    rules
}

/// Generates `n_protos` well-spread continuous unit-sphere manifold centers in `R^sig_dim`
/// using greedy farthest-point sampling from random candidates (ZERO axis alignment!).
fn generate_manifold_centers(n_protos: usize, sig_dim: usize, radius: f32, rng: &mut Rng) -> Vec<Vec<f32>> {
    let mut centers: Vec<Vec<f32>> = Vec::with_capacity(n_protos);
    let sample_unit = |rng: &mut Rng| -> Vec<f32> {
        let mut v: Vec<f32> = (0..sig_dim).map(|_| rng.normal(1.0)).collect();
        let nrm = v.iter().map(|&x| x * x).sum::<f32>().sqrt().max(1e-6);
        for x in &mut v {
            *x *= radius / nrm;
        }
        v
    };
    for k in 0..n_protos {
        if k == 0 {
            centers.push(sample_unit(rng));
            continue;
        }
        let n_cand = if n_protos <= 20 { 48 } else { 32 };
        let mut best_v = sample_unit(rng);
        let mut best_min_d2 = -1.0f32;
        for _ in 0..n_cand {
            let cand = sample_unit(rng);
            let mut min_d2 = f32::INFINITY;
            for c in &centers {
                let mut d2 = 0.0f32;
                for j in 0..sig_dim {
                    let df = cand[j] - c[j];
                    d2 += df * df;
                }
                if d2 < min_d2 {
                    min_d2 = d2;
                }
            }
            if min_d2 > best_min_d2 {
                best_min_d2 = min_d2;
                best_v = cand;
            }
        }
        centers.push(best_v);
    }
    centers
}

fn gen_xor_domain_dataset(
    task_id: usize,
    family_id: usize,
    dim: usize,
    rule: XorRule,
    center: &[f32],
    tex_noise: f32,
    q_global: &[f32],
    n_train: usize,
    n_test: usize,
    rng: &mut Rng,
) -> TaskDataset {
    let sig_start = 8usize;
    let sig_dim = dim - sig_start;
    debug_assert_eq!(center.len(), sig_dim);

    let gen_one = |rng: &mut Rng| -> BlindSample {
        let mut b = [0.0f32; 6];
        for v in &mut b {
            *v = if rng.next_u64() & 1 == 1 { 1.0 } else { -1.0 };
        }
        let o0 = rule.s0 * b[rule.i0] * b[rule.j0];
        let o1 = rule.s1 * b[rule.i1] * b[rule.j1];
        let y = (if o0 > 0.0 { 1 } else { 0 }) + 2 * (if o1 > 0.0 { 1 } else { 0 });

        let mut raw = vec![0.0f32; dim];
        for i in 0..6 {
            raw[i] = b[i] + rng.normal(0.16);
        }
        // 2 continuous distractors
        raw[6] = rng.normal(0.65);
        raw[7] = rng.normal(0.65);
        // Continuous noisy sensory manifold signature (ZERO one-hot, rotated globally below!)
        for j in 0..sig_dim {
            raw[sig_start + j] = center[j] + rng.normal(tex_noise);
        }
        let x = mat_vec_mul(q_global, &raw, dim);
        BlindSample { x, y }
    };

    let train = (0..n_train).map(|_| gen_one(rng)).collect();
    let test = (0..n_test).map(|_| gen_one(rng)).collect();
    TaskDataset {
        task_id,
        family_id,
        dim,
        name: format!("task_{}_fam_{}", task_id, family_id),
        train,
        test,
    }
}

/// Test 1: 4 sequential conflicting nonlinear tasks without `ctx` (D = 16, globally rotated).
/// Optional `task_order` lets adversarial tests permute task order freely!
pub fn make_test1_4tasks(
    seed: u64,
    n_train: usize,
    n_test: usize,
    task_order: Option<&[usize]>,
) -> Vec<TaskDataset> {
    let dim = 16usize;
    let mut rng_meta = Rng::new(seed ^ 0x7E57_0001);
    let q_global = random_orthogonal_matrix(dim, &mut rng_meta);
    let centers = generate_manifold_centers(4, dim - 8, 2.8, &mut rng_meta);
    let rules = build_rule_catalog(4);

    let default_order = [0usize, 1, 2, 3];
    let order = task_order.unwrap_or(&default_order);
    let mut tasks = Vec::with_capacity(order.len());
    for (seq_idx, &fam) in order.iter().enumerate() {
        let mut rng_t = Rng::new(seed ^ (0xC047_1000 + (fam as u64) * 0x9E37_79B9));
        let ds = gen_xor_domain_dataset(
            seq_idx,
            fam,
            dim,
            rules[fam],
            &centers[fam],
            0.48,
            &q_global,
            n_train,
            n_test,
            &mut rng_t,
        );
        tasks.push(ds);
    }
    tasks
}

/// Test 2: 10 sequential conflicting nonlinear tasks (D = 16, globally rotated) to expose
/// exact saturation of 4 fixed compartments vs bounded-10 autonomous growth!
pub fn make_test2_10tasks(seed: u64, n_train: usize, n_test: usize) -> Vec<TaskDataset> {
    let dim = 16usize;
    let mut rng_meta = Rng::new(seed ^ 0x7E57_0002);
    let q_global = random_orthogonal_matrix(dim, &mut rng_meta);
    let centers = generate_manifold_centers(10, dim - 8, 3.1, &mut rng_meta);
    let rules = build_rule_catalog(10);

    let mut tasks = Vec::with_capacity(10);
    for t in 0..10usize {
        let mut rng_t = Rng::new(seed ^ (0xC047_2000 + (t as u64) * 0x9E37_79B9));
        tasks.push(gen_xor_domain_dataset(
            t,
            t,
            dim,
            rules[t],
            &centers[t],
            0.42,
            &q_global,
            n_train,
            n_test,
            &mut rng_t,
        ));
    }
    tasks
}

/// Test 3A: 100 sequential task episodes drawn from `n_families` (= 16) recurring latent regimes.
/// Tests autonomous compartment REUSE under bounded `K_max = 16` vs 4 fixed compartments!
pub fn make_test3_recurring_100(
    seed: u64,
    n_episodes: usize,
    n_families: usize,
    n_train_per_ep: usize,
    n_test_per_fam: usize,
) -> (Vec<TaskDataset>, Vec<TaskDataset>) {
    let dim = 20usize;
    let mut rng_meta = Rng::new(seed ^ 0x7E57_003A);
    let q_global = random_orthogonal_matrix(dim, &mut rng_meta);
    let centers = generate_manifold_centers(n_families, dim - 8, 3.2, &mut rng_meta);
    let rules = build_rule_catalog(n_families);

    // Deterministic balanced shuffled schedule across all 100 episodes:
    // first ensure every family appears at least once early, then cycle shuffled permutations.
    let mut schedule = Vec::with_capacity(n_episodes);
    let mut block: Vec<usize> = (0..n_families).collect();
    while schedule.len() < n_episodes {
        rng_meta.shuffle(&mut block);
        for &fam in &block {
            if schedule.len() < n_episodes {
                schedule.push(fam);
            }
        }
    }

    let mut episodes = Vec::with_capacity(n_episodes);
    for (ep, &fam) in schedule.iter().enumerate() {
        let mut rng_ep = Rng::new(seed ^ (0x3A00_0000 + (ep as u64) * 0x517C_C1B7));
        episodes.push(gen_xor_domain_dataset(
            ep,
            fam,
            dim,
            rules[fam],
            &centers[fam],
            0.38,
            &q_global,
            n_train_per_ep,
            0,
            &mut rng_ep,
        ));
    }

    // Held-out canonical evaluation set per latent family (fresh RNG stream, disjoint from train!)
    let mut family_evals = Vec::with_capacity(n_families);
    for fam in 0..n_families {
        let mut rng_ev = Rng::new(seed ^ (0x3AE0_0000 + (fam as u64) * 0x9E37_79B9));
        family_evals.push(gen_xor_domain_dataset(
            fam,
            fam,
            dim,
            rules[fam],
            &centers[fam],
            0.38,
            &q_global,
            0,
            n_test_per_fam,
            &mut rng_ev,
        ));
    }
    (episodes, family_evals)
}

/// Test 3B: 100 strictly distinct sequential tasks (hard capacity stress test, D = 24, globally rotated).
pub fn make_test3_distinct_100(
    seed: u64,
    n_tasks: usize,
    n_train: usize,
    n_test: usize,
) -> Vec<TaskDataset> {
    let dim = 24usize;
    let mut rng_meta = Rng::new(seed ^ 0x7E57_003B);
    let q_global = random_orthogonal_matrix(dim, &mut rng_meta);
    let centers = generate_manifold_centers(n_tasks, dim - 8, 3.8, &mut rng_meta);
    let rules = build_rule_catalog(n_tasks);

    let mut tasks = Vec::with_capacity(n_tasks);
    for t in 0..n_tasks {
        let mut rng_t = Rng::new(seed ^ (0x3B00_0000 + (t as u64) * 0x9E37_79B9));
        tasks.push(gen_xor_domain_dataset(
            t,
            t,
            dim,
            rules[t],
            &centers[t],
            0.32,
            &q_global,
            n_train,
            n_test,
            &mut rng_t,
        ));
    }
    tasks
}

/// Test 4: Partial Interference — Task B preserves 50% of Task A's function and INVERTS 50%
/// on the EXACT SAME input distribution `P(x)` (D = 16, globally rotated by `Q_global`, ZERO `ctx`!).
///
/// Latent structure:
///   - `b_0..b_5 in {-1, +1}` (+ jitter 0.16): nonlinear XOR bits
///   - `g in {-1, +1}` (+ jitter 0.18, amplitude 1.4 on latent coord 6): hidden sub-regime split
///     (mixed across all 16 dims by `Q_global` — ZERO axis alignment, ZERO global mean shift!)
///   - `raw[7..16]`: continuous zero-mean Gaussian distractors `N(0, 0.45)`
///   - Shared half (`g > 0`, 50%): Task A and Task B BOTH have `(b0*b1, b2*b3)`
///   - Conflicting half (`g < 0`, 50%):
///       * Task A: `(+b4*b5, +b0*b2)`
///       * Task B: `(-b4*b5, -b0*b2)` (EXACTLY INVERTED!)
pub fn make_test4_partial_interference(
    seed: u64,
    n_train_a: usize,
    n_train_b: usize,
    n_test_per_half: usize,
) -> PartialInterferencePair {
    let dim = 16usize;
    let mut rng_meta = Rng::new(seed ^ 0x7E57_0004);
    let q_global = random_orthogonal_matrix(dim, &mut rng_meta);

    let gen_sample = |rng: &mut Rng, force_g: Option<f32>, invert_neg: bool| -> BlindSample {
        let mut b = [0.0f32; 6];
        for v in &mut b {
            *v = if rng.next_u64() & 1 == 1 { 1.0 } else { -1.0 };
        }
        let g = force_g.unwrap_or_else(|| if rng.next_u64() & 1 == 1 { 1.0 } else { -1.0 });
        let (o0, o1) = if g > 0.0 {
            (b[0] * b[1], b[2] * b[3])
        } else if invert_neg {
            (-(b[4] * b[5]), -(b[0] * b[2]))
        } else {
            (b[4] * b[5], b[0] * b[2])
        };
        let y = (if o0 > 0.0 { 1 } else { 0 }) + 2 * (if o1 > 0.0 { 1 } else { 0 });

        let mut raw = vec![0.0f32; dim];
        for i in 0..6 {
            raw[i] = b[i] + rng.normal(0.16);
        }
        // Hidden rotated regime-split coordinate (zero-mean globally!)
        raw[6] = 1.45 * g + rng.normal(0.18);
        for i in 7..dim {
            raw[i] = rng.normal(0.45);
        }
        let x = mat_vec_mul(&q_global, &raw, dim);
        BlindSample { x, y }
    };

    let mut rng_a = Rng::new(seed ^ 0x4A4A_0001);
    let task_a_train = (0..n_train_a).map(|_| gen_sample(&mut rng_a, None, false)).collect();
    let task_a_test_shared = (0..n_test_per_half).map(|_| gen_sample(&mut rng_a, Some(1.0), false)).collect();
    let task_a_test_conflict = (0..n_test_per_half).map(|_| gen_sample(&mut rng_a, Some(-1.0), false)).collect();

    let mut rng_b = Rng::new(seed ^ 0x4B4B_0002);
    let task_b_train = (0..n_train_b).map(|_| gen_sample(&mut rng_b, None, true)).collect();
    let task_b_test_shared = (0..n_test_per_half).map(|_| gen_sample(&mut rng_b, Some(1.0), true)).collect();
    let task_b_test_conflict = (0..n_test_per_half).map(|_| gen_sample(&mut rng_b, Some(-1.0), true)).collect();

    PartialInterferencePair {
        dim,
        task_a_train,
        task_a_test_shared,
        task_a_test_conflict,
        task_b_train,
        task_b_test_shared,
        task_b_test_conflict,
    }
}

/// Test 5: Positive Transfer — Related Nonlinear Compositional Tasks in Few-Shot Regime.
///
/// Both Task A and Task B share the EXACT SAME rotated latent subspace `Q_global` for bits `b_0..b_7`
/// and depend on the EXACT SAME 4 quadratic primitives:
///   `p0 = b0*b1`, `p1 = b2*b3`, `p2 = b4*b5`, `p3 = b0*b2`,
/// with ZERO label correlation `P(y_A = y_B) = 0.25` and ZERO linear separability (`~0.25`):
///   - Task A (rich pretraining):
///       `y0 = if b6 > 0 { p0 } else { p1 }`, `y1 = if b7 > 0 { p2 } else { p3 }`
///   - Task B (few-shot target):
///       `y0 = if b6 > 0 { -p1 } else { p2 }`, `y1 = if b7 > 0 { -p3 } else { p0 }`
/// Orthogonal sensory domain signatures `s_A, s_B` live in the trailing rotated channels so
/// both tasks remain cleanly distinguishable at test time (`predict(&self, x)` without `ctx`).
pub fn make_test5_positive_transfer(
    seed: u64,
    n_train_a: usize,
    n_test_a: usize,
    n_train_b_fewshot: usize,
    n_test_b: usize,
) -> TransferPair {
    let dim = 16usize;
    let mut rng_meta = Rng::new(seed ^ 0x7E57_0005);
    let q_global = random_orthogonal_matrix(dim, &mut rng_meta);
    let centers = generate_manifold_centers(2, dim - 8, 2.4, &mut rng_meta);

    let eval_a = |b: &[f32; 8]| -> usize {
        let p0 = b[0] * b[1];
        let p1 = b[2] * b[3];
        let p2 = b[4] * b[5];
        let p3 = b[0] * b[2];
        let y0 = if b[6] > 0.0 { p0 } else { p1 };
        let y1 = if b[7] > 0.0 { p2 } else { p3 };
        (if y0 > 0.0 { 1 } else { 0 }) + 2 * (if y1 > 0.0 { 1 } else { 0 })
    };

    let eval_b = |b: &[f32; 8]| -> usize {
        let p0 = b[0] * b[1];
        let p1 = b[2] * b[3];
        let p2 = b[4] * b[5];
        let p3 = b[0] * b[2];
        let y0 = if b[6] > 0.0 { -p1 } else { p2 };
        let y1 = if b[7] > 0.0 { -p3 } else { p0 };
        (if y0 > 0.0 { 1 } else { 0 }) + 2 * (if y1 > 0.0 { 1 } else { 0 })
    };

    // Exact label-agreement audit across all 2^8 = 256 binary states:
    let mut agree = 0usize;
    for mask in 0..256usize {
        let mut b = [0.0f32; 8];
        for i in 0..8 {
            b[i] = if (mask >> i) & 1 == 1 { 1.0 } else { -1.0 };
        }
        if eval_a(&b) == eval_b(&b) {
            agree += 1;
        }
    }
    let empirical_label_agreement = agree as f64 / 256.0;

    let gen_one = |rng: &mut Rng, is_b: bool| -> BlindSample {
        let mut b = [0.0f32; 8];
        for v in &mut b {
            *v = if rng.next_u64() & 1 == 1 { 1.0 } else { -1.0 };
        }
        let y = if is_b { eval_b(&b) } else { eval_a(&b) };
        let center = &centers[if is_b { 1 } else { 0 }];
        let mut raw = vec![0.0f32; dim];
        for i in 0..8 {
            raw[i] = b[i] + rng.normal(0.15);
        }
        for j in 0..(dim - 8) {
            raw[8 + j] = center[j] + rng.normal(0.45);
        }
        let x = mat_vec_mul(&q_global, &raw, dim);
        BlindSample { x, y }
    };

    let mut rng_a = Rng::new(seed ^ 0x5A5A_0001);
    let task_a = TaskDataset {
        task_id: 0,
        family_id: 0,
        dim,
        name: "transfer_source_A".to_string(),
        train: (0..n_train_a).map(|_| gen_one(&mut rng_a, false)).collect(),
        test: (0..n_test_a).map(|_| gen_one(&mut rng_a, false)).collect(),
    };

    let mut rng_b = Rng::new(seed ^ 0x5B5B_0002);
    let task_b_fewshot = TaskDataset {
        task_id: 1,
        family_id: 1,
        dim,
        name: "transfer_target_B_fewshot".to_string(),
        train: (0..n_train_b_fewshot).map(|_| gen_one(&mut rng_b, true)).collect(),
        test: (0..n_test_b).map(|_| gen_one(&mut rng_b, true)).collect(),
    };

    TransferPair {
        dim,
        task_a,
        task_b_fewshot,
        empirical_label_agreement,
    }
}

/// Exact linear logistic baseline (verifies zero linear shortcut: should be ~0.25 chance!).
pub fn linear_baseline_accuracy(train: &[BlindSample], test: &[BlindSample], dim: usize, seed: u64) -> f64 {
    let mut rng = Rng::new(seed ^ 0x114E_A400);
    let mut w = vec![0.0f32; D_OUT * dim];
    let mut b = [0.0f32; D_OUT];
    for v in &mut w {
        *v = rng.normal(0.05);
    }
    let mut probs = [0.0f32; D_OUT];
    let mut logits = [0.0f32; D_OUT];
    let lr = 0.02f32;
    let mut order: Vec<usize> = (0..train.len()).collect();
    for _ in 0..30 {
        rng.shuffle(&mut order);
        for &idx in &order {
            let s = &train[idx];
            for c in 0..D_OUT {
                let mut acc = b[c];
                for j in 0..dim {
                    acc += w[c * dim + j] * s.x[j];
                }
                logits[c] = acc;
            }
            softmax_inplace(&logits, &mut probs);
            for c in 0..D_OUT {
                let err = probs[c] - if c == s.y { 1.0 } else { 0.0 };
                b[c] -= lr * err;
                for j in 0..dim {
                    w[c * dim + j] -= lr * err * s.x[j];
                }
            }
        }
    }
    let mut ok = 0usize;
    for s in test {
        for c in 0..D_OUT {
            let mut acc = b[c];
            for j in 0..dim {
                acc += w[c * dim + j] * s.x[j];
            }
            logits[c] = acc;
        }
        if argmax(&logits) == s.y {
            ok += 1;
        }
    }
    ok as f64 / test.len().max(1) as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_zero_linear_separability_and_zero_label_agreement_transfer() {
        let t1 = make_test1_4tasks(101, 240, 120, None);
        for ds in &t1 {
            let lin = linear_baseline_accuracy(&ds.train, &ds.test, ds.dim, 101);
            assert!(
                lin < 0.38,
                "Test 1 task {} must have ~0.25 linear baseline, got {:.3}",
                ds.name,
                lin
            );
        }
        let t4 = make_test4_partial_interference(202, 300, 300, 100);
        let lin_a = linear_baseline_accuracy(&t4.task_a_train, &t4.task_a_test_shared, t4.dim, 202);
        assert!(lin_a < 0.38, "Test 4 must have ~0.25 linear baseline, got {:.3}", lin_a);

        let t5 = make_test5_positive_transfer(303, 400, 160, 96, 160);
        assert!(
            (t5.empirical_label_agreement - 0.25).abs() < 1e-9,
            "Test 5 label agreement between A and B must be EXACTLY 0.25, got {}",
            t5.empirical_label_agreement
        );
        let lin_b = linear_baseline_accuracy(&t5.task_b_fewshot.train, &t5.task_b_fewshot.test, t5.dim, 303);
        assert!(lin_b < 0.38, "Test 5 B must have ~0.25 linear baseline, got {:.3}", lin_b);
    }
}

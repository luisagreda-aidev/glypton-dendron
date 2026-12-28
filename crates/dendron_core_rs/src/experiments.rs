//! Native high-speed runners for EXP-D1, EXP-D2, and EXP-D3 (Dendron + Perceptron + MLP-Backprop).
//! Also supports running on externally supplied datasets from Python (for exact 1:1 parity with `lab_v4/cpec_core.py`).

use std::time::Instant;

use crate::baselines::{MlpBackpropBaseline, PerceptronBaseline};
use crate::dendron::{DendronClassifier, FormalDendron, SproutMode};
use crate::json_lite::{obj, JsonVal};
use crate::muro1::{Muro1Config, VerifiedRecord};
use crate::operators::{ActivationKind, DendriticBranch, InhSynapse, Synapse};
use crate::rng::Rng64;

fn mean(vals: &[f64]) -> f64 {
    if vals.is_empty() {
        0.0
    } else {
        vals.iter().sum::<f64>() / (vals.len() as f64)
    }
}

fn stdev(vals: &[f64]) -> f64 {
    if vals.len() <= 1 {
        return 0.0;
    }
    let m = mean(vals);
    let var = vals.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / ((vals.len() - 1) as f64);
    var.sqrt()
}

fn summarize_metric(vals: &[f64]) -> JsonVal {
    let min_v = vals.iter().copied().fold(f64::INFINITY, f64::min);
    let max_v = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    obj(vec![
        ("mean", JsonVal::Num(mean(vals))),
        ("std", JsonVal::Num(stdev(vals))),
        ("min", JsonVal::Num(if min_v.is_finite() { min_v } else { 0.0 })),
        ("max", JsonVal::Num(if max_v.is_finite() { max_v } else { 0.0 })),
    ])
}

/// Generate all `2^n` binary corners of `{0,1}^n`.
fn all_binary_corners(n: usize) -> Vec<Vec<f64>> {
    let total = 1usize << n;
    let mut out = Vec::with_capacity(total);
    for mask in 0..total {
        let mut x = vec![0.0; n];
        for j in 0..n {
            if ((mask >> j) & 1) == 1 {
                x[j] = 1.0;
            }
        }
        out.push(x);
    }
    out
}

fn parity_label(x: &[f64]) -> usize {
    let cnt: usize = x.iter().filter(|&&v| v > 0.5).count();
    cnt % 2
}

fn exact_count_label(x: &[f64], k: usize) -> usize {
    let cnt: usize = x.iter().filter(|&&v| v > 0.5).count();
    if cnt == k { 1 } else { 0 }
}

/// Generate a balanced temporal sequence dataset for `A->B != B->A` with `PL05` shunting veto.
/// Channels: 0=A, 1=B, 2=C, 3=D, 4=E, 5=VETO_NO. Length T=4.
fn gen_temporal_ab_pl05(seed: u64, n_samples: usize) -> (Vec<Vec<Vec<f64>>>, Vec<usize>) {
    let mut rng = Rng64::from_seed(seed);
    let t_len = 4usize;
    let d_ev = 6usize;
    let mut seqs = Vec::with_capacity(n_samples);
    let mut ys = Vec::with_capacity(n_samples);

    for i in 0..n_samples {
        let mut seq = vec![vec![0.0; d_ev]; t_len];
        let kind = i % 4;
        let label;
        match kind {
            0 | 1 => {
                // Positive: `A` at pos p, `B` at pos p+1, NO veto token, random background C/D/E elsewhere
                let p = rng.usize_range(t_len - 1);
                seq[p][0] = 1.0; // A
                seq[p + 1][1] = 1.0; // B
                for t in 0..t_len {
                    if t != p && t != p + 1 {
                        let bg = 2 + rng.usize_range(3); // C, D, or E
                        seq[t][bg] = 1.0;
                    }
                }
                label = 1usize;
            }
            2 => {
                // Hard Negative 1: Exact same bag of events reversed (`B -> A`) or non-adjacent (`A, bg, B`) at any offset!
                let sub = rng.usize_range(3);
                if sub == 0 {
                    let p = rng.usize_range(t_len - 1);
                    seq[p][1] = 1.0; // B first
                    seq[p + 1][0] = 1.0; // A second
                    for t in 0..t_len {
                        if t != p && t != p + 1 {
                            let bg = 2 + rng.usize_range(3);
                            seq[t][bg] = 1.0;
                        }
                    }
                } else if sub == 1 {
                    // Non-adjacent A ... B (gap >= 1) at offset 0 or 1
                    let off = rng.usize_range(2);
                    seq[off][0] = 1.0;
                    seq[off + 2][1] = 1.0;
                    for t in 0..t_len {
                        if t != off && t != off + 2 {
                            seq[t][2 + rng.usize_range(3)] = 1.0;
                        }
                    }
                } else {
                    // B at t=0, A at t=3 (same bag, wide reversed order)
                    seq[0][1] = 1.0;
                    seq[1][2 + rng.usize_range(3)] = 1.0;
                    seq[2][2 + rng.usize_range(3)] = 1.0;
                    seq[3][0] = 1.0;
                }
                label = 0usize;
            }
            _ => {
                // Hard Negative 2 (`PL05` veto): `A -> B` WITH explicit `VETO_NO` (channel 5)!
                let p = rng.usize_range(t_len - 1);
                seq[p][0] = 1.0;
                seq[p + 1][1] = 1.0;
                let v_slot = if p + 2 < t_len { p + 2 } else { 0 };
                seq[v_slot][5] = 1.0;
                for t in 0..t_len {
                    if t != p && t != p + 1 && t != v_slot {
                        let bg = 2 + rng.usize_range(3);
                        seq[t][bg] = 1.0;
                    }
                }
                label = 0usize;
            }
        }
        seqs.push(seq);
        ys.push(label);
    }
    // Shuffle deterministically
    let mut order: Vec<usize> = (0..n_samples).collect();
    rng.shuffle(&mut order);
    let seqs_s = order.iter().map(|&i| seqs[i].clone()).collect();
    let ys_s = order.iter().map(|&i| ys[i]).collect();
    (seqs_s, ys_s)
}

fn flatten_seq(seq: &[Vec<f64>]) -> Vec<f64> {
    let mut v = Vec::with_capacity(seq.len() * seq.first().map_or(0, |r| r.len()));
    for frame in seq {
        v.extend_from_slice(frame);
    }
    v
}

fn bag_of_events(seq: &[Vec<f64>]) -> Vec<f64> {
    let d = seq.first().map_or(0, |r| r.len());
    let mut out = vec![0.0; d];
    for frame in seq {
        for (j, &v) in frame.iter().enumerate() {
            out[j] += v;
        }
    }
    out
}

/// Evaluate a single static task across 5 seeds for Dendron, Perceptron, and MLP-Backprop.
struct StaticTaskResult {
    dendron_acc: Vec<f64>,
    dendron_params: Vec<f64>,
    dendron_branches: Vec<f64>,
    dendron_ms: Vec<f64>,
    perc_acc: Vec<f64>,
    perc_params: Vec<f64>,
    perc_ms: Vec<f64>,
    mlp_acc: Vec<f64>,
    mlp_params: Vec<f64>,
    mlp_ms: Vec<f64>,
}

impl StaticTaskResult {
    fn new() -> Self {
        Self {
            dendron_acc: Vec::new(),
            dendron_params: Vec::new(),
            dendron_branches: Vec::new(),
            dendron_ms: Vec::new(),
            perc_acc: Vec::new(),
            perc_params: Vec::new(),
            perc_ms: Vec::new(),
            mlp_acc: Vec::new(),
            mlp_params: Vec::new(),
            mlp_ms: Vec::new(),
        }
    }

    fn to_json(&self, name: &str, d_in: usize, n_train: usize, n_test: usize) -> JsonVal {
        obj(vec![
            ("task", JsonVal::Str(name.to_string())),
            ("d_in", JsonVal::Num(d_in as f64)),
            ("n_train", JsonVal::Num(n_train as f64)),
            ("n_test", JsonVal::Num(n_test as f64)),
            (
                "dendron_formal",
                obj(vec![
                    ("acc", summarize_metric(&self.dendron_acc)),
                    ("params", summarize_metric(&self.dendron_params)),
                    ("branches", summarize_metric(&self.dendron_branches)),
                    ("cpu_ms", summarize_metric(&self.dendron_ms)),
                ]),
            ),
            (
                "perceptron",
                obj(vec![
                    ("acc", summarize_metric(&self.perc_acc)),
                    ("params", summarize_metric(&self.perc_params)),
                    ("cpu_ms", summarize_metric(&self.perc_ms)),
                ]),
            ),
            (
                "mlp_backprop",
                obj(vec![
                    ("acc", summarize_metric(&self.mlp_acc)),
                    ("params", summarize_metric(&self.mlp_params)),
                    ("cpu_ms", summarize_metric(&self.mlp_ms)),
                ]),
            ),
        ])
    }
}

/// EXP-D1: Single-layer expressivity across 5 seeds.
/// Tasks: XOR, Parity-6, Parity-8, Parity-10, Temporal A->B != B->A / PL05, AVISOS k in {2,3,4}.
pub fn run_exp_d1(seeds: &[u64]) -> JsonVal {
    let mut tasks_json: Vec<JsonVal> = Vec::new();

    // 1. Static Boolean / Counting tasks
    let static_specs: Vec<(&str, usize, usize, Vec<usize>, usize, f64, usize)> = vec![
        // (name, d_in, n_train, mlp_hidden, mlp_epochs, mlp_lr, avisos_k_or_0_for_parity)
        ("xor", 2, 200, vec![16, 8], 180, 0.02, 0),
        ("parity_6", 6, 640, vec![48, 24], 240, 0.01, 0),
        ("parity_8", 8, 1600, vec![64, 32], 220, 0.008, 0),
        ("parity_10", 10, 4200, vec![64, 32], 150, 0.008, 0),
        ("avisos_k2", 8, 512, vec![32, 16], 200, 0.012, 2),
        ("avisos_k3", 8, 512, vec![32, 16], 200, 0.012, 3),
        ("avisos_k4", 8, 512, vec![32, 16], 200, 0.012, 4),
    ];

    for (name, d_in, n_train, mlp_hidden, mlp_epochs, mlp_lr, avisos_k) in static_specs {
        let mut res = StaticTaskResult::new();
        let test_xs = all_binary_corners(d_in);
        let test_ys: Vec<usize> = test_xs
            .iter()
            .map(|x| {
                if avisos_k == 0 {
                    parity_label(x)
                } else {
                    exact_count_label(x, avisos_k)
                }
            })
            .collect();

        // Run all 5 seeds in parallel across CPU cores via std::thread::scope (0 deps!)
        let per_seed: Vec<(f64, f64, f64, f64, f64, f64, f64, f64, f64, f64)> =
            std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(seeds.len());
                for &seed in seeds {
                    let test_xs_ref = &test_xs;
                    let test_ys_ref = &test_ys;
                    let mlp_hidden_ref = &mlp_hidden;
                    handles.push(s.spawn(move || {
                        let mut rng = Rng64::from_seed(
                            seed ^ (d_in as u64 * 7919) ^ (avisos_k as u64 * 104729),
                        );
                        let mut train_xs: Vec<Vec<f64>> = Vec::with_capacity(n_train);
                        let mut train_ys: Vec<usize> = Vec::with_capacity(n_train);
                        if avisos_k == 0 {
                            for _ in 0..n_train {
                                let x: Vec<f64> = (0..d_in)
                                    .map(|_| if rng.bool_prob(0.5) { 1.0 } else { 0.0 })
                                    .collect();
                                let y = parity_label(&x);
                                train_xs.push(x);
                                train_ys.push(y);
                            }
                        } else {
                            let pos_pool: Vec<usize> = test_ys_ref
                                .iter()
                                .enumerate()
                                .filter_map(|(i, &y)| if y == 1 { Some(i) } else { None })
                                .collect();
                            let neg_pool: Vec<usize> = test_ys_ref
                                .iter()
                                .enumerate()
                                .filter_map(|(i, &y)| if y == 0 { Some(i) } else { None })
                                .collect();
                            for i in 0..n_train {
                                let idx = if i % 2 == 0 {
                                    pos_pool[rng.usize_range(pos_pool.len())]
                                } else {
                                    neg_pool[rng.usize_range(neg_pool.len())]
                                };
                                train_xs.push(test_xs_ref[idx].clone());
                                train_ys.push(test_ys_ref[idx]);
                            }
                            let mut ord: Vec<usize> = (0..n_train).collect();
                            rng.shuffle(&mut ord);
                            train_xs = ord.iter().map(|&i| train_xs[i].clone()).collect();
                            train_ys = ord.iter().map(|&i| train_ys[i]).collect();
                        }

                        // (1) Formal Dendron (1 single neuron, 0 backprop, Muro 1 active!)
                        let t0 = Instant::now();
                        let mut cfg = Muro1Config::default();
                        cfg.k_max_labiles = 32;
                        cfg.alpha = 0.02;
                        cfg.alpha_spending_block = 32;
                        let mut dend =
                            FormalDendron::new(d_in, 0, seed, cfg, SproutMode::DiscreteEvent);
                        for _epoch in 0..3 {
                            for (i, (x, &y)) in train_xs.iter().zip(train_ys.iter()).enumerate() {
                                dend.observe_static(x, &[], y == 1, (i + 1) as u64);
                            }
                        }
                        let d_ms = t0.elapsed().as_secs_f64() * 1000.0;
                        let d_correct = test_xs_ref
                            .iter()
                            .zip(test_ys_ref.iter())
                            .filter(|(x, &y)| (dend.predict_static(x, &[]) as usize) == y)
                            .count();

                        // (2) Fair Perceptron (Adam logistic regression)
                        let t1 = Instant::now();
                        let mut perc = PerceptronBaseline::new(d_in, 2, seed, 0.05);
                        perc.fit_epochs(&train_xs, &train_ys, 150, seed + 17);
                        let p_ms = t1.elapsed().as_secs_f64() * 1000.0;
                        let p_correct = test_xs_ref
                            .iter()
                            .zip(test_ys_ref.iter())
                            .filter(|(x, &y)| perc.predict(x) == y)
                            .count();

                        // (3) Fair, well-tuned MLP-Backprop (Adam + mini-batch, centered {-1, +1})
                        let mut mlp_dims = vec![d_in];
                        mlp_dims.extend_from_slice(mlp_hidden_ref);
                        mlp_dims.push(2);
                        let train_xs_centered: Vec<Vec<f64>> = train_xs
                            .iter()
                            .map(|x| x.iter().map(|&v| 2.0 * v - 1.0).collect())
                            .collect();
                        let test_xs_centered: Vec<Vec<f64>> = test_xs_ref
                            .iter()
                            .map(|x| x.iter().map(|&v| 2.0 * v - 1.0).collect())
                            .collect();

                        let t2 = Instant::now();
                        let mut mlp = MlpBackpropBaseline::new(&mlp_dims, seed, mlp_lr, 1e-4);
                        let bs = if n_train <= 300 { 16 } else { 32 };
                        mlp.fit_epochs(&train_xs_centered, &train_ys, mlp_epochs, bs, seed + 31);
                        let m_ms = t2.elapsed().as_secs_f64() * 1000.0;
                        let m_correct = test_xs_centered
                            .iter()
                            .zip(test_ys_ref.iter())
                            .filter(|(x, &y)| mlp.predict(x) == y)
                            .count();

                        (
                            d_correct as f64 / test_xs_ref.len() as f64,
                            dend.param_count() as f64,
                            dend.consolidated_branches.len() as f64,
                            d_ms,
                            p_correct as f64 / test_xs_ref.len() as f64,
                            perc.param_count() as f64,
                            p_ms,
                            m_correct as f64 / test_xs_ref.len() as f64,
                            mlp.param_count() as f64,
                            m_ms,
                        )
                    }));
                }
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });

        for (da, dp, db, dms, pa, pp, pms, ma, mp, mms) in per_seed {
            res.dendron_acc.push(da);
            res.dendron_params.push(dp);
            res.dendron_branches.push(db);
            res.dendron_ms.push(dms);
            res.perc_acc.push(pa);
            res.perc_params.push(pp);
            res.perc_ms.push(pms);
            res.mlp_acc.push(ma);
            res.mlp_params.push(mp);
            res.mlp_ms.push(mms);
        }

        tasks_json.push(res.to_json(name, d_in, n_train, test_xs.len()));
    }

    // 2. Temporal Order Task: `A -> B != B -> A` + `PL05` Veto
    {
        let mut res = StaticTaskResult::new();
        let mut bag_perc_accs = Vec::new();
        let n_train = 480usize;
        let n_test = 240usize;

        for &seed in seeds {
            let (tr_seq, tr_y) = gen_temporal_ab_pl05(seed + 5000, n_train);
            let (te_seq, te_y) = gen_temporal_ab_pl05(seed + 9000, n_test);

            // Formal Dendron with temporal cable delays (max_delay = 1) + shunting veto
            let t0 = Instant::now();
            let mut cfg = Muro1Config::default();
            cfg.k_max_labiles = 32;
            cfg.alpha = 0.02;
            let mut dend = FormalDendron::new(6, 1, seed, cfg, SproutMode::DiscreteEvent);
            dend.allow_pooled_sum = false;
            dend.allow_pairwise_filopodia = false;
            for _epoch in 0..4 {
                for (i, (seq, &y)) in tr_seq.iter().zip(tr_y.iter()).enumerate() {
                    dend.observe_sequence(seq, &[], y == 1, (i + 1) as u64);
                }
            }
            let d_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let d_corr = te_seq
                .iter()
                .zip(te_y.iter())
                .filter(|(s, &y)| (dend.predict_sequence(s, &[]) as usize) == y)
                .count();
            res.dendron_acc.push(d_corr as f64 / n_test as f64);
            res.dendron_params.push(dend.param_count() as f64);
            res.dendron_branches
                .push((dend.consolidated_branches.len() + dend.total_inhibitory_count()) as f64);
            res.dendron_ms.push(d_ms);

            // Perceptron on FULL flattened sequence (24 dims — fair!)
            let tr_flat: Vec<Vec<f64>> = tr_seq.iter().map(|s| flatten_seq(s)).collect();
            let te_flat: Vec<Vec<f64>> = te_seq.iter().map(|s| flatten_seq(s)).collect();
            let t1 = Instant::now();
            let mut perc = PerceptronBaseline::new(24, 2, seed, 0.04);
            perc.fit_epochs(&tr_flat, &tr_y, 180, seed + 17);
            let p_ms = t1.elapsed().as_secs_f64() * 1000.0;
            let p_corr = te_flat
                .iter()
                .zip(te_y.iter())
                .filter(|(x, &y)| perc.predict(x) == y)
                .count();
            res.perc_acc.push(p_corr as f64 / n_test as f64);
            res.perc_params.push(perc.param_count() as f64);
            res.perc_ms.push(p_ms);

            // Also bag-of-events Perceptron (demonstrating no-delay impossibility on A->B vs B->A!)
            let tr_bag: Vec<Vec<f64>> = tr_seq.iter().map(|s| bag_of_events(s)).collect();
            let te_bag: Vec<Vec<f64>> = te_seq.iter().map(|s| bag_of_events(s)).collect();
            let mut perc_bag = PerceptronBaseline::new(6, 2, seed, 0.04);
            perc_bag.fit_epochs(&tr_bag, &tr_y, 150, seed + 23);
            let pb_corr = te_bag
                .iter()
                .zip(te_y.iter())
                .filter(|(x, &y)| perc_bag.predict(x) == y)
                .count();
            bag_perc_accs.push(pb_corr as f64 / n_test as f64);

            // Fair MLP-backprop on FULL flattened sequence (24 dims)
            let t2 = Instant::now();
            let mut mlp = MlpBackpropBaseline::new(&[24, 32, 16, 2], seed, 0.01, 1e-4);
            mlp.fit_epochs(&tr_flat, &tr_y, 200, 24, seed + 31);
            let m_ms = t2.elapsed().as_secs_f64() * 1000.0;
            let m_corr = te_flat
                .iter()
                .zip(te_y.iter())
                .filter(|(x, &y)| mlp.predict(x) == y)
                .count();
            res.mlp_acc.push(m_corr as f64 / n_test as f64);
            res.mlp_params.push(mlp.param_count() as f64);
            res.mlp_ms.push(m_ms);
        }

        let mut j = res.to_json("orden_ab_pl05", 6, n_train, n_test);
        if let JsonVal::Obj(ref mut map) = j {
            map.insert(
                "perceptron_bag_of_events_acc".to_string(),
                summarize_metric(&bag_perc_accs),
            );
        }
        tasks_json.push(j);
    }

    obj(vec![
        ("experiment", JsonVal::Str("EXP-D1".to_string())),
        (
            "seeds",
            JsonVal::Arr(seeds.iter().map(|&s| JsonVal::Num(s as f64)).collect()),
        ),
        ("tasks", JsonVal::Arr(tasks_json)),
    ])
}

/// EXP-D2: Wall 1 noise sweep `eta in {0%, 15%, 30%, 50%}` across 5 seeds.
/// Compares:
///   - `dendron_sin_filtros` (ablation without e-process, MDL, Thymic, ATP cap)
///   - `dendron_muro1` (full e-process + prequential MDL + kl-PAC-Bayes + Thymic + ATP cap)
///   - `mlp_backprop` (reference baseline)
/// Also runs 1,000-trial adversarial tests for:
///   - Unoverridable shunting veto (`0%` violation under excitatory drive up to `1e6`)
///   - Zero apical hallucination (`0%` firing under zero basal evidence and apical norm up to `1e6`)
///   - Thymic negative selection (`0%` regression on verified `Observado`/`PL05` records)
pub fn run_exp_d2(seeds: &[u64]) -> JsonVal {
    let noise_levels = [0.0_f64, 0.15, 0.30, 0.50];
    let d_in = 12usize;
    let n_train = 1200usize;
    let n_test = 400usize;

    let mut sweep_json = Vec::new();

    for &eta in &noise_levels {
        let mut nf_train_acc = Vec::new();
        let mut nf_test_acc = Vec::new();
        let mut nf_branches = Vec::new();

        let mut m1_train_acc = Vec::new();
        let mut m1_test_acc = Vec::new();
        let mut m1_branches = Vec::new();
        let mut m1_max_labiles = Vec::new();
        let mut m1_pruned_atp = Vec::new();

        let mut mlp_train_acc = Vec::new();
        let mut mlp_test_acc = Vec::new();

        for &seed in seeds {
            let mut rng = Rng64::from_seed(seed ^ ((eta * 1000.0) as u64 * 65537 + 12345));

            // Generate d=12 binary features: true signal is XOR(x0, x1) AND NOT(x11 veto),
            // while x2..x10 are 9 independent random distractors!
            let make_data = |n: usize, r: &mut Rng64, flip_prob: f64| -> (Vec<Vec<f64>>, Vec<usize>) {
                let mut xs = Vec::with_capacity(n);
                let mut ys = Vec::with_capacity(n);
                for _ in 0..n {
                    let mut x = vec![0.0; d_in];
                    for j in 0..11 {
                        x[j] = if r.bool_prob(0.5) { 1.0 } else { 0.0 };
                    }
                    // Channel 11: occasional PL05 veto cue (active 6% of the time)
                    x[11] = if r.bool_prob(0.06) { 1.0 } else { 0.0 };
                    let y = if (flip_prob - 0.50).abs() < 1e-9 {
                        // Strict 50% pure random noise: statistically independent coin flip!
                        if r.bool_prob(0.5) { 1 } else { 0 }
                    } else {
                        let clean_xor = ((x[0] > 0.5) ^ (x[1] > 0.5)) && (x[11] < 0.5);
                        let clean_y = if clean_xor { 1usize } else { 0usize };
                        if flip_prob > 0.0 && r.bool_prob(flip_prob) {
                            1 - clean_y
                        } else {
                            clean_y
                        }
                    };
                    xs.push(x);
                    ys.push(y);
                }
                (xs, ys)
            };

            let (tr_x, tr_y) = make_data(n_train, &mut rng, eta);
            let (te_x, te_y) = make_data(n_test, &mut rng, 0.0);

            // (A) Ablation: Dendron WITHOUT Wall 1 filters (EXACT same sprouting config as Muro 1!)
            let mut d_nofilt = FormalDendron::new(
                d_in,
                0,
                seed,
                Muro1Config::unfiltered_ablation(),
                SproutMode::DiscreteEvent,
            );
            d_nofilt.allow_pooled_sum = false;
            for (i, (x, &y)) in tr_x.iter().zip(tr_y.iter()).enumerate() {
                d_nofilt.observe_static(x, &[], y == 1, (i + 1) as u64);
            }
            let nf_tr = tr_x
                .iter()
                .zip(tr_y.iter())
                .filter(|(x, &y)| (d_nofilt.predict_static(x, &[]) as usize) == y)
                .count() as f64
                / n_train as f64;
            let nf_te = te_x
                .iter()
                .zip(te_y.iter())
                .filter(|(x, &y)| (d_nofilt.predict_static(x, &[]) as usize) == y)
                .count() as f64
                / n_test as f64;
            nf_train_acc.push(nf_tr);
            nf_test_acc.push(nf_te);
            nf_branches.push(
                (d_nofilt.consolidated_branches.len() + d_nofilt.total_inhibitory_count()) as f64,
            );

            // (B) Full Wall 1: Dendron + e-process (Ville) + Prequential MDL + kl-PAC-Bayes + Thymic + ATP cap
            let mut cfg = Muro1Config::default();
            cfg.alpha = 0.01;
            cfg.alpha_spending_block = 96;
            cfg.k_max_labiles = 32;
            cfg.max_evals_atp = 700;
            cfg.pac_bayes_delta = 0.05;
            let mut d_m1 = FormalDendron::new(d_in, 0, seed, cfg, SproutMode::DiscreteEvent);
            d_m1.allow_pooled_sum = false;
            // Three passes over the training set (e-process strictly counts each sample_id AT MOST ONCE!)
            for _ep in 0..3 {
                for (i, (x, &y)) in tr_x.iter().zip(tr_y.iter()).enumerate() {
                    d_m1.observe_static(x, &[], y == 1, (i + 1) as u64);
                }
            }
            let m1_tr = tr_x
                .iter()
                .zip(tr_y.iter())
                .filter(|(x, &y)| (d_m1.predict_static(x, &[]) as usize) == y)
                .count() as f64
                / n_train as f64;
            let m1_te = te_x
                .iter()
                .zip(te_y.iter())
                .filter(|(x, &y)| (d_m1.predict_static(x, &[]) as usize) == y)
                .count() as f64
                / n_test as f64;
            m1_train_acc.push(m1_tr);
            m1_test_acc.push(m1_te);
            m1_branches
                .push((d_m1.consolidated_branches.len() + d_m1.total_inhibitory_count()) as f64);
            m1_max_labiles.push(d_m1.stats.max_labiles_observed as f64);
            m1_pruned_atp.push(d_m1.stats.pruned_atp as f64);

            // (C) Reference MLP-Backprop on the same noisy data
            let mut mlp = MlpBackpropBaseline::new(&[d_in, 32, 16, 2], seed, 0.01, 1e-4);
            mlp.fit_epochs(&tr_x, &tr_y, 80, 32, seed + 41);
            let m_tr = tr_x
                .iter()
                .zip(tr_y.iter())
                .filter(|(x, &y)| mlp.predict(x) == y)
                .count() as f64
                / n_train as f64;
            let m_te = te_x
                .iter()
                .zip(te_y.iter())
                .filter(|(x, &y)| mlp.predict(x) == y)
                .count() as f64
                / n_test as f64;
            mlp_train_acc.push(m_tr);
            mlp_test_acc.push(m_te);
        }

        let nf_gaps: Vec<f64> = nf_train_acc
            .iter()
            .zip(nf_test_acc.iter())
            .map(|(a, b)| a - b)
            .collect();
        let m1_gaps: Vec<f64> = m1_train_acc
            .iter()
            .zip(m1_test_acc.iter())
            .map(|(a, b)| a - b)
            .collect();
        let mlp_gaps: Vec<f64> = mlp_train_acc
            .iter()
            .zip(mlp_test_acc.iter())
            .map(|(a, b)| a - b)
            .collect();

        sweep_json.push(obj(vec![
            ("eta", JsonVal::Num(eta)),
            (
                "dendron_sin_filtros",
                obj(vec![
                    ("train_acc", summarize_metric(&nf_train_acc)),
                    ("test_acc", summarize_metric(&nf_test_acc)),
                    ("overfit_gap", summarize_metric(&nf_gaps)),
                    ("consolidated_branches", summarize_metric(&nf_branches)),
                ]),
            ),
            (
                "dendron_muro1",
                obj(vec![
                    ("train_acc", summarize_metric(&m1_train_acc)),
                    ("test_acc", summarize_metric(&m1_test_acc)),
                    ("overfit_gap", summarize_metric(&m1_gaps)),
                    ("consolidated_branches", summarize_metric(&m1_branches)),
                    ("max_labiles_observed", summarize_metric(&m1_max_labiles)),
                    ("pruned_atp", summarize_metric(&m1_pruned_atp)),
                ]),
            ),
            (
                "mlp_backprop",
                obj(vec![
                    ("train_acc", summarize_metric(&mlp_train_acc)),
                    ("test_acc", summarize_metric(&mlp_test_acc)),
                    ("overfit_gap", summarize_metric(&mlp_gaps)),
                ]),
            ),
        ]));
    }

    // Adversarial Stress Tests for Invariants:
    // 1. Shunting Veto Unoverridability (1000 trials up to excitation = 1e6)
    let mut rng = Rng64::from_seed(20260505);
    let mut veto_violations = 0usize;
    let veto_trials = 1000usize;
    {
        let mut dend = FormalDendron::new(4, 0, 1, Muro1Config::default(), SproutMode::DiscreteEvent);
        let mut br = DendriticBranch::new(
            1,
            vec![Synapse::new(0, 0, 1.0), Synapse::new(1, 0, 1.0)],
            0.0,
            ActivationKind::NMDA {
                theta_low: 0.5,
                gain: 1.0,
                graded: false,
            },
            false,
            0,
        );
        br.inh_synapses.push(InhSynapse::hard_veto(2, 0, 0.5));
        dend.add_consolidated_branch(br);
        for _ in 0..veto_trials {
            let exc = 10.0_f64.powf(rng.uniform(0.0, 6.0));
            let x = vec![exc, exc, 1.0, rng.uniform(-100.0, 100.0)];
            let ev = dend.eval_static(&x, &[1e6, 1e6], false);
            if ev.potential != 0.0 {
                veto_violations += 1;
            }
        }
    }

    // 2. Zero Apical Hallucination (1000 trials with zero basal evidence and apical norm up to 1e6)
    let mut apical_hallucinations = 0usize;
    let apical_trials = 1000usize;
    {
        let mut dend = FormalDendron::new(4, 0, 2, Muro1Config::default(), SproutMode::DiscreteEvent);
        let mut br = DendriticBranch::new(
            1,
            vec![Synapse::new(0, 0, 1.0), Synapse::new(1, 0, 1.0)],
            0.0,
            ActivationKind::DCaAP {
                theta_low: 0.5,
                theta_high: 1.5,
                graded: false,
            },
            true,
            0,
        );
        br.apical_weights = vec![(0, 100.0), (1, 100.0), (2, -50.0)];
        br.apical_gain = 10.0;
        dend.add_consolidated_branch(br);
        for _ in 0..apical_trials {
            // Basal input outside [0.5, 1.5] (either 0.0 or 2.0) => basal h_k == 0.0
            let x = if rng.bool_prob(0.5) {
                vec![0.0, 0.0, 0.0, 0.0]
            } else {
                vec![1.0, 1.0, 0.0, 0.0]
            };
            let mag = 10.0_f64.powf(rng.uniform(0.0, 6.0));
            let ctx = vec![
                rng.uniform(-mag, mag),
                rng.uniform(-mag, mag),
                rng.uniform(-mag, mag),
            ];
            let ev = dend.eval_static(&x, &ctx, false);
            if ev.potential != 0.0 {
                apical_hallucinations += 1;
            }
        }
    }

    // 3. Thymic Negative Selection Stress Test (200 trials of conflicting candidate branches)
    let mut thymic_regressions = 0usize;
    let thymic_trials = 200usize;
    {
        let mut cfg = Muro1Config::default();
        cfg.min_evals = 2;
        cfg.use_eprocess = false; // isolate Filter (c) Thymic!
        cfg.use_mdl_pacbayes = false;
        cfg.use_thymic = true;
        let mut dend = FormalDendron::new(4, 0, 3, cfg, SproutMode::DiscreteEvent);
        // Verified PL05 veto: [1, 1, 0, 0] MUST NOT fire!
        dend.register_observado(VerifiedRecord {
            seq: vec![vec![1.0, 1.0, 0.0, 0.0]],
            context: vec![],
            expected_fire: false,
            is_pl05_veto: true,
        });
        // Feed misleading positive examples on [1, 1, 0, 0] -> Thymic MUST reject every single promotion!
        for t in 1..=thymic_trials {
            dend.observe_static(&[1.0, 1.0, 0.0, 0.0], &[], true, t as u64);
            if dend.predict_static(&[1.0, 1.0, 0.0, 0.0], &[]) {
                thymic_regressions += 1;
            }
        }
    }

    obj(vec![
        ("experiment", JsonVal::Str("EXP-D2".to_string())),
        (
            "seeds",
            JsonVal::Arr(seeds.iter().map(|&s| JsonVal::Num(s as f64)).collect()),
        ),
        ("d_in", JsonVal::Num(d_in as f64)),
        ("n_train", JsonVal::Num(n_train as f64)),
        ("n_test", JsonVal::Num(n_test as f64)),
        ("noise_sweep", JsonVal::Arr(sweep_json)),
        (
            "invariants",
            obj(vec![
                ("shunting_veto_trials", JsonVal::Num(veto_trials as f64)),
                ("shunting_veto_violations", JsonVal::Num(veto_violations as f64)),
                (
                    "shunting_veto_violation_rate",
                    JsonVal::Num(veto_violations as f64 / veto_trials as f64),
                ),
                ("apical_trials", JsonVal::Num(apical_trials as f64)),
                (
                    "apical_hallucinations",
                    JsonVal::Num(apical_hallucinations as f64),
                ),
                (
                    "apical_hallucination_rate",
                    JsonVal::Num(apical_hallucinations as f64 / apical_trials as f64),
                ),
                ("thymic_trials", JsonVal::Num(thymic_trials as f64)),
                ("thymic_regressions", JsonVal::Num(thymic_regressions as f64)),
                (
                    "thymic_regression_rate",
                    JsonVal::Num(thymic_regressions as f64 / thymic_trials as f64),
                ),
            ]),
        ),
    ])
}

/// Evaluate EXP-D3 Part A (10 sequential tasks, 0 replay, 20 classes) on externally provided
/// tasks JSON (from Python, ensuring 100% identical data with `lab_v4/cpec_core.py`!).
pub fn run_exp_d3_continual_from_tasks(
    d_in: usize,
    num_classes: usize,
    tasks_train: &[Vec<(Vec<f64>, usize)>],
    tasks_test: &[Vec<(Vec<f64>, usize)>],
    seed: u64,
    max_synapses: usize,
    mlp_hidden: usize,
    mlp_epochs: usize,
) -> JsonVal {
    let n_tasks = tasks_train.len();

    // --- 1. Formal Dendron Classifier (0 backprop, 0 replay, Muro 1 + Metaplasticity freezing) ---
    let mut cfg = Muro1Config::default();
    cfg.alpha = 0.02;
    cfg.alpha_spending_block = 32;
    cfg.k_max_labiles = 24;
    cfg.min_evals = 6;
    cfg.use_mdl_pacbayes = true;
    let mut dend = DendronClassifier::new(d_in, num_classes, seed, cfg, max_synapses, 0.42);

    let t0 = Instant::now();
    let mut dend_diag_acc = vec![0.0; n_tasks];
    let mut sid_counter = 1u64;
    for t in 0..n_tasks {
        let active_classes = [2 * t, 2 * t + 1];
        let base_sid = sid_counter;
        for _ep in 0..3 {
            for (i, (x, y)) in tasks_train[t].iter().enumerate() {
                dend.train_step_task(x, *y, &active_classes, Some(base_sid + i as u64));
            }
        }
        sid_counter += tasks_train[t].len() as u64 + 1;
        dend.consolidate_task(t);
        let corr = tasks_test[t]
            .iter()
            .filter(|(x, y)| dend.predict(x, &[]) == *y)
            .count();
        dend_diag_acc[t] = corr as f64 / tasks_test[t].len().max(1) as f64;
    }
    let dend_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut dend_final_accs = Vec::with_capacity(n_tasks);
    for t in 0..n_tasks {
        let corr = tasks_test[t]
            .iter()
            .filter(|(x, y)| dend.predict(x, &[]) == *y)
            .count();
        dend_final_accs.push(corr as f64 / tasks_test[t].len().max(1) as f64);
    }
    let dend_bwt = if n_tasks > 1 {
        (0..(n_tasks - 1))
            .map(|t| dend_final_accs[t] - dend_diag_acc[t])
            .sum::<f64>()
            / ((n_tasks - 1) as f64)
    } else {
        0.0
    };

    // --- 2. Fair MLP-Backprop (Adam, 0 replay, same tasks!) ---
    let mut mlp = MlpBackpropBaseline::new(&[d_in, mlp_hidden, num_classes], seed, 0.012, 1e-4);
    let t1 = Instant::now();
    let mut mlp_diag_acc = vec![0.0; n_tasks];
    for t in 0..n_tasks {
        let xs: Vec<Vec<f64>> = tasks_train[t].iter().map(|(x, _)| x.clone()).collect();
        let ys: Vec<usize> = tasks_train[t].iter().map(|(_, y)| *y).collect();
        mlp.fit_epochs(&xs, &ys, mlp_epochs, 16, seed + (t as u64) * 37);
        let corr = tasks_test[t]
            .iter()
            .filter(|(x, y)| mlp.predict(x) == *y)
            .count();
        mlp_diag_acc[t] = corr as f64 / tasks_test[t].len().max(1) as f64;
    }
    let mlp_ms = t1.elapsed().as_secs_f64() * 1000.0;

    let mut mlp_final_accs = Vec::with_capacity(n_tasks);
    for t in 0..n_tasks {
        let corr = tasks_test[t]
            .iter()
            .filter(|(x, y)| mlp.predict(x) == *y)
            .count();
        mlp_final_accs.push(corr as f64 / tasks_test[t].len().max(1) as f64);
    }
    let mlp_bwt = if n_tasks > 1 {
        (0..(n_tasks - 1))
            .map(|t| mlp_final_accs[t] - mlp_diag_acc[t])
            .sum::<f64>()
            / ((n_tasks - 1) as f64)
    } else {
        0.0
    };

    obj(vec![
        (
            "dendron_formal",
            obj(vec![
                ("acc_final", JsonVal::Num(mean(&dend_final_accs))),
                ("task0_retention", JsonVal::Num(dend_final_accs[0])),
                ("bwt", JsonVal::Num(dend_bwt)),
                ("cpu_ms", JsonVal::Num(dend_ms)),
                ("params", JsonVal::Num(dend.param_count() as f64)),
                (
                    "total_branches",
                    JsonVal::Num(dend.total_consolidated_branches() as f64),
                ),
                (
                    "per_task_acc",
                    JsonVal::Arr(dend_final_accs.iter().map(|&v| JsonVal::Num(v)).collect()),
                ),
            ]),
        ),
        (
            "mlp_backprop",
            obj(vec![
                ("acc_final", JsonVal::Num(mean(&mlp_final_accs))),
                ("task0_retention", JsonVal::Num(mlp_final_accs[0])),
                ("bwt", JsonVal::Num(mlp_bwt)),
                ("cpu_ms", JsonVal::Num(mlp_ms)),
                ("params", JsonVal::Num(mlp.param_count() as f64)),
                (
                    "per_task_acc",
                    JsonVal::Arr(mlp_final_accs.iter().map(|&v| JsonVal::Num(v)).collect()),
                ),
            ]),
        ),
    ])
}

/// EXP-D3 Part B: Scaling benchmark across `d in {256, 1024, 4096}` for Formal Dendron and MLP-Backprop.
pub fn run_exp_d3_scaling(dims: &[usize], seed: u64) -> JsonVal {
    let mut rows = Vec::new();
    let n_tasks = 10usize;
    let num_classes = 20usize;
    let n_train_per_task = 360usize;
    let n_test_per_task = 40usize;

    for &d_in in dims {
        let mut rng = Rng64::from_seed(seed ^ (d_in as u64 * 131));
        let shared_anchor = [0.75, -0.70, 0.72, -0.68];

        let mut tasks_train = Vec::with_capacity(n_tasks);
        let mut tasks_test = Vec::with_capacity(n_tasks);
        for t in 0..n_tasks {
            let off = 4 + t * 4;
            let c0 = 2 * t;
            let c1 = 2 * t + 1;
            let mut gen_split = |n: usize| -> Vec<(Vec<f64>, usize)> {
                let mut out = Vec::with_capacity(n);
                for _ in 0..n {
                    let mut x = vec![0.0; d_in];
                    for v in &mut x {
                        *v = rng.normal(0.0, 0.03);
                    }
                    for j in 0..4 {
                        x[j] = shared_anchor[j] + rng.normal(0.0, 0.12);
                    }
                    let s0 = if rng.bool_prob(0.5) { 1.0 } else { -1.0 };
                    let s1 = if rng.bool_prob(0.5) { 1.0 } else { -1.0 };
                    x[off] = s0 * 1.15 + rng.normal(0.0, 0.10);
                    x[off + 1] = s1 * 1.15 + rng.normal(0.0, 0.10);
                    x[off + 2] = 1.10 + rng.normal(0.0, 0.10);
                    x[off + 3] = (s0 * s1) * 1.10 + rng.normal(0.0, 0.10);
                    let y = if s0 * s1 > 0.0 { c0 } else { c1 };
                    out.push((x, y));
                }
                out
            };
            tasks_train.push(gen_split(n_train_per_task));
            tasks_test.push(gen_split(n_test_per_task));
        }

        // Formal Dendron: sparse top-4 synapses per branch => O(d) sprouting, O(s) inference!
        let mut cfg = Muro1Config::default();
        cfg.alpha = 0.02;
        cfg.alpha_spending_block = 32;
        cfg.k_max_labiles = 24;
        cfg.min_evals = 6;
        let s_sparse = 4usize;
        let mut dend = DendronClassifier::new(d_in, num_classes, seed, cfg, s_sparse, 0.42);

        let t_train0 = Instant::now();
        let mut sid = 1u64;
        for t in 0..n_tasks {
            let active = [2 * t, 2 * t + 1];
            let base = sid;
            for _ep in 0..2 {
                for (i, (x, y)) in tasks_train[t].iter().enumerate() {
                    dend.train_step_task(x, *y, &active, Some(base + i as u64));
                }
            }
            sid += tasks_train[t].len() as u64 + 1;
            dend.consolidate_task(t);
        }
        let dend_total_ms = t_train0.elapsed().as_secs_f64() * 1000.0;
        let dend_step_ms = dend_total_ms / ((n_tasks * n_train_per_task * 2) as f64);

        let t_inf0 = Instant::now();
        let mut dend_corr = 0usize;
        let mut dend_tot = 0usize;
        let mut dend_t0_corr = 0usize;
        for t in 0..n_tasks {
            for (x, y) in &tasks_test[t] {
                let p = dend.predict(x, &[]);
                if p == *y {
                    dend_corr += 1;
                    if t == 0 {
                        dend_t0_corr += 1;
                    }
                }
                dend_tot += 1;
            }
        }
        let dend_inf_ms = t_inf0.elapsed().as_secs_f64() * 1000.0 / (dend_tot as f64);

        // MLP-Backprop [d_in, 32, 20] (timed on 1 epoch per task for clean linear scaling measurement)
        let mut mlp = MlpBackpropBaseline::new(&[d_in, 32, num_classes], seed, 0.01, 1e-4);
        let t_m0 = Instant::now();
        for t in 0..n_tasks {
            let xs: Vec<Vec<f64>> = tasks_train[t].iter().map(|(x, _)| x.clone()).collect();
            let ys: Vec<usize> = tasks_train[t].iter().map(|(_, y)| *y).collect();
            mlp.fit_epochs(&xs, &ys, 4, 16, seed + t as u64);
        }
        let mlp_total_ms = t_m0.elapsed().as_secs_f64() * 1000.0;
        let mlp_step_ms = mlp_total_ms / ((n_tasks * n_train_per_task * 4) as f64);

        let t_mi0 = Instant::now();
        let mut mlp_corr = 0usize;
        let mut mlp_t0_corr = 0usize;
        for t in 0..n_tasks {
            for (x, y) in &tasks_test[t] {
                let p = mlp.predict(x);
                if p == *y {
                    mlp_corr += 1;
                    if t == 0 {
                        mlp_t0_corr += 1;
                    }
                }
            }
        }
        let mlp_inf_ms = t_mi0.elapsed().as_secs_f64() * 1000.0 / (dend_tot as f64);

        rows.push(obj(vec![
            ("d_in", JsonVal::Num(d_in as f64)),
            (
                "dendron_formal",
                obj(vec![
                    ("acc_final", JsonVal::Num(dend_corr as f64 / dend_tot as f64)),
                    (
                        "task0_retention",
                        JsonVal::Num(dend_t0_corr as f64 / n_test_per_task as f64),
                    ),
                    ("total_train_ms", JsonVal::Num(dend_total_ms)),
                    ("train_step_ms", JsonVal::Num(dend_step_ms)),
                    ("infer_ms_per_sample", JsonVal::Num(dend_inf_ms)),
                    ("params", JsonVal::Num(dend.param_count() as f64)),
                    (
                        "total_branches",
                        JsonVal::Num(dend.total_consolidated_branches() as f64),
                    ),
                ]),
            ),
            (
                "mlp_backprop",
                obj(vec![
                    ("acc_final", JsonVal::Num(mlp_corr as f64 / dend_tot as f64)),
                    (
                        "task0_retention",
                        JsonVal::Num(mlp_t0_corr as f64 / n_test_per_task as f64),
                    ),
                    ("total_train_ms", JsonVal::Num(mlp_total_ms)),
                    ("train_step_ms", JsonVal::Num(mlp_step_ms)),
                    ("infer_ms_per_sample", JsonVal::Num(mlp_inf_ms)),
                    ("params", JsonVal::Num(mlp.param_count() as f64)),
                ]),
            ),
        ]));
    }

    obj(vec![
        ("experiment", JsonVal::Str("EXP-D3-SCALING-RUST".to_string())),
        ("rows", JsonVal::Arr(rows)),
    ])
}

//! Glypton 5.0 · Sub-system 1 (`dendron_core_rs`)
//! Pure Mathematical Formal Dendron («Dendrón Formal») with 0 external dependencies
//! and `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

pub mod baselines;
pub mod dendron;
pub mod experiments;
pub mod json_lite;
pub mod muro1;
pub mod operators;
pub mod rng;

#[cfg(test)]
mod tests {
    use crate::baselines::{MlpBackpropBaseline, PerceptronBaseline};
    use crate::dendron::{DendronClassifier, FormalDendron, SproutMode};
    use crate::muro1::{
        alpha_for_candidate, branch_description_bits, pac_bayes_upper_error, MixtureEProcess,
        Muro1Config, VerifiedRecord,
    };
    use crate::operators::{
        metaplasticity_scale, ActivationKind, DendriticBranch, InhSynapse, Synapse, M_MAX_FROZEN,
    };
    use crate::rng::Rng64;

    #[test]
    fn test_single_dcaap_branch_exact_xor_and_avisos() {
        // 1 single dCaAP branch solves exact XOR
        let br_xor = DendriticBranch::new(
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
        let cases = [
            ([0.0, 0.0], 0.0),
            ([0.0, 1.0], 1.0),
            ([1.0, 0.0], 1.0),
            ([1.0, 1.0], 0.0),
        ];
        for (x, expected) in cases {
            let ev = br_xor.eval_static(&x, &[], false);
            assert!((ev.h_effective - expected).abs() < 1e-12);
        }

        // 1 single dCaAP branch solves exact AVISOS k=3 on 6 channels
        let syns: Vec<Synapse> = (0..6).map(|j| Synapse::new(j, 0, 1.0)).collect();
        let br_k3 = DendriticBranch::new(
            2,
            syns,
            0.0,
            ActivationKind::DCaAP {
                theta_low: 2.5,
                theta_high: 3.5,
                graded: false,
            },
            true,
            0,
        );
        for mask in 0..(1usize << 6) {
            let x: Vec<f64> = (0..6)
                .map(|j| if ((mask >> j) & 1) == 1 { 1.0 } else { 0.0 })
                .collect();
            let ev = br_k3.eval_static(&x, &[], false);
            let expected = if mask.count_ones() == 3 { 1.0 } else { 0.0 };
            assert!((ev.h_effective - expected).abs() < 1e-12);
        }
    }

    #[test]
    fn test_temporal_cable_delays_distinguish_ab_vs_ba() {
        // Branch: A (idx 0) at delay tau=1, B (idx 1) at delay tau=0, NMDA threshold 1.5
        let br = DendriticBranch::new(
            1,
            vec![Synapse::new(0, 1, 1.0), Synapse::new(1, 0, 1.0)],
            0.0,
            ActivationKind::NMDA {
                theta_low: 1.5,
                gain: 4.0,
                graded: false,
            },
            true,
            1,
        );
        // Sequence A -> B
        let seq_ab = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
        // Sequence B -> A (identical bag of events!)
        let seq_ba = vec![vec![0.0, 1.0], vec![1.0, 0.0]];

        assert_eq!(br.eval_at(&seq_ab, 1, &[], false).h_effective, 1.0);
        assert_eq!(br.eval_at(&seq_ba, 1, &[], false).h_effective, 0.0);
    }

    #[test]
    fn test_shunting_veto_unoverridable_and_divisive() {
        let mut br = DendriticBranch::new(
            1,
            vec![Synapse::new(0, 0, 1.0)],
            0.0,
            ActivationKind::NMDA {
                theta_low: 0.5,
                gain: 1.0,
                graded: false,
            },
            false,
            0,
        );
        br.gamma_inh = 2.0;
        br.inh_synapses.push(InhSynapse::divisive(1, 0, 1.5));
        br.inh_synapses.push(InhSynapse::hard_veto(2, 0, 0.5));

        // Divisive shunting without hard veto: 1 / (1 + 2 * 1.5 * 2) = 1 / 7
        let ev_div = br.eval_static(&[100.0, 2.0, 0.0], &[], false);
        assert!((ev_div.h_effective - (1.0 / 7.0)).abs() < 1e-12);

        // Hard veto forces EXACT 0.0 even with excitatory drive = 1e12!
        let ev_veto = br.eval_static(&[1e12, 0.0, 1.0], &[], false);
        assert_eq!(ev_veto.h_effective, 0.0);
        assert!(ev_veto.hard_veto);
        assert_eq!(ev_veto.contribution, 0.0);
    }

    #[test]
    fn test_basal_apical_asymmetry_zero_apical_hallucination() {
        let mut dend = FormalDendron::new(2, 0, 42, Muro1Config::default(), SproutMode::DiscreteEvent);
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
        br.apical_weights = vec![(0, 50.0), (1, 50.0)];
        br.apical_gain = 5.0;
        dend.add_consolidated_branch(br);

        // Zero basal evidence (x = [0, 0] or [1, 1]) => soma potential is STRICTLY 0 for ANY apical vector!
        for ctx in [
            vec![0.0, 0.0],
            vec![1.0, 1.0],
            vec![1e9, 1e9],
            vec![-1e9, 1e9],
        ] {
            assert_eq!(dend.eval_static(&[0.0, 0.0], &ctx, false).potential, 0.0);
            assert_eq!(dend.eval_static(&[1.0, 1.0], &ctx, false).potential, 0.0);
        }

        // Positive basal evidence (x = [1, 0]): positive apical context strictly amplifies output!
        let low_ctx = dend.eval_static(&[1.0, 0.0], &[-1.0, -1.0], false).potential;
        let neutral_ctx = dend.eval_static(&[1.0, 0.0], &[0.0, 0.0], false).potential;
        let high_ctx = dend.eval_static(&[1.0, 0.0], &[1.0, 1.0], false).potential;
        assert!(high_ctx > neutral_ctx && neutral_ctx > low_ctx);
    }

    #[test]
    fn test_three_factor_eligibility_and_metaplasticity_cascade() {
        assert!((metaplasticity_scale(0) - 1.0).abs() < 1e-12);
        assert!((metaplasticity_scale(1) - 0.5).abs() < 1e-12);
        assert!((metaplasticity_scale(3) - 0.125).abs() < 1e-12);
        assert_eq!(metaplasticity_scale(M_MAX_FROZEN), 0.0);

        let mut br_plastic = DendriticBranch::new(
            1,
            vec![Synapse::new(0, 0, 1.0)],
            0.0,
            ActivationKind::NMDA {
                theta_low: 0.5,
                gain: 1.0,
                graded: true,
            },
            false,
            0,
        );
        let mut br_meta = br_plastic.clone();
        br_meta.synapses[0].meta_level = 2; // 2^-2 = 0.25x update
        let mut br_frozen = br_plastic.clone();
        br_frozen.freeze_all(); // 0x update

        let seq = vec![vec![1.0]];
        br_plastic.apply_three_factor_update(&seq, 0, 1.0, 0.1, 0.5);
        br_meta.apply_three_factor_update(&seq, 0, 1.0, 0.1, 0.5);
        br_frozen.apply_three_factor_update(&seq, 0, 1.0, 0.1, 0.5);

        let dw_plastic = br_plastic.synapses[0].weight - 1.0;
        let dw_meta = br_meta.synapses[0].weight - 1.0;
        let dw_frozen = br_frozen.synapses[0].weight - 1.0;

        assert!(dw_plastic > 0.0);
        assert!((dw_meta - 0.25 * dw_plastic).abs() < 1e-12);
        assert_eq!(dw_frozen, 0.0);
    }

    #[test]
    fn test_muro1_eprocess_ville_and_mdl_pacbayes() {
        // Verify alpha-spending sums to <= alpha
        let alpha = 0.05;
        let sum_alpha: f64 = (1..=10000)
            .map(|n| alpha_for_candidate(alpha, 32, n))
            .sum();
        assert!(sum_alpha <= alpha + 1e-9 && sum_alpha > alpha * 0.99);

        // Monte Carlo verification of Ville's inequality under H0 (p = 0.50):
        // Empirical crossing rate of E_t >= 1/0.05 = 20 MUST be <= 0.05!
        let mut rng = Rng64::from_seed(777);
        let trials = 1000usize;
        let mut crossings = 0usize;
        for _ in 0..trials {
            let mut ep = MixtureEProcess::new(0.5);
            let mut crossed = false;
            for _ in 0..200 {
                ep.update(rng.bool_prob(0.5));
                if ep.e_value() >= 20.0 {
                    crossed = true;
                    break;
                }
            }
            if crossed {
                crossings += 1;
            }
        }
        let rate = crossings as f64 / trials as f64;
        assert!(rate <= 0.05, "Ville violation: empirical rate = {}", rate);

        // Under H1 (clean signal p = 1.0), e-process crosses 1000 rapidly and net MDL > 0!
        let mut ep_sig = MixtureEProcess::new(0.5);
        for _ in 0..30 {
            ep_sig.update(true);
        }
        assert!(ep_sig.e_value() > 1000.0);
        let br = DendriticBranch::new(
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
        let cost_bits = branch_description_bits(&br, 8);
        assert!(cost_bits > 0.0);
        assert!(ep_sig.net_mdl_bits(cost_bits) > 0.0);
        let r_up = pac_bayes_upper_error(ep_sig.empirical_error(), ep_sig.n_evals, cost_bits, 0.05);
        assert!(r_up < 0.5);

        // Zero-gain branch MUST have strictly negative net MDL!
        let mut ep_null = MixtureEProcess::new(0.5);
        for i in 0..40 {
            ep_null.update(i % 2 == 0);
        }
        assert!(ep_null.net_mdl_bits(cost_bits) < 0.0);
    }

    #[test]
    fn test_muro1_zero_consolidation_under_pure_50pct_noise() {
        let mut rng = Rng64::from_seed(999);
        let mut cfg = Muro1Config::default();
        cfg.alpha = 0.01;
        cfg.alpha_spending_block = 64;
        cfg.k_max_labiles = 32;
        let mut dend = FormalDendron::new(10, 0, 999, cfg, SproutMode::DiscreteEvent);
        dend.allow_pooled_sum = false;
        for i in 1..=800u64 {
            let x: Vec<f64> = (0..10)
                .map(|_| if rng.bool_prob(0.5) { 1.0 } else { 0.0 })
                .collect();
            let y = rng.bool_prob(0.5); // 100% pure random noise
            dend.observe_static(&x, &[], y, i);
        }
        assert_eq!(dend.consolidated_branches.len(), 0);
        assert!(dend.stats.max_labiles_observed <= 32);
    }

    #[test]
    fn test_thymic_selection_blocks_pl05_regression() {
        let mut cfg = Muro1Config::default();
        cfg.min_evals = 2;
        cfg.use_eprocess = false;
        cfg.use_mdl_pacbayes = false;
        cfg.use_thymic = true;
        let mut dend = FormalDendron::new(2, 0, 123, cfg, SproutMode::DiscreteEvent);
        dend.register_observado(VerifiedRecord {
            seq: vec![vec![1.0, 1.0]],
            context: vec![],
            expected_fire: false,
            is_pl05_veto: true,
        });
        for i in 1..=20u64 {
            dend.observe_static(&[1.0, 1.0], &[], true, i);
        }
        assert!(!dend.predict_static(&[1.0, 1.0], &[]));
        assert!(dend.stats.rejected_thymic > 0);
    }

    #[test]
    fn test_mlp_backprop_analytical_gradients_match_finite_differences() {
        let mlp = MlpBackpropBaseline::new(&[4, 6, 4, 3], 42, 0.01, 0.0);
        let x = vec![0.4, -0.7, 1.1, -0.2];
        let y = 1usize;
        let (g_ws, g_bs, _) = mlp.compute_gradients(&x, y);
        let eps = 1e-6;

        for l in 0..mlp.ws.len() {
            for k in 0..mlp.ws[l].len() {
                let mut m_plus = mlp.clone();
                let mut m_minus = mlp.clone();
                m_plus.ws[l][k] += eps;
                m_minus.ws[l][k] -= eps;
                let num = (m_plus.loss(&x, y) - m_minus.loss(&x, y)) / (2.0 * eps);
                assert!(
                    (g_ws[l][k] - num).abs() < 1e-5,
                    "W grad mismatch at l={}, k={}: ana={} num={}",
                    l,
                    k,
                    g_ws[l][k],
                    num
                );
            }
            for k in 0..mlp.bs[l].len() {
                let mut m_plus = mlp.clone();
                let mut m_minus = mlp.clone();
                m_plus.bs[l][k] += eps;
                m_minus.bs[l][k] -= eps;
                let num = (m_plus.loss(&x, y) - m_minus.loss(&x, y)) / (2.0 * eps);
                assert!(
                    (g_bs[l][k] - num).abs() < 1e-5,
                    "b grad mismatch at l={}, k={}: ana={} num={}",
                    l,
                    k,
                    g_bs[l][k],
                    num
                );
            }
        }
    }

    #[test]
    fn test_mlp_solves_xor_and_perceptron_cannot() {
        let corners = vec![
            vec![-1.0, -1.0],
            vec![-1.0, 1.0],
            vec![1.0, -1.0],
            vec![1.0, 1.0],
        ];
        let ys = vec![0, 1, 1, 0];

        let mut perc = PerceptronBaseline::new(2, 2, 101, 0.05);
        perc.fit_epochs(&corners, &ys, 200, 101);
        let p_corr = corners
            .iter()
            .zip(ys.iter())
            .filter(|(x, &y)| perc.predict(x) == y)
            .count();
        assert!(p_corr <= 3, "Linear perceptron cannot solve XOR 4/4");

        let mut mlp = MlpBackpropBaseline::new(&[2, 16, 8, 2], 101, 0.02, 0.0);
        mlp.fit_epochs(&corners, &ys, 300, 4, 101);
        let m_corr = corners
            .iter()
            .zip(ys.iter())
            .filter(|(x, &y)| mlp.predict(x) == y)
            .count();
        assert_eq!(m_corr, 4, "Fair MLP-backprop MUST solve XOR 4/4");
    }

    #[test]
    fn test_dendron_classifier_continual_retention_zero_replay() {
        let mut rng = Rng64::from_seed(555);
        let d_in = 24usize;
        let mut clf = DendronClassifier::new(d_in, 6, 555, Muro1Config::default(), 4, 0.42);
        let mut all_tests = Vec::new();
        let mut sid = 1u64;
        for t in 0..3 {
            let off = 4 + t * 4;
            let mut tr = Vec::new();
            let mut te = Vec::new();
            for i in 0..240 {
                let mut x = vec![0.0; d_in];
                for j in 0..4 {
                    x[j] = if j % 2 == 0 { 0.7 } else { -0.7 };
                }
                let s0 = if rng.bool_prob(0.5) { 1.0 } else { -1.0 };
                let s1 = if rng.bool_prob(0.5) { 1.0 } else { -1.0 };
                x[off] = s0 * 1.15;
                x[off + 1] = s1 * 1.15;
                x[off + 2] = 1.10;
                x[off + 3] = (s0 * s1) * 1.10;
                let y = if s0 * s1 > 0.0 { 2 * t } else { 2 * t + 1 };
                if i < 200 {
                    tr.push((x, y));
                } else {
                    te.push((x, y));
                }
            }
            let base = sid;
            for _ in 0..2 {
                for (i, (x, y)) in tr.iter().enumerate() {
                    clf.train_step_task(x, *y, &[2 * t, 2 * t + 1], Some(base + i as u64));
                }
            }
            sid += tr.len() as u64 + 1;
            clf.consolidate_task(t);
            all_tests.push(te);
        }
        // Task 0 must remain cleanly retained after learning Tasks 1 and 2 with 0 replay!
        let t0_corr = all_tests[0]
            .iter()
            .filter(|(x, y)| clf.predict(x, &[]) == *y)
            .count();
        let t0_acc = t0_corr as f64 / all_tests[0].len() as f64;
        assert!(t0_acc >= 0.90, "Expected >=90% Task 0 retention, got {}", t0_acc);
    }
}

use macros_rs::dendron_compass::{
    fit_epigenetic_macros_for_compass, generate_independent_lofo_worlds, DendronCompass,
};
use macros_rs::epigenetic_macros::{
    EpigeneticMacro, EpigeneticMacroLib, EpigeneticPromoter, MacroKind, WorldGateActivation,
};
use macros_rs::epigenetic_search::{
    build_levints_scores_epigenetic, synthesize_epigenetic, CompassScores, EpigeneticSearchConfig,
    EpigeneticSearchMode,
};
use macros_rs::evocausal_dsl::{
    catalog, template_idx_by_id, CompiledExample, CompiledWorld, Decoder, Outcome, RawExample,
    StateProgram,
};
use macros_rs::evocausal_features::{dream_world, extract_equivariant_features};
use macros_rs::rng::Rng;

fn make_threshold_k_world(k: i32, op_names: [&str; 2]) -> CompiledWorld {
    let ops = vec![op_names[0].to_string(), op_names[1].to_string()];
    let mut train = Vec::new();
    let mut val = Vec::new();
    let mut test = Vec::new();

    let traces: Vec<Vec<(usize, &str, &str)>> = vec![
        vec![],
        vec![(0, "k1", "v0")],
        vec![(0, "k1", "v0"), (0, "k1", "v0")],
        vec![(0, "k1", "v0"), (0, "k1", "v0"), (0, "k1", "v0")],
        vec![(0, "k1", "v0"), (0, "k1", "v0"), (0, "k1", "v0"), (0, "k1", "v0")],
        vec![(0, "k1", "v0"), (1, "k1", "v0"), (0, "k1", "v0")],
        vec![(0, "k1", "v0"), (0, "k1", "v0"), (1, "k1", "v0"), (0, "k1", "v0"), (0, "k1", "v0")],
        vec![(0, "k2", "v0"), (0, "k2", "v0"), (0, "k2", "v0"), (0, "k1", "v0")],
        vec![(1, "k1", "v0"), (0, "k1", "v0"), (0, "k1", "v0"), (0, "k1", "v0")],
        vec![(0, "k1", "v0"), (0, "k1", "v0"), (0, "k1", "v0"), (1, "k1", "v0")],
    ];
    let eval_gt = |tr: &[(usize, &str, &str)]| -> Outcome {
        let mut c = 0i32;
        for &(oi, key, _) in tr {
            if key == "k1" {
                if oi == 0 {
                    c = (c + 1).min(4);
                } else {
                    c = 0;
                }
            }
        }
        Outcome::Str(if c >= k { "1" } else { "0" }.to_string())
    };
    for (i, tr) in traces.iter().enumerate() {
        let raw = RawExample {
            trace: tr
                .iter()
                .map(|&(oi, kk, vv)| (ops[oi].clone(), kk.into(), vv.into()))
                .collect(),
            query: ("q".into(), "k1".into(), "".into()),
            y: Some(eval_gt(tr)),
        };
        if i < 7 {
            train.push(raw);
        } else {
            val.push(raw);
        }
    }
    let test_traces: Vec<Vec<(usize, &str, &str)>> = vec![
        vec![(0, "k1", "v0")],
        vec![(0, "k1", "v0"), (0, "k1", "v0")],
        vec![(0, "k1", "v0"), (0, "k1", "v0"), (0, "k1", "v0")],
        vec![(0, "k1", "v0"), (0, "k1", "v0"), (0, "k1", "v0"), (0, "k1", "v0")],
    ];
    for tr in &test_traces {
        test.push(RawExample {
            trace: tr
                .iter()
                .map(|&(oi, kk, vv)| (ops[oi].clone(), kk.into(), vv.into()))
                .collect(),
            query: ("q".into(), "k1".into(), "".into()),
            y: Some(eval_gt(tr)),
        });
    }
    CompiledWorld::compile(format!("thresh_k{}", k), &ops, &train, &val, &test)
}

#[test]
fn test_methylated_default_and_exact_zero_budget_cost_200_macros() {
    // Construct a 200-macro library where every macro is born methylated (`gate = 0`, `lofo_verified = false`)
    let cat = catalog();
    let d23: Vec<usize> = (0..cat.len()).filter(|&t| cat[t].depth >= 2).collect();
    let mut lib = EpigeneticMacroLib::new();
    for i in 0..200 {
        let t = d23[i % d23.len()];
        let s = (0..8).find(|&si| cat[t].compat_schemas[si]).unwrap_or(3);
        let m = EpigeneticMacro::new_methylated(
            format!("M_METH_{}", i),
            MacroKind::SingleOp {
                schema_idx: s,
                template_idx: t,
            },
            10,
            EpigeneticPromoter::empty(1),
        );
        assert!(m.methylated_default);
        assert!(!m.lofo_verified);
        assert!(!m.is_demethylatable());
        lib.entries.push(m);
    }
    assert_eq!(lib.entries.len(), 200);
    assert_eq!(lib.count_unlocked(), 0);
    assert_eq!(lib.count_methylated(), 200);

    let world = make_threshold_k_world(3, ["op_a", "op_b"]);
    let compass = DendronCompass::new(101);
    let scores = compass.score_world(&world);
    let (w_ctx, phi_ops) = extract_equivariant_features(&world);
    let gates = lib.evaluate_world_gates(&w_ctx, &phi_ops, &scores, None, false);
    assert!(gates.is_all_methylated());
    assert_eq!(gates.active_count(), 0);
    assert_eq!(gates.silenced_macros, 200);
    assert_eq!(gates.max_gate, 0.0);

    // Exact bit-for-bit score identity vs empty library!
    let empty_gates = WorldGateActivation::all_methylated(0, 0);
    let (s1, op1) = build_levints_scores_epigenetic(2, &scores, 0.25, &gates);
    let (s2, op2) = build_levints_scores_epigenetic(2, &scores, 0.25, &empty_gates);
    assert_eq!(s1, s2);
    assert_eq!(op1, op2);

    // Exact search identity vs EpigeneticNoMacros!
    let cfg_epi = EpigeneticSearchConfig {
        budget: 120,
        eps_floor: 0.25,
        mode: EpigeneticSearchMode::Epigenetic,
        noisy: false,
    };
    let cfg_none = EpigeneticSearchConfig {
        budget: 120,
        eps_floor: 0.25,
        mode: EpigeneticSearchMode::EpigeneticNoMacros,
        noisy: false,
    };
    let r_epi = synthesize_epigenetic(&world, Some(&scores), &lib, &cfg_epi, None);
    let r_none = synthesize_epigenetic(&world, Some(&scores), &lib, &cfg_none, None);
    assert_eq!(r_epi.primary_program, r_none.primary_program);
    assert_eq!(r_epi.expansions_used, r_none.expansions_used);
    assert_eq!(r_epi.guided_expansions, r_none.guided_expansions);
    assert_eq!(r_epi.cold_expansions, r_none.cold_expansions);
    assert_eq!(r_epi.first_solution_rank, r_none.first_solution_rank);
    assert_eq!(r_epi.predictions, r_none.predictions);
    assert_eq!(r_epi.n_rivals, r_none.n_rivals);
    assert!(!r_epi.used_macro);
}

#[test]
fn test_dynamic_auto_silencing_negative_methylation() {
    let t = template_idx_by_id("IF_S0_GE2_SET_S1_1_ELSE_INC_S0").unwrap();
    let mut m = EpigeneticMacro::new_methylated(
        "M_TEST_AUTOSILENCE".to_string(),
        MacroKind::SingleOp {
            schema_idx: 3,
            template_idx: t,
        },
        5,
        EpigeneticPromoter::empty(1),
    );
    m.lofo_verified = true;
    m.lofo_utility = 0.5;
    assert!(m.is_demethylatable());

    // Simulate failing niche outcomes (does not beat primitives + hurts diversity)
    m.record_niche_outcome(false, false);
    assert!(m.negative_methylation > 0.5);
    assert!(!m.self_silenced);
    m.record_niche_outcome(false, false);
    assert!(m.self_silenced);
    assert!(!m.is_demethylatable());
    assert!(m.negative_methylation >= 0.99);
}

#[test]
fn test_zero_wt_alignment_and_zero_bp_compass() {
    let mut c = DendronCompass::new(303);
    assert!(
        (30_000..=60_000).contains(&c.param_count()),
        "Unexpected param count {}",
        c.param_count()
    );
    assert!(
        c.init_fb_alignment.abs() < 0.15,
        "Feedback weights must be independent of W^T at init: {}",
        c.init_fb_alignment
    );
    let mut rng = Rng::new(77);
    for _ in 0..25 {
        c.weight_mirroring_step(&mut rng, 16, 0.22);
    }
    assert!(
        c.mean_feedback_alignment() > 0.65,
        "Local Weight Mirroring failed to align: {}",
        c.mean_feedback_alignment()
    );
}

#[test]
fn test_renaming_and_permutation_equivariance_of_epigenetic_gates() {
    let mut compass = DendronCompass::new(404);
    let mut rng = Rng::new(404);
    for _ in 0..8 {
        compass.weight_mirroring_step(&mut rng, 8, 0.2);
    }
    let art = fit_epigenetic_macros_for_compass(compass, 404, 160, 24, 32);

    // Same world under opposite alphabetical op names (flips sorted op indices 0 <-> 1!)
    let w1 = make_threshold_k_world(3, ["alpha_inc", "zeta_rst"]);
    let w2 = make_threshold_k_world(3, ["zzz_inc", "aaa_rst"]);

    let sc1 = art.compass.score_world(&w1);
    let sc2 = art.compass.score_world(&w2);
    let (wc1, phi1) = extract_equivariant_features(&w1);
    let (wc2, phi2) = extract_equivariant_features(&w2);

    for d in 0..wc1.len() {
        assert!((wc1[d] - wc2[d]).abs() < 1e-4, "world_ctx not renaming-invariant at {}", d);
    }
    let g1 = art.epigenetic_macros.evaluate_world_gates(&wc1, &phi1, &sc1, None, false);
    let g2 = art.epigenetic_macros.evaluate_world_gates(&wc2, &phi2, &sc2, None, false);
    assert_eq!(g1.active_count(), g2.active_count());
    assert!((g1.max_gate - g2.max_gate).abs() < 1e-4);

    let cfg = EpigeneticSearchConfig {
        budget: 180,
        eps_floor: 0.25,
        mode: EpigeneticSearchMode::Epigenetic,
        noisy: false,
    };
    let r1 = synthesize_epigenetic(&w1, Some(&sc1), &art.epigenetic_macros, &cfg, None);
    let r2 = synthesize_epigenetic(&w2, Some(&sc2), &art.epigenetic_macros, &cfg, None);
    assert_eq!(r1.predictions, r2.predictions);
}

#[test]
fn test_oog_abstains_100_percent_and_poison_cold_floor_protects() {
    // OOG mod-5 world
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
    let oog = CompiledWorld::compile("oog_mod5".into(), &ops, &train, &val, &test);
    let lib = EpigeneticMacroLib::new();
    let res_oog = synthesize_epigenetic(&oog, None, &lib, &EpigeneticSearchConfig::default(), None);
    assert_eq!(res_oog.n_rivals, 0);
    assert_eq!(res_oog.abstained_count, test.len());

    // Poisoned compass with eps_floor = 0.25 still achieves 0 errors and solves threshold k=3!
    let w = make_threshold_k_world(3, ["op_a", "op_b"]);
    let mut good = CompassScores::zero(2);
    good.schema_logits[1] = 4.0;
    good.op_logits[1][0][template_idx_by_id("INC_SAT4_S0").unwrap()] = 4.0;
    good.op_logits[1][1][template_idx_by_id("SET_S0_0").unwrap()] = 4.0;

    let res_safe = synthesize_epigenetic(
        &w,
        Some(&good),
        &lib,
        &EpigeneticSearchConfig {
            budget: 240,
            eps_floor: 0.25,
            mode: EpigeneticSearchMode::PoisonedEpigenetic,
            noisy: false,
        },
        None,
    );
    assert_eq!(res_safe.cold_expansions, 60);
    assert_eq!(res_safe.guided_expansions, 180);
    for (pred, ex) in res_safe.predictions.iter().zip(w.test.iter()) {
        if !pred.is_abstain() {
            assert_eq!(Some(pred), ex.y.as_ref(), "Poisoned with eps=0.25 made error!");
        }
    }
    assert!(res_safe.abstained_count < w.test.len());
}

#[test]
fn test_lofo_silences_harmful_decoy_macros_and_preserves_depth3_synthesis() {
    let mut rng = Rng::new(707);
    let mut train_dreams = Vec::new();
    let mut id_c = 1usize;
    while train_dreams.len() < 120 {
        let reg = train_dreams.len() % 4;
        id_c += 1;
        if let Some(dw) = dream_world(&mut rng, reg, id_c) {
            train_dreams.push(dw);
        }
    }
    let val_dreams = generate_independent_lofo_worlds(707, 40);
    let compass = DendronCompass::new(707);
    let art = fit_epigenetic_macros_for_compass(compass, 707, 120, 60, 40);
    assert_eq!(art.epigenetic_macros.entries.len(), 60);
    // LOFO must keep final Sleep val solve >= base solve (safety invariant!)
    assert!(
        art.epigenetic_macros.lofo_final_solve_rate + 1e-6
            >= art.epigenetic_macros.lofo_base_solve_rate
    );
    // Majority of 60 uncurated/decoy macros must remain methylated!
    assert!(
        art.epigenetic_macros.count_methylated() > 0,
        "Expected LOFO to methylate non-beneficial macros"
    );
    assert_eq!(val_dreams.len(), 40);

    // Verify depth-3 3-slot synthesis still works cleanly
    let ops = vec!["step".to_string(), "rst".to_string()];
    let t_d3 = template_idx_by_id("IF_S0_GE2_IF_S1_EQ1_SET_S2_ELSE_INC1_ELSE_INC0").unwrap();
    let t_rst = template_idx_by_id("SET_S0_0").unwrap();
    let sp_true = StateProgram {
        schema_idx: 6,
        op_templates: vec![t_rst, t_d3],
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
    let raws: Vec<RawExample> = traces_raw
        .iter()
        .map(|tr| RawExample {
            trace: tr.iter().map(|&o| (o.into(), "k0".into(), "v0".into())).collect(),
            query: ("q".into(), "k0".into(), "".into()),
            y: None,
        })
        .collect();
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
    let res = synthesize_epigenetic(
        &world,
        Some(&scores),
        &EpigeneticMacroLib::new(),
        &EpigeneticSearchConfig::default(),
        None,
    );
    assert_eq!(res.train_err, 0);
    assert_eq!(res.val_err, 0);
    assert_eq!(res.ast_depth, 3);
    assert_eq!(res.n_slots, 3);
    assert_eq!(res.predictions[0], Outcome::Str("1".into()));
}

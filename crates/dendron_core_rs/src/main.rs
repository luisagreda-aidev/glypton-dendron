//! CLI and JSON-RPC line server for `dendron_core_rs` (Glypton 5.0 · Sub-system 1).
//!
//! Commands:
//!   - `info`               : prints crate metadata and capabilities as JSON
//!   - `exp-d1`             : runs EXP-D1 across 5 seeds and emits JSON
//!   - `exp-d2`             : runs EXP-D2 noise sweep + invariants across 5 seeds and emits JSON
//!   - `exp-d3-scaling`     : runs EXP-D3 scaling sweep d in {256, 1024, 4096} and emits JSON
//!   - `exp-d3-continual`   : reads a JSON payload of 10-task train/test splits from stdin and runs
//!                            DendronClassifier + MlpBackpropBaseline on the exact same data
//!   - `server`             : line-delimited JSON-RPC bridge for `dendron_core.py`

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::io::{self, BufRead, Read, Write};

use dendron_core_rs::baselines::{MlpBackpropBaseline, PerceptronBaseline};
use dendron_core_rs::dendron::{DendronClassifier, FormalDendron, SproutMode};
use dendron_core_rs::experiments::{
    run_exp_d1, run_exp_d2, run_exp_d3_continual_from_tasks, run_exp_d3_scaling,
};
use dendron_core_rs::json_lite::{json_to_f64_vec, json_to_seq_f64, obj, parse_json, JsonVal};
use dendron_core_rs::muro1::{Muro1Config, VerifiedRecord};
use dendron_core_rs::operators::{ActivationKind, DendriticBranch, InhSynapse, Synapse};

const DEFAULT_SEEDS: [u64; 5] = [101, 202, 303, 404, 505];

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let cmd = args.get(1).map(|s| s.as_str()).unwrap_or("info");

    match cmd {
        "info" => {
            let info = obj(vec![
                ("crate", JsonVal::Str("dendron_core_rs".to_string())),
                ("version", JsonVal::Str("0.1.0".to_string())),
                ("unsafe_code", JsonVal::Bool(false)),
                ("external_deps", JsonVal::Num(0.0)),
                (
                    "operators",
                    JsonVal::Arr(vec![
                        JsonVal::Str("sparse_delayed_basal_branches".to_string()),
                        JsonVal::Str("dcaap_band_and_nmda".to_string()),
                        JsonVal::Str("shunting_veto_divisive_and_hard".to_string()),
                        JsonVal::Str("larkum_basal_apical_asymmetry".to_string()),
                        JsonVal::Str("three_factor_eligibility_metaplasticity".to_string()),
                        JsonVal::Str("muro1_eprocess_mdl_pacbayes".to_string()),
                        JsonVal::Str("thymic_negative_selection_atp_cap".to_string()),
                    ]),
                ),
            ]);
            println!("{}", info.to_json_string());
        }
        "exp-d1" => {
            let out = run_exp_d1(&DEFAULT_SEEDS);
            println!("{}", out.to_json_string());
        }
        "exp-d2" => {
            let out = run_exp_d2(&DEFAULT_SEEDS);
            println!("{}", out.to_json_string());
        }
        "exp-d3-scaling" => {
            let out = run_exp_d3_scaling(&[256, 1024, 4096], 101);
            println!("{}", out.to_json_string());
        }
        "exp-d3-continual" => {
            let mut buf = String::new();
            if let Err(e) = io::stdin().read_to_string(&mut buf) {
                eprintln!("stdin read error: {}", e);
                std::process::exit(1);
            }
            match handle_exp_d3_continual(&buf) {
                Ok(val) => println!("{}", val.to_json_string()),
                Err(e) => {
                    eprintln!("exp-d3-continual error: {}", e);
                    std::process::exit(1);
                }
            }
        }
        "server" => run_server(),
        other => {
            eprintln!("Unknown command: {}", other);
            std::process::exit(2);
        }
    }
}

fn parse_task_splits(val: &JsonVal) -> Result<Vec<Vec<(Vec<f64>, usize)>>, String> {
    let tasks = val.as_arr().ok_or("Expected array of tasks")?;
    let mut out = Vec::with_capacity(tasks.len());
    for task in tasks {
        let rows = task.as_arr().ok_or("Expected array of examples in task")?;
        let mut parsed_rows = Vec::with_capacity(rows.len());
        for row in rows {
            let x = json_to_f64_vec(row.get("x").ok_or("Missing x")?)?;
            let y = row
                .get("y")
                .and_then(|v| v.as_usize())
                .ok_or("Missing y")?;
            parsed_rows.push((x, y));
        }
        out.push(parsed_rows);
    }
    Ok(out)
}

fn handle_exp_d3_continual(raw: &str) -> Result<JsonVal, String> {
    let req = parse_json(raw)?;
    let d_in = req.get("d_in").and_then(|v| v.as_usize()).ok_or("Missing d_in")?;
    let num_classes = req
        .get("num_classes")
        .and_then(|v| v.as_usize())
        .ok_or("Missing num_classes")?;
    let seed = req.get("seed").and_then(|v| v.as_u64()).unwrap_or(101);
    let max_synapses = req
        .get("max_synapses")
        .and_then(|v| v.as_usize())
        .unwrap_or(8);
    let mlp_hidden = req
        .get("mlp_hidden")
        .and_then(|v| v.as_usize())
        .unwrap_or(48);
    let mlp_epochs = req
        .get("mlp_epochs")
        .and_then(|v| v.as_usize())
        .unwrap_or(18);
    let tasks_train = parse_task_splits(req.get("tasks_train").ok_or("Missing tasks_train")?)?;
    let tasks_test = parse_task_splits(req.get("tasks_test").ok_or("Missing tasks_test")?)?;

    Ok(run_exp_d3_continual_from_tasks(
        d_in,
        num_classes,
        &tasks_train,
        &tasks_test,
        seed,
        max_synapses,
        mlp_hidden,
        mlp_epochs,
    ))
}

struct ServerState {
    next_id: u64,
    dendrons: BTreeMap<u64, FormalDendron>,
    classifiers: BTreeMap<u64, DendronClassifier>,
    perceptrons: BTreeMap<u64, PerceptronBaseline>,
    mlps: BTreeMap<u64, MlpBackpropBaseline>,
}

impl ServerState {
    fn new() -> Self {
        Self {
            next_id: 1,
            dendrons: BTreeMap::new(),
            classifiers: BTreeMap::new(),
            perceptrons: BTreeMap::new(),
            mlps: BTreeMap::new(),
        }
    }

    fn alloc_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }
}

fn parse_muro1_config(val: Option<&JsonVal>) -> Muro1Config {
    let mut cfg = Muro1Config::default();
    if let Some(v) = val {
        if let Some(b) = v.get("enabled").and_then(|x| x.as_bool()) {
            cfg.enabled = b;
            if !b {
                return Muro1Config::unfiltered_ablation();
            }
        }
        if let Some(a) = v.get("alpha").and_then(|x| x.as_f64()) {
            cfg.alpha = a;
        }
        if let Some(b) = v.get("alpha_spending_block").and_then(|x| x.as_usize()) {
            cfg.alpha_spending_block = b;
        }
        if let Some(d) = v.get("pac_bayes_delta").and_then(|x| x.as_f64()) {
            cfg.pac_bayes_delta = d;
        }
        if let Some(k) = v.get("k_max_labiles").and_then(|x| x.as_usize()) {
            cfg.k_max_labiles = k;
        }
        if let Some(m) = v.get("max_evals_atp").and_then(|x| x.as_usize()) {
            cfg.max_evals_atp = m;
        }
        if let Some(m) = v.get("min_evals").and_then(|x| x.as_usize()) {
            cfg.min_evals = m;
        }
        if let Some(b) = v.get("use_eprocess").and_then(|x| x.as_bool()) {
            cfg.use_eprocess = b;
        }
        if let Some(b) = v.get("use_mdl_pacbayes").and_then(|x| x.as_bool()) {
            cfg.use_mdl_pacbayes = b;
        }
        if let Some(b) = v.get("use_thymic").and_then(|x| x.as_bool()) {
            cfg.use_thymic = b;
        }
        if let Some(p) = v.get("null_p0").and_then(|x| x.as_f64()) {
            cfg.null_p0 = p;
        }
    }
    cfg
}

fn handle_rpc(state: &mut ServerState, req: &JsonVal) -> Result<JsonVal, String> {
    let op = req
        .get("op")
        .and_then(|v| v.as_str())
        .ok_or("Missing 'op'")?;

    match op {
        "create_dendron" => {
            let d_in = req.get("d_in").and_then(|v| v.as_usize()).ok_or("Missing d_in")?;
            let max_delay = req.get("max_delay").and_then(|v| v.as_usize()).unwrap_or(0);
            let seed = req.get("seed").and_then(|v| v.as_u64()).unwrap_or(101);
            let mode_str = req
                .get("mode")
                .and_then(|v| v.as_str())
                .unwrap_or("discrete");
            let mode = if mode_str == "continuous" {
                SproutMode::ContinuousSparse
            } else {
                SproutMode::DiscreteEvent
            };
            let cfg = parse_muro1_config(req.get("muro1"));
            let mut d = FormalDendron::new(d_in, max_delay, seed, cfg, mode);
            if let Some(b) = req.get("allow_pooled_sum").and_then(|v| v.as_bool()) {
                d.allow_pooled_sum = b;
            }
            if let Some(b) = req.get("allow_pairwise_filopodia").and_then(|v| v.as_bool()) {
                d.allow_pairwise_filopodia = b;
            }
            if let Some(b) = req.get("allow_veto_sprouting").and_then(|v| v.as_bool()) {
                d.allow_veto_sprouting = b;
            }
            let id = state.alloc_id();
            state.dendrons.insert(id, d);
            Ok(obj(vec![("ok", JsonVal::Bool(true)), ("id", JsonVal::Num(id as f64))]))
        }
        "add_branch" => {
            let id = req.get("id").and_then(|v| v.as_u64()).ok_or("Missing id")?;
            let d = state.dendrons.get_mut(&id).ok_or("Unknown dendron id")?;
            let syns_arr = req
                .get("synapses")
                .and_then(|v| v.as_arr())
                .ok_or("Missing synapses")?;
            let mut syns = Vec::new();
            for s in syns_arr {
                let idx = s.get("idx").and_then(|v| v.as_usize()).ok_or("syn idx")?;
                let delay = s.get("delay").and_then(|v| v.as_usize()).unwrap_or(0);
                let weight = s.get("weight").and_then(|v| v.as_f64()).unwrap_or(1.0);
                let mut syn = Synapse::new(idx, delay, weight);
                if let Some(m) = s.get("meta_level").and_then(|v| v.as_usize()) {
                    syn.meta_level = m as u8;
                }
                syns.push(syn);
            }
            let bias = req.get("bias").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let act_kind = req
                .get("activation")
                .and_then(|v| v.as_str())
                .unwrap_or("dcaap");
            let graded = req.get("graded").and_then(|v| v.as_bool()).unwrap_or(false);
            let activation = if act_kind == "nmda" {
                let theta_low = req.get("theta_low").and_then(|v| v.as_f64()).unwrap_or(0.5);
                let gain = req.get("gain").and_then(|v| v.as_f64()).unwrap_or(4.0);
                ActivationKind::NMDA {
                    theta_low,
                    gain,
                    graded,
                }
            } else {
                let theta_low = req.get("theta_low").and_then(|v| v.as_f64()).unwrap_or(0.5);
                let theta_high = req.get("theta_high").and_then(|v| v.as_f64()).unwrap_or(1.5);
                ActivationKind::DCaAP {
                    theta_low,
                    theta_high,
                    graded,
                }
            };
            let mut br = DendriticBranch::new(0, syns, bias, activation, false, d.max_delay);
            if let Some(g) = req.get("gamma_inh").and_then(|v| v.as_f64()) {
                br.gamma_inh = g;
            }
            if let Some(inh_arr) = req.get("inh_synapses").and_then(|v| v.as_arr()) {
                for ih in inh_arr {
                    let idx = ih.get("idx").and_then(|v| v.as_usize()).ok_or("inh idx")?;
                    let delay = ih.get("delay").and_then(|v| v.as_usize()).unwrap_or(0);
                    let is_veto = ih
                        .get("is_hard_veto")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false);
                    if is_veto {
                        let th = ih.get("veto_threshold").and_then(|v| v.as_f64()).unwrap_or(0.5);
                        br.inh_synapses.push(InhSynapse::hard_veto(idx, delay, th));
                    } else {
                        let w = ih.get("weight").and_then(|v| v.as_f64()).unwrap_or(1.0);
                        br.inh_synapses.push(InhSynapse::divisive(idx, delay, w));
                    }
                }
            }
            if let Some(ap_arr) = req.get("apical_weights").and_then(|v| v.as_arr()) {
                for pair in ap_arr {
                    let pa = pair.as_arr().ok_or("apical weight pair")?;
                    if pa.len() == 2 {
                        let j = pa[0].as_usize().ok_or("apical idx")?;
                        let w = pa[1].as_f64().ok_or("apical w")?;
                        br.apical_weights.push((j, w));
                    }
                }
            }
            if let Some(ag) = req.get("apical_gain").and_then(|v| v.as_f64()) {
                br.apical_gain = ag;
            }
            d.add_consolidated_branch(br);
            Ok(obj(vec![
                ("ok", JsonVal::Bool(true)),
                ("branches", JsonVal::Num(d.consolidated_branches.len() as f64)),
            ]))
        }
        "register_observado" => {
            let id = req.get("id").and_then(|v| v.as_u64()).ok_or("Missing id")?;
            let d = state.dendrons.get_mut(&id).ok_or("Unknown dendron id")?;
            let seq = if let Some(s) = req.get("seq") {
                json_to_seq_f64(s)?
            } else {
                vec![json_to_f64_vec(req.get("x").ok_or("Missing x or seq")?)?]
            };
            let context = req
                .get("context")
                .map(json_to_f64_vec)
                .transpose()?
                .unwrap_or_default();
            let expected_fire = req
                .get("expected_fire")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let is_pl05_veto = req
                .get("is_pl05_veto")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            d.register_observado(VerifiedRecord {
                seq,
                context,
                expected_fire,
                is_pl05_veto,
            });
            Ok(obj(vec![
                ("ok", JsonVal::Bool(true)),
                ("observado_count", JsonVal::Num(d.observado_memory.len() as f64)),
            ]))
        }
        "eval_dendron" => {
            let id = req.get("id").and_then(|v| v.as_u64()).ok_or("Missing id")?;
            let d = state.dendrons.get(&id).ok_or("Unknown dendron id")?;
            let context = req
                .get("context")
                .map(json_to_f64_vec)
                .transpose()?
                .unwrap_or_default();
            let external_veto = req
                .get("external_veto")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let ev = if let Some(s) = req.get("seq") {
                let seq = json_to_seq_f64(s)?;
                d.eval_sequence_causal_max(&seq, &context, external_veto)
            } else {
                let x = json_to_f64_vec(req.get("x").ok_or("Missing x or seq")?)?;
                d.eval_static(&x, &context, external_veto)
            };
            Ok(obj(vec![
                ("ok", JsonVal::Bool(true)),
                ("potential", JsonVal::Num(ev.potential)),
                ("fires", JsonVal::Bool(ev.potential >= d.soma_threshold)),
                ("any_basal_active", JsonVal::Bool(ev.any_basal_active)),
                ("active_branches", JsonVal::Num(ev.active_branches as f64)),
                ("soma_vetoed", JsonVal::Bool(ev.soma_vetoed)),
            ]))
        }
        "observe_dendron" => {
            let id = req.get("id").and_then(|v| v.as_u64()).ok_or("Missing id")?;
            let d = state.dendrons.get_mut(&id).ok_or("Unknown dendron id")?;
            let context = req
                .get("context")
                .map(json_to_f64_vec)
                .transpose()?
                .unwrap_or_default();
            let y = req.get("y").and_then(|v| v.as_bool()).ok_or("Missing y")?;
            let sid = req
                .get("sample_id")
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
            let correct = if let Some(s) = req.get("seq") {
                let seq = json_to_seq_f64(s)?;
                d.observe_sequence(&seq, &context, y, sid)
            } else {
                let x = json_to_f64_vec(req.get("x").ok_or("Missing x or seq")?)?;
                d.observe_static(&x, &context, y, sid)
            };
            Ok(obj(vec![
                ("ok", JsonVal::Bool(true)),
                ("correct", JsonVal::Bool(correct)),
                ("branches", JsonVal::Num(d.consolidated_branches.len() as f64)),
                ("labiles", JsonVal::Num(d.labile_spines.len() as f64)),
            ]))
        }
        "observe_batch_dendron" => {
            let id = req.get("id").and_then(|v| v.as_u64()).ok_or("Missing id")?;
            let d = state.dendrons.get_mut(&id).ok_or("Unknown dendron id")?;
            let epochs = req.get("epochs").and_then(|v| v.as_usize()).unwrap_or(1);
            let ys_arr = req.get("ys").and_then(|v| v.as_arr()).ok_or("Missing ys")?;
            let ys: Vec<bool> = ys_arr
                .iter()
                .map(|v| {
                    v.as_bool()
                        .or_else(|| v.as_f64().map(|f| f > 0.5))
                        .ok_or_else(|| "Invalid y".to_string())
                })
                .collect::<Result<Vec<_>, _>>()?;
            if let Some(seqs_v) = req.get("seqs") {
                let seqs_arr = seqs_v.as_arr().ok_or("Expected seqs array")?;
                let seqs: Vec<Vec<Vec<f64>>> = seqs_arr
                    .iter()
                    .map(json_to_seq_f64)
                    .collect::<Result<Vec<_>, _>>()?;
                for _ in 0..epochs {
                    for (i, (s, &y)) in seqs.iter().zip(ys.iter()).enumerate() {
                        d.observe_sequence(s, &[], y, (i + 1) as u64);
                    }
                }
            } else {
                let xs_arr = req.get("xs").and_then(|v| v.as_arr()).ok_or("Missing xs")?;
                let xs: Vec<Vec<f64>> = xs_arr
                    .iter()
                    .map(json_to_f64_vec)
                    .collect::<Result<Vec<_>, _>>()?;
                for _ in 0..epochs {
                    for (i, (x, &y)) in xs.iter().zip(ys.iter()).enumerate() {
                        d.observe_static(x, &[], y, (i + 1) as u64);
                    }
                }
            }
            Ok(obj(vec![
                ("ok", JsonVal::Bool(true)),
                ("branches", JsonVal::Num(d.consolidated_branches.len() as f64)),
                ("soma_inh", JsonVal::Num(d.soma_inh.len() as f64)),
                ("labiles", JsonVal::Num(d.labile_spines.len() as f64)),
                ("params", JsonVal::Num(d.param_count() as f64)),
            ]))
        }
        "dendron_stats" => {
            let id = req.get("id").and_then(|v| v.as_u64()).ok_or("Missing id")?;
            let d = state.dendrons.get(&id).ok_or("Unknown dendron id")?;
            Ok(obj(vec![
                ("ok", JsonVal::Bool(true)),
                ("consolidated_branches", JsonVal::Num(d.consolidated_branches.len() as f64)),
                ("soma_inh", JsonVal::Num(d.soma_inh.len() as f64)),
                ("labile_spines", JsonVal::Num(d.labile_spines.len() as f64)),
                ("params", JsonVal::Num(d.param_count() as f64)),
                ("total_sprouted", JsonVal::Num(d.stats.total_sprouted as f64)),
                ("total_consolidated", JsonVal::Num(d.stats.total_consolidated as f64)),
                ("rejected_thymic", JsonVal::Num(d.stats.rejected_thymic as f64)),
                ("pruned_atp", JsonVal::Num(d.stats.pruned_atp as f64)),
                ("max_labiles_observed", JsonVal::Num(d.stats.max_labiles_observed as f64)),
            ]))
        }
        "create_classifier" => {
            let d_in = req.get("d_in").and_then(|v| v.as_usize()).ok_or("Missing d_in")?;
            let num_classes = req
                .get("num_classes")
                .and_then(|v| v.as_usize())
                .ok_or("Missing num_classes")?;
            let seed = req.get("seed").and_then(|v| v.as_u64()).unwrap_or(101);
            let max_synapses = req.get("max_synapses").and_then(|v| v.as_usize()).unwrap_or(8);
            let band_hw = req
                .get("band_half_width")
                .and_then(|v| v.as_f64())
                .unwrap_or(0.42);
            let cfg = parse_muro1_config(req.get("muro1"));
            let clf = DendronClassifier::new(d_in, num_classes, seed, cfg, max_synapses, band_hw);
            let id = state.alloc_id();
            state.classifiers.insert(id, clf);
            Ok(obj(vec![("ok", JsonVal::Bool(true)), ("id", JsonVal::Num(id as f64))]))
        }
        "classifier_train_task" => {
            let id = req.get("id").and_then(|v| v.as_u64()).ok_or("Missing id")?;
            let clf = state.classifiers.get_mut(&id).ok_or("Unknown classifier id")?;
            let task_id = req.get("task_id").and_then(|v| v.as_usize()).unwrap_or(0);
            let epochs = req.get("epochs").and_then(|v| v.as_usize()).unwrap_or(2);
            let active: Vec<usize> = req
                .get("active_classes")
                .and_then(|v| v.as_arr())
                .ok_or("Missing active_classes")?
                .iter()
                .map(|v| v.as_usize().ok_or_else(|| "class idx".to_string()))
                .collect::<Result<Vec<_>, _>>()?;
            let xs: Vec<Vec<f64>> = req
                .get("xs")
                .and_then(|v| v.as_arr())
                .ok_or("Missing xs")?
                .iter()
                .map(json_to_f64_vec)
                .collect::<Result<Vec<_>, _>>()?;
            let ys: Vec<usize> = req
                .get("ys")
                .and_then(|v| v.as_arr())
                .ok_or("Missing ys")?
                .iter()
                .map(|v| v.as_usize().ok_or_else(|| "y idx".to_string()))
                .collect::<Result<Vec<_>, _>>()?;
            let base_sid = (task_id as u64 + 1) * 1_000_000;
            for _ in 0..epochs {
                for (i, (x, &y)) in xs.iter().zip(ys.iter()).enumerate() {
                    clf.train_step_task(x, y, &active, Some(base_sid + i as u64));
                }
            }
            if req
                .get("consolidate")
                .and_then(|v| v.as_bool())
                .unwrap_or(true)
            {
                clf.consolidate_task(task_id);
            }
            Ok(obj(vec![
                ("ok", JsonVal::Bool(true)),
                ("total_branches", JsonVal::Num(clf.total_consolidated_branches() as f64)),
                ("params", JsonVal::Num(clf.param_count() as f64)),
            ]))
        }
        "classifier_predict_batch" => {
            let id = req.get("id").and_then(|v| v.as_u64()).ok_or("Missing id")?;
            let clf = state.classifiers.get(&id).ok_or("Unknown classifier id")?;
            let xs: Vec<Vec<f64>> = req
                .get("xs")
                .and_then(|v| v.as_arr())
                .ok_or("Missing xs")?
                .iter()
                .map(json_to_f64_vec)
                .collect::<Result<Vec<_>, _>>()?;
            let preds: Vec<JsonVal> = xs
                .iter()
                .map(|x| JsonVal::Num(clf.predict(x, &[]) as f64))
                .collect();
            Ok(obj(vec![
                ("ok", JsonVal::Bool(true)),
                ("preds", JsonVal::Arr(preds)),
            ]))
        }
        "create_perceptron" => {
            let d_in = req.get("d_in").and_then(|v| v.as_usize()).ok_or("Missing d_in")?;
            let num_classes = req.get("num_classes").and_then(|v| v.as_usize()).unwrap_or(2);
            let seed = req.get("seed").and_then(|v| v.as_u64()).unwrap_or(101);
            let lr = req.get("lr").and_then(|v| v.as_f64()).unwrap_or(0.05);
            let id = state.alloc_id();
            state
                .perceptrons
                .insert(id, PerceptronBaseline::new(d_in, num_classes, seed, lr));
            Ok(obj(vec![("ok", JsonVal::Bool(true)), ("id", JsonVal::Num(id as f64))]))
        }
        "fit_predict_perceptron" => {
            let id = req.get("id").and_then(|v| v.as_u64()).ok_or("Missing id")?;
            let p = state.perceptrons.get_mut(&id).ok_or("Unknown perceptron id")?;
            let xs: Vec<Vec<f64>> = req
                .get("xs")
                .and_then(|v| v.as_arr())
                .ok_or("Missing xs")?
                .iter()
                .map(json_to_f64_vec)
                .collect::<Result<Vec<_>, _>>()?;
            let ys: Vec<usize> = req
                .get("ys")
                .and_then(|v| v.as_arr())
                .ok_or("Missing ys")?
                .iter()
                .map(|v| v.as_usize().ok_or_else(|| "y".to_string()))
                .collect::<Result<Vec<_>, _>>()?;
            let epochs = req.get("epochs").and_then(|v| v.as_usize()).unwrap_or(100);
            let seed = req.get("seed").and_then(|v| v.as_u64()).unwrap_or(101);
            p.fit_epochs(&xs, &ys, epochs, seed);
            let test_xs: Vec<Vec<f64>> = req
                .get("test_xs")
                .and_then(|v| v.as_arr())
                .map(|a| a.iter().map(json_to_f64_vec).collect::<Result<Vec<_>, _>>())
                .transpose()?
                .unwrap_or_else(|| xs.clone());
            let preds: Vec<JsonVal> = test_xs
                .iter()
                .map(|x| JsonVal::Num(p.predict(x) as f64))
                .collect();
            Ok(obj(vec![
                ("ok", JsonVal::Bool(true)),
                ("params", JsonVal::Num(p.param_count() as f64)),
                ("preds", JsonVal::Arr(preds)),
            ]))
        }
        "create_mlp" => {
            let dims: Vec<usize> = req
                .get("dims")
                .and_then(|v| v.as_arr())
                .ok_or("Missing dims")?
                .iter()
                .map(|v| v.as_usize().ok_or_else(|| "dim".to_string()))
                .collect::<Result<Vec<_>, _>>()?;
            let seed = req.get("seed").and_then(|v| v.as_u64()).unwrap_or(101);
            let lr = req.get("lr").and_then(|v| v.as_f64()).unwrap_or(0.01);
            let wd = req.get("weight_decay").and_then(|v| v.as_f64()).unwrap_or(1e-4);
            let id = state.alloc_id();
            state
                .mlps
                .insert(id, MlpBackpropBaseline::new(&dims, seed, lr, wd));
            Ok(obj(vec![("ok", JsonVal::Bool(true)), ("id", JsonVal::Num(id as f64))]))
        }
        "fit_predict_mlp" => {
            let id = req.get("id").and_then(|v| v.as_u64()).ok_or("Missing id")?;
            let m = state.mlps.get_mut(&id).ok_or("Unknown mlp id")?;
            let xs: Vec<Vec<f64>> = req
                .get("xs")
                .and_then(|v| v.as_arr())
                .ok_or("Missing xs")?
                .iter()
                .map(json_to_f64_vec)
                .collect::<Result<Vec<_>, _>>()?;
            let ys: Vec<usize> = req
                .get("ys")
                .and_then(|v| v.as_arr())
                .ok_or("Missing ys")?
                .iter()
                .map(|v| v.as_usize().ok_or_else(|| "y".to_string()))
                .collect::<Result<Vec<_>, _>>()?;
            let epochs = req.get("epochs").and_then(|v| v.as_usize()).unwrap_or(150);
            let batch_size = req.get("batch_size").and_then(|v| v.as_usize()).unwrap_or(16);
            let seed = req.get("seed").and_then(|v| v.as_u64()).unwrap_or(101);
            m.fit_epochs(&xs, &ys, epochs, batch_size, seed);
            let test_xs: Vec<Vec<f64>> = req
                .get("test_xs")
                .and_then(|v| v.as_arr())
                .map(|a| a.iter().map(json_to_f64_vec).collect::<Result<Vec<_>, _>>())
                .transpose()?
                .unwrap_or_else(|| xs.clone());
            let preds: Vec<JsonVal> = test_xs
                .iter()
                .map(|x| JsonVal::Num(m.predict(x) as f64))
                .collect();
            Ok(obj(vec![
                ("ok", JsonVal::Bool(true)),
                ("params", JsonVal::Num(m.param_count() as f64)),
                ("preds", JsonVal::Arr(preds)),
            ]))
        }
        "shutdown" => Ok(obj(vec![
            ("ok", JsonVal::Bool(true)),
            ("bye", JsonVal::Bool(true)),
        ])),
        other => Err(format!("Unknown op '{}'", other)),
    }
}

fn run_server() {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());
    let mut state = ServerState::new();

    for line_res in stdin.lock().lines() {
        let line = match line_res {
            Ok(l) => l,
            Err(_) => break,
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let resp = match parse_json(trimmed) {
            Ok(req) => match handle_rpc(&mut state, &req) {
                Ok(v) => v,
                Err(e) => obj(vec![("ok", JsonVal::Bool(false)), ("error", JsonVal::Str(e))]),
            },
            Err(e) => obj(vec![
                ("ok", JsonVal::Bool(false)),
                ("error", JsonVal::Str(format!("JSON parse error: {}", e))),
            ]),
        };
        let should_exit = resp.get("bye").and_then(|v| v.as_bool()).unwrap_or(false);
        let _ = writeln!(out, "{}", resp.to_json_string());
        let _ = out.flush();
        if should_exit {
            break;
        }
    }
}

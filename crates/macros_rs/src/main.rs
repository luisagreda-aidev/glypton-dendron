//! CLI entrypoint for Glypton 5.1 · Pista 2 (`macros_rs`: Macros Epigenéticas / Apicales).
//!
//! Subcommands:
//!   - `info`
//!   - `train-epigenetic --seed <u64> [--rounds 5] [--dreams-per-round 500]
//!                       [--azr-candidates 240] [--target-macros 24]
//!                       [--lofo-val-worlds 160] --out <path.json>`
//!   - `fit-macros-only  --weights <base_compass.json> --seed <u64>
//!                       [--n-train-dreams 2000] [--target-macros 24]
//!                       [--lofo-val-worlds 160] --out <path.json>`
//!   - `synthesize       [--weights <path.json>] [--batch]`
//!   - `bench-autosilence --weights <path.json> [--seed 909] [--n-worlds 24]`

use std::env;
use std::fs;
use std::io::{self, BufRead, BufWriter, Read, Write};
use std::path::Path;
use std::process;

use macros_rs::dendron_compass::{
    fit_epigenetic_macros_for_compass, generate_independent_lofo_worlds, train_epigenetic_sleep,
    DendronCompass, EpigeneticSleepArtifact,
};
use macros_rs::epigenetic_macros::{EpigeneticMacroLib, MacroKind};
use macros_rs::epigenetic_search::{
    synthesize_epigenetic, EpigeneticSearchConfig, EpigeneticSearchMode,
    EpigeneticSynthesizeResult,
};
use macros_rs::evocausal_dsl::{
    CompiledWorld, Outcome, RawExample, MAX_AST_DEPTH, MAX_SLOTS, N_SCHEMAS, N_TEMPLATES,
};
use macros_rs::json_io::{parse_json, JsonVal};

fn main() {
    if let Err(e) = run_cli() {
        eprintln!("macros_rs error: {}", e);
        process::exit(1);
    }
}

fn run_cli() -> Result<(), String> {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        return Err(
            "Usage: macros_rs <info | train-epigenetic | fit-macros-only | synthesize | bench-autosilence>"
                .to_string(),
        );
    }
    match args[1].as_str() {
        "info" => cmd_info(),
        "train-epigenetic" => cmd_train_epigenetic(&args[2..]),
        "fit-macros-only" => cmd_fit_macros_only(&args[2..]),
        "synthesize" => cmd_synthesize(&args[2..]),
        "bench-autosilence" => cmd_bench_autosilence(&args[2..]),
        other => Err(format!("Unknown subcommand '{}'", other)),
    }
}

fn cmd_info() -> Result<(), String> {
    let comp = DendronCompass::new(0);
    let out = JsonVal::obj(vec![
        (
            "subsystem",
            JsonVal::Str("Glypton 5.1 · Pista 2 (macros_rs · Macros Epigenéticas)".to_string()),
        ),
        ("zero_external_crates", JsonVal::Bool(true)),
        ("zero_backprop", JsonVal::Bool(true)),
        ("zero_wt_transport", JsonVal::Bool(true)),
        ("default_methylated_gate", JsonVal::Num(0.0)),
        ("compass_params", JsonVal::Num(comp.param_count() as f64)),
        ("n_schemas", JsonVal::Num(N_SCHEMAS as f64)),
        ("n_ast_templates", JsonVal::Num(N_TEMPLATES as f64)),
        ("max_ast_depth", JsonVal::Num(MAX_AST_DEPTH as f64)),
        ("max_slots", JsonVal::Num(MAX_SLOTS as f64)),
        ("default_eps_floor", JsonVal::Num(0.25)),
    ]);
    println!("{}", out.to_json_string());
    Ok(())
}

fn artifact_summary_json(artifact: &EpigeneticSleepArtifact, out_path: Option<&str>) -> JsonVal {
    JsonVal::obj(vec![
        ("version", JsonVal::Str("dendron-epigenetic-5.1".to_string())),
        ("seed", JsonVal::Num(artifact.seed as f64)),
        ("compass_params", JsonVal::Num(artifact.compass.param_count() as f64)),
        ("zero_backprop", JsonVal::Bool(true)),
        ("zero_wt_transport", JsonVal::Bool(true)),
        ("zero_test_leakage", JsonVal::Bool(true)),
        ("sha256", JsonVal::Str(artifact.sha256.clone())),
        ("init_fb_alignment", JsonVal::Num(artifact.init_fb_alignment)),
        ("final_fb_alignment", JsonVal::Num(artifact.final_fb_alignment)),
        ("metaplastic_retention", JsonVal::Num(artifact.metaplastic_retention)),
        ("train_time_ms", JsonVal::Num(artifact.train_time_ms)),
        ("lofo_time_ms", JsonVal::Num(artifact.lofo_time_ms)),
        ("target_macros", JsonVal::Num(artifact.target_macros as f64)),
        (
            "total_macros",
            JsonVal::Num(artifact.epigenetic_macros.entries.len() as f64),
        ),
        (
            "unlocked_macros",
            JsonVal::Num(artifact.epigenetic_macros.count_unlocked() as f64),
        ),
        (
            "methylated_macros",
            JsonVal::Num(artifact.epigenetic_macros.count_methylated() as f64),
        ),
        (
            "lofo_val_worlds",
            JsonVal::Num(artifact.epigenetic_macros.lofo_val_worlds as f64),
        ),
        (
            "lofo_base_solve_rate",
            JsonVal::Num(artifact.epigenetic_macros.lofo_base_solve_rate),
        ),
        (
            "lofo_final_solve_rate",
            JsonVal::Num(artifact.epigenetic_macros.lofo_final_solve_rate),
        ),
        (
            "lofo_base_mean_rank",
            JsonVal::Num(artifact.epigenetic_macros.lofo_base_mean_rank),
        ),
        (
            "lofo_final_mean_rank",
            JsonVal::Num(artifact.epigenetic_macros.lofo_final_mean_rank),
        ),
        (
            "rounds_telemetry",
            JsonVal::Arr(artifact.rounds_telemetry.iter().map(|r| r.to_json()).collect()),
        ),
        (
            "out_path",
            match out_path {
                Some(p) => JsonVal::Str(p.to_string()),
                None => JsonVal::Null,
            },
        ),
    ])
}

fn write_artifact(pstr: &str, artifact: &EpigeneticSleepArtifact) -> Result<(), String> {
    let p = Path::new(pstr);
    if let Some(parent) = p.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| format!("Failed creating dir: {}", e))?;
        }
    }
    fs::write(p, artifact.to_json().to_json_string())
        .map_err(|e| format!("Failed writing '{}': {}", pstr, e))
}

fn cmd_train_epigenetic(args: &[String]) -> Result<(), String> {
    let mut seed: u64 = 101;
    let mut rounds: usize = 5;
    let mut dreams_per_round: usize = 500;
    let mut azr_candidates: usize = 240;
    let mut target_macros: usize = 24;
    let mut lofo_val_worlds: usize = 160;
    let mut out_path: Option<String> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--seed" => {
                i += 1;
                seed = args.get(i).ok_or("--seed needs value")?.parse().map_err(|_| "Invalid --seed")?;
            }
            "--rounds" => {
                i += 1;
                rounds = args.get(i).ok_or("--rounds needs value")?.parse().map_err(|_| "Invalid --rounds")?;
            }
            "--dreams-per-round" => {
                i += 1;
                dreams_per_round = args
                    .get(i)
                    .ok_or("--dreams-per-round needs value")?
                    .parse()
                    .map_err(|_| "Invalid --dreams-per-round")?;
            }
            "--azr-candidates" => {
                i += 1;
                azr_candidates = args
                    .get(i)
                    .ok_or("--azr-candidates needs value")?
                    .parse()
                    .map_err(|_| "Invalid --azr-candidates")?;
            }
            "--target-macros" => {
                i += 1;
                target_macros = args
                    .get(i)
                    .ok_or("--target-macros needs value")?
                    .parse()
                    .map_err(|_| "Invalid --target-macros")?;
            }
            "--lofo-val-worlds" => {
                i += 1;
                lofo_val_worlds = args
                    .get(i)
                    .ok_or("--lofo-val-worlds needs value")?
                    .parse()
                    .map_err(|_| "Invalid --lofo-val-worlds")?;
            }
            "--out" => {
                i += 1;
                out_path = Some(args.get(i).ok_or("--out needs value")?.clone());
            }
            flag => return Err(format!("Unknown train-epigenetic flag '{}'", flag)),
        }
        i += 1;
    }

    let artifact = train_epigenetic_sleep(
        seed,
        rounds,
        dreams_per_round,
        azr_candidates,
        target_macros,
        lofo_val_worlds,
    );
    if let Some(ref pstr) = out_path {
        write_artifact(pstr, &artifact)?;
    }
    println!(
        "{}",
        artifact_summary_json(&artifact, out_path.as_deref()).to_json_string()
    );
    Ok(())
}

fn cmd_fit_macros_only(args: &[String]) -> Result<(), String> {
    let mut weights_path: Option<String> = None;
    let mut seed: u64 = 101;
    let mut n_train_dreams: usize = 2000;
    let mut target_macros: usize = 24;
    let mut lofo_val_worlds: usize = 160;
    let mut out_path: Option<String> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--weights" => {
                i += 1;
                weights_path = Some(args.get(i).ok_or("--weights needs value")?.clone());
            }
            "--seed" => {
                i += 1;
                seed = args.get(i).ok_or("--seed needs value")?.parse().map_err(|_| "Invalid --seed")?;
            }
            "--n-train-dreams" => {
                i += 1;
                n_train_dreams = args
                    .get(i)
                    .ok_or("--n-train-dreams needs value")?
                    .parse()
                    .map_err(|_| "Invalid --n-train-dreams")?;
            }
            "--target-macros" => {
                i += 1;
                target_macros = args
                    .get(i)
                    .ok_or("--target-macros needs value")?
                    .parse()
                    .map_err(|_| "Invalid --target-macros")?;
            }
            "--lofo-val-worlds" => {
                i += 1;
                lofo_val_worlds = args
                    .get(i)
                    .ok_or("--lofo-val-worlds needs value")?
                    .parse()
                    .map_err(|_| "Invalid --lofo-val-worlds")?;
            }
            "--out" => {
                i += 1;
                out_path = Some(args.get(i).ok_or("--out needs value")?.clone());
            }
            flag => return Err(format!("Unknown fit-macros-only flag '{}'", flag)),
        }
        i += 1;
    }

    let wp = weights_path.ok_or("fit-macros-only requires --weights <path.json>")?;
    let raw = fs::read_to_string(&wp).map_err(|e| format!("Failed reading '{}': {}", wp, e))?;
    let jv = parse_json(&raw)?;
    let compass = DendronCompass::from_json(
        jv.get("compass").ok_or("Base weights missing 'compass'")?,
    )?;

    let mut artifact = fit_epigenetic_macros_for_compass(
        compass,
        seed,
        n_train_dreams,
        target_macros,
        lofo_val_worlds,
    );
    if let Some(v) = jv.get("init_fb_alignment").and_then(|x| x.as_f64()) {
        artifact.init_fb_alignment = v;
    }
    if let Some(v) = jv.get("final_fb_alignment").and_then(|x| x.as_f64()) {
        artifact.final_fb_alignment = v;
    }
    if let Some(v) = jv.get("metaplastic_retention").and_then(|x| x.as_f64()) {
        artifact.metaplastic_retention = v;
    }
    if let Some(ref pstr) = out_path {
        write_artifact(pstr, &artifact)?;
    }
    println!(
        "{}",
        artifact_summary_json(&artifact, out_path.as_deref()).to_json_string()
    );
    Ok(())
}

fn json_to_string_lossless(v: &JsonVal) -> String {
    match v {
        JsonVal::Null => String::new(),
        JsonVal::Str(s) => s.clone(),
        JsonVal::Bool(b) => if *b { "1" } else { "0" }.to_string(),
        JsonVal::Num(n) => {
            if n.fract() == 0.0 {
                (*n as i64).to_string()
            } else {
                n.to_string()
            }
        }
        other => other.to_json_string(),
    }
}

fn parse_examples(arr: &[JsonVal], expect_y: bool) -> Result<Vec<RawExample>, String> {
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let trace_arr = item.get("trace").and_then(|x| x.as_arr()).ok_or("Missing 'trace'")?;
        let mut trace = Vec::with_capacity(trace_arr.len());
        for ev in trace_arr {
            let ev_a = ev.as_arr().ok_or("Trace event not array")?;
            if ev_a.len() < 3 {
                return Err("Trace event < 3".to_string());
            }
            trace.push((
                json_to_string_lossless(&ev_a[0]),
                json_to_string_lossless(&ev_a[1]),
                json_to_string_lossless(&ev_a[2]),
            ));
        }
        let q_arr = item.get("query").and_then(|x| x.as_arr()).ok_or("Missing 'query'")?;
        if q_arr.len() < 3 {
            return Err("Query < 3".to_string());
        }
        let query = (
            json_to_string_lossless(&q_arr[0]),
            json_to_string_lossless(&q_arr[1]),
            json_to_string_lossless(&q_arr[2]),
        );
        let y = if let Some(yv) = item.get("y") {
            Some(Outcome::from_json(yv))
        } else if expect_y {
            return Err("Missing 'y'".to_string());
        } else {
            None
        };
        out.push(RawExample { trace, query, y });
    }
    Ok(out)
}

fn result_to_json(res: &EpigeneticSynthesizeResult) -> JsonVal {
    JsonVal::obj(vec![
        ("world_id", JsonVal::Str(res.world_id.clone())),
        (
            "predictions",
            JsonVal::Arr(res.predictions.iter().map(|p| p.to_json()).collect()),
        ),
        ("primary_program", JsonVal::Str(res.primary_program.clone())),
        ("ast_depth", JsonVal::Num(res.ast_depth as f64)),
        ("n_slots", JsonVal::Num(res.n_slots as f64)),
        ("used_macro", JsonVal::Bool(res.used_macro)),
        ("used_idiom_macro", JsonVal::Bool(res.used_idiom_macro)),
        ("active_macros_count", JsonVal::Num(res.active_macros_count as f64)),
        ("silenced_macros_count", JsonVal::Num(res.silenced_macros_count as f64)),
        ("total_macros_count", JsonVal::Num(res.total_macros_count as f64)),
        ("epigenetic_gate_max", JsonVal::Num(res.epigenetic_gate_max as f64)),
        (
            "macro_ids_fired",
            JsonVal::Arr(
                res.macro_ids_fired
                    .iter()
                    .map(|s| JsonVal::Str(s.clone()))
                    .collect(),
            ),
        ),
        ("n_rivals", JsonVal::Num(res.n_rivals as f64)),
        ("train_err", JsonVal::Num(res.train_err as f64)),
        ("val_err", JsonVal::Num(res.val_err as f64)),
        (
            "first_solution_rank",
            match res.first_solution_rank {
                Some(r) => JsonVal::Num(r as f64),
                None => JsonVal::Null,
            },
        ),
        ("expansions_used", JsonVal::Num(res.expansions_used as f64)),
        ("guided_expansions", JsonVal::Num(res.guided_expansions as f64)),
        ("cold_expansions", JsonVal::Num(res.cold_expansions as f64)),
        ("cpu_ms", JsonVal::Num((res.cpu_ms * 1000.0).round() / 1000.0)),
        ("abstained_count", JsonVal::Num(res.abstained_count as f64)),
    ])
}

fn process_world_line(
    line: &str,
    compass: Option<&DendronCompass>,
    macros: &EpigeneticMacroLib,
) -> Result<JsonVal, String> {
    let root = parse_json(line)?;
    let world_id = root
        .get("world_id")
        .and_then(|x| x.as_str())
        .unwrap_or("world")
        .to_string();
    let raw_ops: Vec<String> = match root.get("ops").and_then(|x| x.as_arr()) {
        Some(arr) => arr.iter().map(json_to_string_lossless).collect(),
        None => Vec::new(),
    };
    let raw_train = match root.get("train").and_then(|x| x.as_arr()) {
        Some(arr) => parse_examples(arr, true)?,
        None => Vec::new(),
    };
    let raw_val = match root.get("val").and_then(|x| x.as_arr()) {
        Some(arr) => parse_examples(arr, true)?,
        None => Vec::new(),
    };
    let raw_test = match root.get("test").and_then(|x| x.as_arr()) {
        Some(arr) => parse_examples(arr, false)?,
        None => Vec::new(),
    };
    let budget = root.get("budget").and_then(|x| x.as_usize()).unwrap_or(240);
    let eps_floor = root.get("eps_floor").and_then(|x| x.as_f64()).unwrap_or(0.25);
    let mode_str = root
        .get("mode")
        .and_then(|x| x.as_str())
        .unwrap_or("epigenetic");
    let use_macros = root
        .get("use_macros")
        .and_then(|x| x.as_bool())
        .unwrap_or(true);
    let mode = if !use_macros && mode_str == "epigenetic" {
        EpigeneticSearchMode::EpigeneticNoMacros
    } else {
        EpigeneticSearchMode::from_str(mode_str)?
    };
    let noisy = root.get("noisy").and_then(|x| x.as_bool()).unwrap_or(false);

    let cfg = EpigeneticSearchConfig {
        budget,
        eps_floor,
        mode,
        noisy,
    };
    let compiled = CompiledWorld::compile(world_id, &raw_ops, &raw_train, &raw_val, &raw_test);
    let scores_opt = if mode.uses_compass() {
        compass.map(|c| c.score_world(&compiled))
    } else {
        None
    };
    let res = synthesize_epigenetic(&compiled, scores_opt.as_ref(), macros, &cfg, None);
    Ok(result_to_json(&res))
}

fn cmd_synthesize(args: &[String]) -> Result<(), String> {
    let mut weights_path: Option<String> = None;
    let mut batch_mode = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--weights" => {
                i += 1;
                weights_path = Some(args.get(i).ok_or("--weights needs value")?.clone());
            }
            "--batch" => {
                batch_mode = true;
            }
            flag => return Err(format!("Unknown synthesize flag '{}'", flag)),
        }
        i += 1;
    }

    let (compass_opt, macros) = if let Some(ref wp) = weights_path {
        let raw = fs::read_to_string(wp).map_err(|e| format!("Failed reading '{}': {}", wp, e))?;
        let jv = parse_json(&raw)?;
        let art = EpigeneticSleepArtifact::from_json(&jv)?;
        (Some(art.compass), art.epigenetic_macros)
    } else {
        (None, EpigeneticMacroLib::new())
    };

    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());

    if batch_mode {
        for line_res in stdin.lock().lines() {
            let line = line_res.map_err(|e| format!("stdin read error: {}", e))?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let res_json = process_world_line(trimmed, compass_opt.as_ref(), &macros)?;
            writeln!(out, "{}", res_json.to_json_string())
                .map_err(|e| format!("stdout write error: {}", e))?;
        }
    } else {
        let mut buf = String::new();
        stdin
            .lock()
            .read_to_string(&mut buf)
            .map_err(|e| format!("stdin error: {}", e))?;
        let trimmed = buf.trim();
        if trimmed.is_empty() {
            return Err("Empty JSON payload".to_string());
        }
        let res_json = process_world_line(trimmed, compass_opt.as_ref(), &macros)?;
        writeln!(out, "{}", res_json.to_json_string())
            .map_err(|e| format!("stdout write error: {}", e))?;
    }
    out.flush().map_err(|e| format!("flush error: {}", e))?;
    Ok(())
}

/// Controlled dynamic auto-silencing benchmark on independent synthetic worlds:
/// injects a mis-targeted decoy macro with forcibly lowered promoter thresholds into an active
/// niche and verifies that dynamic negative methylation drives its gate to `0.0` (`self_silenced=true`)
/// within a few worlds, restoring exact primitive behavior.
fn cmd_bench_autosilence(args: &[String]) -> Result<(), String> {
    let mut weights_path: Option<String> = None;
    let mut seed: u64 = 909;
    let mut n_worlds: usize = 24;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--weights" => {
                i += 1;
                weights_path = Some(args.get(i).ok_or("--weights needs value")?.clone());
            }
            "--seed" => {
                i += 1;
                seed = args.get(i).ok_or("--seed needs value")?.parse().map_err(|_| "Invalid --seed")?;
            }
            "--n-worlds" => {
                i += 1;
                n_worlds = args
                    .get(i)
                    .ok_or("--n-worlds needs value")?
                    .parse()
                    .map_err(|_| "Invalid --n-worlds")?;
            }
            flag => return Err(format!("Unknown bench-autosilence flag '{}'", flag)),
        }
        i += 1;
    }

    let wp = weights_path.ok_or("bench-autosilence requires --weights <path.json>")?;
    let raw = fs::read_to_string(&wp).map_err(|e| format!("Failed reading '{}': {}", wp, e))?;
    let jv = parse_json(&raw)?;
    let art = EpigeneticSleepArtifact::from_json(&jv)?;
    let mut lib = art.epigenetic_macros.clone();

    // Pick a methylated (LOFO-rejected) macro in a common schema (prefer S2_INT_INT_KEY = 3)
    // and forcibly unlock it with permissive promoter thresholds to simulate an adversarial niche shift.
    let decoy_idx = lib
        .entries
        .iter()
        .position(|e| {
            !e.lofo_verified
                && matches!(e.kind, MacroKind::SingleOp { schema_idx: 3, .. })
        })
        .or_else(|| {
            lib.entries
                .iter()
                .position(|e| !e.lofo_verified && matches!(e.kind, MacroKind::SingleOp { .. }))
        })
        .or_else(|| lib.entries.iter().position(|e| !e.lofo_verified))
        .unwrap_or(0);

    if lib.entries.is_empty() {
        return Err("Empty macro library in artifact".to_string());
    }
    lib.entries[decoy_idx].lofo_verified = true;
    lib.entries[decoy_idx].lofo_utility = 0.25;
    lib.entries[decoy_idx].self_silenced = false;
    lib.entries[decoy_idx].negative_methylation = 0.0;
    lib.entries[decoy_idx].promoter.tau_world = 0.05;
    lib.entries[decoy_idx].promoter.tau_op = 0.05;
    lib.entries[decoy_idx].promoter.tau_basal_schema = 0.0;
    lib.entries[decoy_idx].promoter.tau_basal_op = 0.0;
    let decoy_id = lib.entries[decoy_idx].macro_id.clone();

    let worlds = generate_independent_lofo_worlds(seed, n_worlds);
    let cfg_epi = EpigeneticSearchConfig {
        budget: 90,
        eps_floor: 0.25,
        mode: EpigeneticSearchMode::Epigenetic,
        noisy: false,
    };
    let cfg_base = EpigeneticSearchConfig {
        budget: 90,
        eps_floor: 0.25,
        mode: EpigeneticSearchMode::EpigeneticNoMacros,
        noisy: false,
    };

    let mut mask_only_decoy = vec![false; lib.entries.len()];
    mask_only_decoy[decoy_idx] = true;

    let mut trace: Vec<JsonVal> = Vec::new();
    let mut silenced_at_step: Option<usize> = None;
    let mut fires_after_silence = 0usize;

    for (step, dw) in worlds.iter().enumerate() {
        let sc = art.compass.score_features(dw.world_ctx, &dw.phi_ops);
        let gates = lib.evaluate_world_gates(
            &dw.world_ctx,
            &dw.phi_ops,
            &sc,
            Some(&mask_only_decoy),
            false,
        );
        let fired = !gates.is_all_methylated();
        if silenced_at_step.is_some() && fired {
            fires_after_silence += 1;
        }
        let res_epi = synthesize_epigenetic(
            &dw.world,
            Some(&sc),
            &lib,
            &cfg_epi,
            Some(&mask_only_decoy),
        );
        let res_base = synthesize_epigenetic(&dw.world, Some(&sc), &lib, &cfg_base, None);

        if fired {
            let ok_e = res_epi.n_rivals > 0 && res_epi.train_err == 0 && res_epi.val_err == 0;
            let ok_b = res_base.n_rivals > 0 && res_base.train_err == 0 && res_base.val_err == 0;
            let rk_e = res_epi.first_solution_rank.unwrap_or(91);
            let rk_b = res_base.first_solution_rank.unwrap_or(91);
            let outperformed = (ok_e && !ok_b) || (ok_e && ok_b && rk_e < rk_b);
            let preserved_div = res_epi.n_rivals >= res_base.n_rivals;
            lib.entries[decoy_idx].record_niche_outcome(outperformed, preserved_div);
            if lib.entries[decoy_idx].self_silenced && silenced_at_step.is_none() {
                silenced_at_step = Some(step + 1);
            }
        }
        trace.push(JsonVal::obj(vec![
            ("step", JsonVal::Num((step + 1) as f64)),
            ("fired", JsonVal::Bool(fired)),
            ("gate_max", JsonVal::Num(gates.max_gate as f64)),
            (
                "negative_methylation",
                JsonVal::Num(lib.entries[decoy_idx].negative_methylation as f64),
            ),
            (
                "self_silenced",
                JsonVal::Bool(lib.entries[decoy_idx].self_silenced),
            ),
            (
                "matches_primitives_exact",
                JsonVal::Bool(res_epi.primary_program == res_base.primary_program && res_epi.expansions_used == res_base.expansions_used),
            ),
        ]));
    }

    let out = JsonVal::obj(vec![
        ("decoy_macro_id", JsonVal::Str(decoy_id)),
        ("n_worlds", JsonVal::Num(worlds.len() as f64)),
        (
            "silenced_at_step",
            match silenced_at_step {
                Some(s) => JsonVal::Num(s as f64),
                None => JsonVal::Null,
            },
        ),
        ("final_self_silenced", JsonVal::Bool(lib.entries[decoy_idx].self_silenced)),
        (
            "final_negative_methylation",
            JsonVal::Num(lib.entries[decoy_idx].negative_methylation as f64),
        ),
        ("fires_after_silence", JsonVal::Num(fires_after_silence as f64)),
        ("trace", JsonVal::Arr(trace)),
    ]);
    println!("{}", out.to_json_string());
    Ok(())
}

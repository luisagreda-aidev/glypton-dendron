//! CLI entrypoint for Glypton 5.0 · Sub-sistema 2 (`dendron_deep_rs`).
//!
//! Subcommands:
//!   - `info`
//!   - `bench-depth [--task hier_parity|deep_chain] [--variant all|...] [--depths 4,8,12,16]
//!                  [--width 40] [--epochs 50] [--batch-size 16] [--n-train 640] [--n-test 320]
//!                  [--seeds 101,202,303,404,505]`
//!   - `bench-continual [--variant all|...] [--depths 4,8,12,16] [--width 40]
//!                      [--epochs-per-task 35] [--batch-size 16] [--n-train 360] [--n-test 180]
//!                      [--seeds 101,202,303,404,505]`
//!   - `train-compass --seed <u64> --rounds <usize> --dreams-per-round <usize> --azr-candidates <usize> --out <path.json>`
//!   - `synthesize [--weights <path.json>] [--batch]`

use std::env;
use std::fs;
use std::io::{self, BufRead, BufWriter, Read, Write};
use std::path::Path;
use std::process;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use dendron_deep_rs::backprop::{ContinualMetrics, ResNetBackprop, TrainMetrics};
use dendron_deep_rs::burstprop::BurstpropDendron;
use dendron_deep_rs::dendron_compass::{
    train_dendron_sleep, DendronCompass, DendronSleepArtifact,
};
use dendron_deep_rs::evocausal_dsl::{
    CompiledWorld, MacroLib, Outcome, RawExample, MAX_AST_DEPTH, MAX_SLOTS, N_SCHEMAS, N_TEMPLATES,
};
use dendron_deep_rs::evocausal_search::{
    synthesize_with_scores, SearchConfig, SearchMode, SynthesizeResult,
};
use dendron_deep_rs::hybrid::HybridDendron;
use dendron_deep_rs::json_io::{parse_json, JsonVal};
use dendron_deep_rs::mupc::{MuPcDendron, PcnClassic};
use dendron_deep_rs::tasks::{
    linear_baseline_accuracy, make_continual_deep_stream, make_deep_chain_dataset,
    make_hier_parity_dataset,
};

fn main() {
    if let Err(e) = run_cli() {
        eprintln!("dendron_deep_rs error: {}", e);
        process::exit(1);
    }
}

fn run_cli() -> Result<(), String> {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        return Err(
            "Usage: dendron_deep_rs <info | bench-depth | bench-continual | train-compass | synthesize>"
                .to_string(),
        );
    }
    match args[1].as_str() {
        "info" => cmd_info(),
        "bench-depth" => cmd_bench_depth(&args[2..]),
        "bench-continual" => cmd_bench_continual(&args[2..]),
        "train-compass" => cmd_train_compass(&args[2..]),
        "synthesize" => cmd_synthesize(&args[2..]),
        other => Err(format!("Unknown subcommand '{}'", other)),
    }
}

fn cmd_info() -> Result<(), String> {
    let comp = DendronCompass::new(0);
    let out = JsonVal::obj(vec![
        ("subsystem", JsonVal::Str("Glypton 5.0 · Sub-sistema 2 (dendron-deep)".to_string())),
        ("zero_external_crates", JsonVal::Bool(true)),
        (
            "wall2_variants",
            JsonVal::Arr(vec![
                JsonVal::Str("pcn_classic".to_string()),
                JsonVal::Str("mupc_dendron".to_string()),
                JsonVal::Str("burstprop_dendron".to_string()),
                JsonVal::Str("hybrid_dendron".to_string()),
                JsonVal::Str("resnet_backprop".to_string()),
            ]),
        ),
        ("supported_depths", JsonVal::Arr(vec![JsonVal::Num(4.0), JsonVal::Num(8.0), JsonVal::Num(12.0), JsonVal::Num(16.0)])),
        ("dendron_compass_params", JsonVal::Num(comp.param_count() as f64)),
        ("dendron_compass_zero_backprop", JsonVal::Bool(true)),
        ("dendron_compass_zero_wt_transport", JsonVal::Bool(true)),
        ("n_schemas", JsonVal::Num(N_SCHEMAS as f64)),
        ("n_ast_templates", JsonVal::Num(N_TEMPLATES as f64)),
        ("max_ast_depth", JsonVal::Num(MAX_AST_DEPTH as f64)),
        ("max_slots", JsonVal::Num(MAX_SLOTS as f64)),
        ("default_eps_floor", JsonVal::Num(0.25)),
    ]);
    println!("{}", out.to_json_string());
    Ok(())
}

fn parse_csv_usize(s: &str) -> Result<Vec<usize>, String> {
    s.split(',')
        .filter(|x| !x.trim().is_empty())
        .map(|x| x.trim().parse::<usize>().map_err(|_| format!("Invalid usize '{}'", x)))
        .collect()
}

fn parse_csv_u64(s: &str) -> Result<Vec<u64>, String> {
    s.split(',')
        .filter(|x| !x.trim().is_empty())
        .map(|x| x.trim().parse::<u64>().map_err(|_| format!("Invalid u64 '{}'", x)))
        .collect()
}

fn parse_variants(s: &str) -> Result<Vec<String>, String> {
    if s == "all" {
        return Ok(vec![
            "pcn_classic".to_string(),
            "mupc_dendron".to_string(),
            "burstprop_dendron".to_string(),
            "hybrid_dendron".to_string(),
            "resnet_backprop".to_string(),
        ]);
    }
    let out: Vec<String> = s
        .split(',')
        .map(|x| x.trim().to_string())
        .filter(|x| !x.is_empty())
        .collect();
    for v in &out {
        match v.as_str() {
            "pcn_classic" | "mupc_dendron" | "burstprop_dendron" | "hybrid_dendron" | "resnet_backprop" => {}
            other => return Err(format!("Unknown variant '{}'", other)),
        }
    }
    Ok(out)
}

fn train_metrics_to_json(m: &TrainMetrics) -> JsonVal {
    JsonVal::obj(vec![
        ("variant", JsonVal::Str(m.variant.clone())),
        ("depth", JsonVal::Num(m.depth as f64)),
        ("width", JsonVal::Num(m.width as f64)),
        ("seed", JsonVal::Num(m.seed as f64)),
        ("train_acc", JsonVal::Num(m.train_acc)),
        ("test_acc", JsonVal::Num(m.test_acc)),
        ("compressed_test_acc", JsonVal::Num(m.compressed_test_acc)),
        ("effective_depth", JsonVal::Num(m.effective_depth)),
        (
            "layer_err_var",
            JsonVal::Arr(m.layer_err_var.iter().map(|&v| JsonVal::Num(v)).collect()),
        ),
        ("evpe_ratio_l1_to_l_end", JsonVal::Num(m.evpe_ratio_l1_to_l_end)),
        ("evpe_log10_spread", JsonVal::Num(m.evpe_log10_spread)),
        ("init_fb_alignment", JsonVal::Num(m.init_fb_alignment)),
        ("final_fb_alignment", JsonVal::Num(m.final_fb_alignment)),
        ("train_time_ms", JsonVal::Num(m.train_time_ms)),
        ("infer_time_ms", JsonVal::Num(m.infer_time_ms)),
        ("estitch_active_frac", JsonVal::Num(m.estitch_active_frac)),
    ])
}

fn continual_metrics_to_json(m: &ContinualMetrics) -> JsonVal {
    JsonVal::obj(vec![
        ("variant", JsonVal::Str(m.variant.clone())),
        ("depth", JsonVal::Num(m.depth as f64)),
        ("seed", JsonVal::Num(m.seed as f64)),
        (
            "peak_accs",
            JsonVal::Arr(m.peak_accs.iter().map(|&v| JsonVal::Num(v)).collect()),
        ),
        (
            "final_accs",
            JsonVal::Arr(m.final_accs.iter().map(|&v| JsonVal::Num(v)).collect()),
        ),
        ("mean_final_acc", JsonVal::Num(m.mean_final_acc)),
        ("retention_ratio", JsonVal::Num(m.retention_ratio)),
        ("backward_transfer", JsonVal::Num(m.backward_transfer)),
        ("train_time_ms", JsonVal::Num(m.train_time_ms)),
    ])
}

fn cmd_bench_depth(args: &[String]) -> Result<(), String> {
    let mut task = "hier_parity".to_string();
    let mut variants = parse_variants("all")?;
    let mut depths = vec![4usize, 8, 12, 16];
    let mut width = 40usize;
    let mut epochs = 50usize;
    let mut batch_size = 16usize;
    let mut n_train = 640usize;
    let mut n_test = 320usize;
    let mut seeds = vec![101u64, 202, 303, 404, 505];

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--task" => {
                i += 1;
                task = args.get(i).ok_or("--task needs value")?.clone();
            }
            "--variant" => {
                i += 1;
                variants = parse_variants(args.get(i).ok_or("--variant needs value")?)?;
            }
            "--depths" => {
                i += 1;
                depths = parse_csv_usize(args.get(i).ok_or("--depths needs value")?)?;
            }
            "--width" => {
                i += 1;
                width = args.get(i).ok_or("--width needs value")?.parse().map_err(|_| "Invalid --width")?;
            }
            "--epochs" => {
                i += 1;
                epochs = args.get(i).ok_or("--epochs needs value")?.parse().map_err(|_| "Invalid --epochs")?;
            }
            "--batch-size" => {
                i += 1;
                batch_size = args.get(i).ok_or("--batch-size needs value")?.parse().map_err(|_| "Invalid --batch-size")?;
            }
            "--n-train" => {
                i += 1;
                n_train = args.get(i).ok_or("--n-train needs value")?.parse().map_err(|_| "Invalid --n-train")?;
            }
            "--n-test" => {
                i += 1;
                n_test = args.get(i).ok_or("--n-test needs value")?.parse().map_err(|_| "Invalid --n-test")?;
            }
            "--seeds" => {
                i += 1;
                seeds = parse_csv_u64(args.get(i).ok_or("--seeds needs value")?)?;
            }
            other => return Err(format!("Unknown flag '{}'", other)),
        }
        i += 1;
    }

    if !matches!(task.as_str(), "hier_parity" | "deep_chain") {
        return Err(format!("Unknown task '{}'", task));
    }
    let task_ref = &task;
    let depths_ref = &depths;
    let variants_ref = &variants;

    // Pre-generate deterministic per-seed datasets & linear baselines once, then run all
    // (seed, depth, variant) jobs across available CPU cores with deterministic ordering!
    let datasets: Vec<(u64, dendron_deep_rs::tasks::Dataset, f64)> = seeds
        .iter()
        .map(|&seed| {
            let ds = match task_ref.as_str() {
                "hier_parity" => make_hier_parity_dataset(seed, n_train, n_test),
                "deep_chain" => make_deep_chain_dataset(seed, n_train, n_test),
                _ => unreachable!(),
            };
            let lin = linear_baseline_accuracy(&ds, seed);
            (seed, ds, lin)
        })
        .collect();

    let mut jobs: Vec<(usize, usize, usize)> = Vec::new();
    for (si, _) in seeds.iter().enumerate() {
        for (di, _) in depths_ref.iter().enumerate() {
            for (vi, _) in variants_ref.iter().enumerate() {
                jobs.push((si, di, vi));
            }
        }
    }
    let n_jobs = jobs.len();
    let results_buf: Mutex<Vec<Option<JsonVal>>> = Mutex::new(vec![None; n_jobs]);
    let next_job = AtomicUsize::new(0);
    let n_workers = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(4)
        .min(n_jobs.max(1));

    let ds_ref = &datasets;
    let jobs_ref = &jobs;
    let res_ref = &results_buf;
    let cursor_ref = &next_job;

    std::thread::scope(|s| {
        for _ in 0..n_workers {
            s.spawn(move || loop {
                let idx = cursor_ref.fetch_add(1, Ordering::Relaxed);
                if idx >= n_jobs {
                    break;
                }
                let (si, di, vi) = jobs_ref[idx];
                let (seed, ref ds, _) = ds_ref[si];
                let depth = depths_ref[di];
                let variant = &variants_ref[vi];
                let m = match variant.as_str() {
                    "pcn_classic" => {
                        let mut net = PcnClassic::new(depth, width, seed);
                        net.train_dataset(ds, epochs, batch_size, 0.008, seed)
                    }
                    "mupc_dendron" => {
                        let mut net = MuPcDendron::new(depth, width, seed);
                        net.train_dataset(ds, epochs, batch_size, 0.008, seed)
                    }
                    "burstprop_dendron" => {
                        let mut net = BurstpropDendron::new(depth, width, seed);
                        net.train_dataset(ds, epochs, batch_size, 0.008, seed)
                    }
                    "hybrid_dendron" => {
                        let mut net = HybridDendron::new(depth, width, seed);
                        net.train_dataset(ds, epochs, batch_size, 0.008, seed)
                    }
                    "resnet_backprop" => {
                        let mut net = ResNetBackprop::new(depth, width, seed);
                        net.train_dataset(ds, epochs, batch_size, 0.006, seed)
                    }
                    _ => unreachable!(),
                };
                res_ref.lock().unwrap()[idx] = Some(train_metrics_to_json(&m));
            });
        }
    });

    let runs_json: Vec<JsonVal> = results_buf
        .into_inner()
        .unwrap()
        .into_iter()
        .map(|o| o.unwrap())
        .collect();
    let mean_lin = datasets.iter().map(|(_, _, l)| *l).sum::<f64>() / datasets.len().max(1) as f64;
    let out = JsonVal::obj(vec![
        ("task", JsonVal::Str(task)),
        ("width", JsonVal::Num(width as f64)),
        ("epochs", JsonVal::Num(epochs as f64)),
        ("batch_size", JsonVal::Num(batch_size as f64)),
        ("n_train", JsonVal::Num(n_train as f64)),
        ("n_test", JsonVal::Num(n_test as f64)),
        ("linear_baseline_acc", JsonVal::Num(mean_lin)),
        ("runs", JsonVal::Arr(runs_json)),
    ]);
    println!("{}", out.to_json_string());
    Ok(())
}

fn cmd_bench_continual(args: &[String]) -> Result<(), String> {
    let mut variants = parse_variants("all")?;
    let mut depths = vec![4usize, 8, 12, 16];
    let mut width = 40usize;
    let mut epochs_per_task = 35usize;
    let mut batch_size = 16usize;
    let mut n_train = 360usize;
    let mut n_test = 180usize;
    let mut seeds = vec![101u64, 202, 303, 404, 505];

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--variant" => {
                i += 1;
                variants = parse_variants(args.get(i).ok_or("--variant needs value")?)?;
            }
            "--depths" => {
                i += 1;
                depths = parse_csv_usize(args.get(i).ok_or("--depths needs value")?)?;
            }
            "--width" => {
                i += 1;
                width = args.get(i).ok_or("--width needs value")?.parse().map_err(|_| "Invalid --width")?;
            }
            "--epochs-per-task" => {
                i += 1;
                epochs_per_task = args
                    .get(i)
                    .ok_or("--epochs-per-task needs value")?
                    .parse()
                    .map_err(|_| "Invalid --epochs-per-task")?;
            }
            "--batch-size" => {
                i += 1;
                batch_size = args.get(i).ok_or("--batch-size needs value")?.parse().map_err(|_| "Invalid --batch-size")?;
            }
            "--n-train" => {
                i += 1;
                n_train = args.get(i).ok_or("--n-train needs value")?.parse().map_err(|_| "Invalid --n-train")?;
            }
            "--n-test" => {
                i += 1;
                n_test = args.get(i).ok_or("--n-test needs value")?.parse().map_err(|_| "Invalid --n-test")?;
            }
            "--seeds" => {
                i += 1;
                seeds = parse_csv_u64(args.get(i).ok_or("--seeds needs value")?)?;
            }
            other => return Err(format!("Unknown flag '{}'", other)),
        }
        i += 1;
    }

    let depths_ref = &depths;
    let variants_ref = &variants;
    let task_streams: Vec<(u64, Vec<dendron_deep_rs::tasks::Dataset>)> = seeds
        .iter()
        .map(|&seed| (seed, make_continual_deep_stream(seed, n_train, n_test)))
        .collect();
    let mut jobs: Vec<(usize, usize, usize)> = Vec::new();
    for (si, _) in seeds.iter().enumerate() {
        for (di, _) in depths_ref.iter().enumerate() {
            for (vi, _) in variants_ref.iter().enumerate() {
                jobs.push((si, di, vi));
            }
        }
    }
    let n_jobs = jobs.len();
    let results_buf: Mutex<Vec<Option<JsonVal>>> = Mutex::new(vec![None; n_jobs]);
    let next_job = AtomicUsize::new(0);
    let n_workers = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(4)
        .min(n_jobs.max(1));

    let ts_ref = &task_streams;
    let jobs_ref = &jobs;
    let res_ref = &results_buf;
    let cursor_ref = &next_job;

    std::thread::scope(|s| {
        for _ in 0..n_workers {
            s.spawn(move || loop {
                let idx = cursor_ref.fetch_add(1, Ordering::Relaxed);
                if idx >= n_jobs {
                    break;
                }
                let (si, di, vi) = jobs_ref[idx];
                let (seed, ref tasks) = ts_ref[si];
                let depth = depths_ref[di];
                let variant = &variants_ref[vi];
                let cm = match variant.as_str() {
                    "pcn_classic" => {
                        let mut net = PcnClassic::new(depth, width, seed);
                        net.train_continual(tasks, epochs_per_task, batch_size, 0.008, seed)
                    }
                    "mupc_dendron" => {
                        let mut net = MuPcDendron::new(depth, width, seed);
                        net.train_continual(tasks, epochs_per_task, batch_size, 0.008, seed)
                    }
                    "burstprop_dendron" => {
                        let mut net = BurstpropDendron::new(depth, width, seed);
                        net.train_continual(tasks, epochs_per_task, batch_size, 0.008, seed)
                    }
                    "hybrid_dendron" => {
                        let mut net = HybridDendron::new(depth, width, seed);
                        net.train_continual(tasks, epochs_per_task, batch_size, 0.008, seed)
                    }
                    "resnet_backprop" => {
                        let mut net = ResNetBackprop::new(depth, width, seed);
                        net.train_continual(tasks, epochs_per_task, batch_size, 0.006, seed)
                    }
                    _ => unreachable!(),
                };
                res_ref.lock().unwrap()[idx] = Some(continual_metrics_to_json(&cm));
            });
        }
    });
    let runs_json: Vec<JsonVal> = results_buf
        .into_inner()
        .unwrap()
        .into_iter()
        .map(|o| o.unwrap())
        .collect();

    let out = JsonVal::obj(vec![
        ("task", JsonVal::Str("continual_deep_4tasks_no_replay".to_string())),
        ("width", JsonVal::Num(width as f64)),
        ("epochs_per_task", JsonVal::Num(epochs_per_task as f64)),
        ("n_train_per_task", JsonVal::Num(n_train as f64)),
        ("n_test_per_task", JsonVal::Num(n_test as f64)),
        ("runs", JsonVal::Arr(runs_json)),
    ]);
    println!("{}", out.to_json_string());
    Ok(())
}

fn cmd_train_compass(args: &[String]) -> Result<(), String> {
    let mut seed: u64 = 101;
    let mut rounds: usize = 5;
    let mut dreams_per_round: usize = 500;
    let mut azr_candidates: usize = 240;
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
                dreams_per_round = args.get(i).ok_or("--dreams-per-round needs value")?.parse().map_err(|_| "Invalid --dreams-per-round")?;
            }
            "--azr-candidates" => {
                i += 1;
                azr_candidates = args.get(i).ok_or("--azr-candidates needs value")?.parse().map_err(|_| "Invalid --azr-candidates")?;
            }
            "--out" => {
                i += 1;
                out_path = Some(args.get(i).ok_or("--out needs value")?.clone());
            }
            flag => return Err(format!("Unknown train-compass flag '{}'", flag)),
        }
        i += 1;
    }

    let artifact = train_dendron_sleep(seed, rounds, dreams_per_round, azr_candidates);

    if let Some(ref pstr) = out_path {
        let p = Path::new(pstr);
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| format!("Failed creating dir: {}", e))?;
            }
        }
        fs::write(p, artifact.to_json().to_json_string())
            .map_err(|e| format!("Failed writing '{}': {}", pstr, e))?;
    }

    let summary = JsonVal::obj(vec![
        ("compass_params", JsonVal::Num(artifact.compass.param_count() as f64)),
        ("zero_backprop", JsonVal::Bool(true)),
        ("zero_wt_transport", JsonVal::Bool(true)),
        ("sha256", JsonVal::Str(artifact.sha256.clone())),
        ("init_fb_alignment", JsonVal::Num(artifact.init_fb_alignment)),
        ("final_fb_alignment", JsonVal::Num(artifact.final_fb_alignment)),
        ("metaplastic_retention", JsonVal::Num(artifact.metaplastic_retention)),
        ("train_time_ms", JsonVal::Num(artifact.train_time_ms)),
        ("n_macros", JsonVal::Num(artifact.macros.entries.len() as f64)),
        (
            "rounds_telemetry",
            JsonVal::Arr(artifact.rounds_telemetry.iter().map(|r| r.to_json()).collect()),
        ),
        (
            "out_path",
            match out_path {
                Some(p) => JsonVal::Str(p),
                None => JsonVal::Null,
            },
        ),
    ]);
    println!("{}", summary.to_json_string());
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

fn map_mode(mode_str: &str) -> Result<SearchMode, String> {
    match mode_str {
        "dendron_compass" | "evocausal" => Ok(SearchMode::EvoCausal),
        "cold_mdl" => Ok(SearchMode::ColdMdl),
        "best_first_no_eps" => Ok(SearchMode::BestFirstNoEps),
        "poisoned_dendron" | "poisoned_evocausal" => Ok(SearchMode::PoisonedEvoCausal),
        "poisoned_no_eps" => Ok(SearchMode::PoisonedNoEps),
        other => SearchMode::from_str(other),
    }
}

fn result_to_json(res: &SynthesizeResult) -> JsonVal {
    JsonVal::obj(vec![
        ("world_id", JsonVal::Str(res.world_id.clone())),
        ("predictions", JsonVal::Arr(res.predictions.iter().map(|p| p.to_json()).collect())),
        ("primary_program", JsonVal::Str(res.primary_program.clone())),
        ("ast_depth", JsonVal::Num(res.ast_depth as f64)),
        ("n_slots", JsonVal::Num(res.n_slots as f64)),
        ("used_macro", JsonVal::Bool(res.used_macro)),
        ("n_rivals", JsonVal::Num(res.n_rivals as f64)),
        ("train_err", JsonVal::Num(res.train_err as f64)),
        ("val_err", JsonVal::Num(res.val_err as f64)),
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
    macros: &MacroLib,
) -> Result<JsonVal, String> {
    let root = parse_json(line)?;
    let world_id = root.get("world_id").and_then(|x| x.as_str()).unwrap_or("world").to_string();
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
    let mode_str = root.get("mode").and_then(|x| x.as_str()).unwrap_or("dendron_compass");
    let mode = map_mode(mode_str)?;
    let use_macros = root.get("use_macros").and_then(|x| x.as_bool()).unwrap_or(true);
    let noisy = root.get("noisy").and_then(|x| x.as_bool()).unwrap_or(false);

    let cfg = SearchConfig {
        budget,
        eps_floor,
        mode,
        use_macros,
        noisy,
    };
    let compiled = CompiledWorld::compile(world_id, &raw_ops, &raw_train, &raw_val, &raw_test);
    let scores_opt = if mode.uses_compass() {
        compass.map(|c| c.score_world(&compiled))
    } else {
        None
    };
    let res = synthesize_with_scores(&compiled, scores_opt.as_ref(), macros, &cfg);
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
        let art = DendronSleepArtifact::from_json(&jv)?;
        (Some(art.compass), art.macros)
    } else {
        (None, MacroLib::new())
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
        stdin.lock().read_to_string(&mut buf).map_err(|e| format!("stdin error: {}", e))?;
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

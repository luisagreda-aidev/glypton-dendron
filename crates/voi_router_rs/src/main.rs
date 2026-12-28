#![forbid(unsafe_code)]
//! CLI entrypoint for Glypton 5.2 · Pista 2 (`voi_router_rs`).
//!
//! Subcommands:
//!   - `info`
//!   - `bench-mupc [--depths 4,8,12,16] [--seeds 101,202,303,617,733] [--epochs 30] [--width 32] [--n-train 640] [--n-test 240] [--variants both|base|monotono]`
//!   - `bench-estitch [--task hier_parity|deep_chain] [--depths 4,8,12,16] [--seeds 101,202,303,617,733] [--epochs 40] [--width 32] [--lr 0.024] [--n-inferences 10000]`
//!   - `bench-voi [--task hier_parity|deep_chain] [--depths 4,8,12,16] [--seeds 101,202,303,617,733] [--epochs-hybrid 40] [--epochs-mupc 30] [--width 32] [--tau-v51 0.55] [--q-max 0.25] [--min-sweeps 2] [--max-sweeps 5] [--n-timed 1280] [--noise-std 0.45]`
//!   - `route-infer [--task hier_parity|deep_chain] [--depth 16] [--seed 101] [--q-max 0.25] [--x c0,...,c15] [--ctx k0,k1,k2,k3]`

use std::env;
use std::process;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use voi_router_rs::hybrid_estitch::{EStitchBenchResult, HybridEStitch};
use voi_router_rs::json_io::JsonVal;
use voi_router_rs::mupc_monotono::{EarlyStopConfig, MuPcDiagSummary, MuPcMonotono, RelaxMode};
use voi_router_rs::tasks::{
    make_deep_chain_dataset, make_hier_parity_dataset, Dataset, D_CTX, D_IN,
};
use voi_router_rs::voi_router::{FiveArmEvalSummary, VoiRouter};

fn main() {
    if let Err(e) = run_cli() {
        eprintln!("voi_router_rs error: {}", e);
        process::exit(1);
    }
}

fn run_cli() -> Result<(), String> {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        return Err(
            "Usage: voi_router_rs <info | bench-mupc | bench-estitch | bench-voi | route-infer>"
                .to_string(),
        );
    }
    match args[1].as_str() {
        "info" => cmd_info(),
        "bench-mupc" => cmd_bench_mupc(&args[2..]),
        "bench-estitch" => cmd_bench_estitch(&args[2..]),
        "bench-voi" => cmd_bench_voi(&args[2..]),
        "route-infer" => cmd_route_infer(&args[2..]),
        other => Err(format!("Unknown subcommand '{}'", other)),
    }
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

fn parse_csv_f32(s: &str) -> Result<Vec<f32>, String> {
    s.split(',')
        .filter(|x| !x.trim().is_empty())
        .map(|x| x.trim().parse::<f32>().map_err(|_| format!("Invalid f32 '{}'", x)))
        .collect()
}

fn make_task_dataset(task: &str, seed: u64, n_train: usize, n_test: usize) -> Result<Dataset, String> {
    match task {
        "hier_parity" => Ok(make_hier_parity_dataset(seed, n_train, n_test)),
        "deep_chain" => Ok(make_deep_chain_dataset(seed, n_train, n_test)),
        other => Err(format!("Unknown task '{}'", other)),
    }
}

fn cmd_info() -> Result<(), String> {
    let out = JsonVal::obj(vec![
        ("subsystem", JsonVal::Str("Glypton 5.2 · Pista 2 (p52-enrutado · VoI Router)".to_string())),
        ("version", JsonVal::Str("5.2.0".to_string())),
        ("zero_external_crates", JsonVal::Bool(true)),
        ("forbid_unsafe_code", JsonVal::Bool(true)),
        ("zero_backprop", JsonVal::Bool(true)),
        ("zero_wt_transport_in_hybrid", JsonVal::Bool(true)),
        ("mupc_monotone_line_search", JsonVal::Bool(true)),
        ("estitch_warm_start", JsonVal::Bool(true)),
        ("mupc_monotone_early_stop", JsonVal::Bool(true)),
        ("voi_epistemic_aleatoric_gate", JsonVal::Bool(true)),
        ("cpu_quota_hard_bound", JsonVal::Bool(true)),
        ("estitch_physical_compiled_hops", JsonVal::Bool(true)),
        ("router_label_free", JsonVal::Bool(true)),
        ("supported_depths", JsonVal::Arr(vec![
            JsonVal::Num(4.0),
            JsonVal::Num(8.0),
            JsonVal::Num(12.0),
            JsonVal::Num(16.0),
        ])),
        ("default_q_max", JsonVal::Num(0.28)),
        ("default_early_stop_sweeps", JsonVal::Arr(vec![JsonVal::Num(2.0), JsonVal::Num(4.0)])),
    ]);
    println!("{}", out.to_json_string());
    Ok(())
}

fn mupc_diag_to_json(d: &MuPcDiagSummary) -> JsonVal {
    JsonVal::obj(vec![
        ("variant", JsonVal::Str(d.variant.clone())),
        ("depth", JsonVal::Num(d.depth as f64)),
        ("width", JsonVal::Num(d.width as f64)),
        ("seed", JsonVal::Num(d.seed as f64)),
        ("epoch", JsonVal::Num(d.epoch as f64)),
        ("n_samples", JsonVal::Num(d.n_samples as f64)),
        ("train_acc", JsonVal::Num(d.train_acc)),
        ("test_acc", JsonVal::Num(d.test_acc)),
        ("evpe_ratio", JsonVal::Num(d.evpe_ratio)),
        ("evpe_log10_spread", JsonVal::Num(d.evpe_log10_spread)),
        ("energy_increase_failures", JsonVal::Num(d.energy_increase_failures as f64)),
        ("energy_non_decrease_count", JsonVal::Num(d.energy_non_decrease_count as f64)),
        ("energy_non_decrease_nontiny", JsonVal::Num(d.energy_non_decrease_nontiny as f64)),
        ("grad_ge_25pct", JsonVal::Num(d.grad_ge_25pct as f64)),
        ("grad_gt_25pct_abs1e5", JsonVal::Num(d.grad_gt_25pct_abs1e5 as f64)),
        ("grad_ratio_max", JsonVal::Num(d.grad_ratio_max)),
        ("grad_ratio_mean", JsonVal::Num(d.grad_ratio_mean)),
        ("energy_ratio_max", JsonVal::Num(d.energy_ratio_max)),
        ("mean_sweeps", JsonVal::Num(d.mean_sweeps)),
        ("max_sweeps", JsonVal::Num(d.max_sweeps as f64)),
        ("mean_backtracks", JsonVal::Num(d.mean_backtracks)),
        ("train_time_ms", JsonVal::Num(d.train_time_ms)),
        ("diag_time_ms", JsonVal::Num(d.diag_time_ms)),
    ])
}

fn cmd_bench_mupc(args: &[String]) -> Result<(), String> {
    let mut depths = vec![4usize, 8, 12, 16];
    let mut seeds = vec![101u64, 202, 303, 617, 733];
    let mut epochs = 30usize;
    let mut width = 32usize;
    let mut n_train = 640usize;
    let mut n_test = 240usize;
    let mut variants = "monotono".to_string();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--depths" => { i += 1; depths = parse_csv_usize(args.get(i).ok_or("--depths needs value")?)?; }
            "--seeds" => { i += 1; seeds = parse_csv_u64(args.get(i).ok_or("--seeds needs value")?)?; }
            "--epochs" => { i += 1; epochs = args.get(i).ok_or("--epochs needs value")?.parse().map_err(|_| "Invalid --epochs")?; }
            "--width" => { i += 1; width = args.get(i).ok_or("--width needs value")?.parse().map_err(|_| "Invalid --width")?; }
            "--n-train" => { i += 1; n_train = args.get(i).ok_or("--n-train needs value")?.parse().map_err(|_| "Invalid --n-train")?; }
            "--n-test" => { i += 1; n_test = args.get(i).ok_or("--n-test needs value")?.parse().map_err(|_| "Invalid --n-test")?; }
            "--variants" => { i += 1; variants = args.get(i).ok_or("--variants needs value")?.clone(); }
            other => return Err(format!("Unknown flag '{}'", other)),
        }
        i += 1;
    }

    let modes: Vec<RelaxMode> = match variants.as_str() {
        "both" => vec![RelaxMode::BaseFixedSor, RelaxMode::MonotoneLineSearch],
        "base" => vec![RelaxMode::BaseFixedSor],
        "monotono" => vec![RelaxMode::MonotoneLineSearch],
        other => return Err(format!("Unknown --variants '{}'", other)),
    };

    let mut jobs: Vec<(RelaxMode, usize, u64)> = Vec::new();
    for &m in &modes {
        for &d in &depths {
            for &s in &seeds {
                jobs.push((m, d, s));
            }
        }
    }
    let n_jobs = jobs.len();
    let results_buf: Mutex<Vec<Option<(MuPcDiagSummary, Option<MuPcDiagSummary>)>>> =
        Mutex::new(vec![None; n_jobs]);
    let cursor = AtomicUsize::new(0);
    let n_workers = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(4)
        .min(n_jobs.max(1));

    let jobs_ref = &jobs;
    let res_ref = &results_buf;
    let cur_ref = &cursor;

    std::thread::scope(|s| {
        for _ in 0..n_workers {
            s.spawn(move || loop {
                let idx = cur_ref.fetch_add(1, Ordering::Relaxed);
                if idx >= n_jobs {
                    break;
                }
                let (mode, depth, seed) = jobs_ref[idx];
                let ds = make_hier_parity_dataset(seed, n_train, n_test);
                let mut net = MuPcMonotono::new(depth, width, seed, mode);
                let d0 = net.diagnose(&ds, seed, 0, 0.0);
                let d_ep = if epochs > 0 {
                    let (_, _, _, t_ms) = net.train_dataset(&ds, epochs, 16, 0.008, seed);
                    Some(net.diagnose(&ds, seed, epochs, t_ms))
                } else {
                    None
                };
                res_ref.lock().unwrap()[idx] = Some((d0, d_ep));
            });
        }
    });

    let mut rows = Vec::new();
    for item in results_buf.into_inner().unwrap() {
        let (d0, d_ep) = item.unwrap();
        rows.push(mupc_diag_to_json(&d0));
        if let Some(de) = d_ep {
            rows.push(mupc_diag_to_json(&de));
        }
    }

    let out = JsonVal::obj(vec![
        ("benchmark", JsonVal::Str("mupc_monotono_integrity".to_string())),
        ("epochs", JsonVal::Num(epochs as f64)),
        ("width", JsonVal::Num(width as f64)),
        ("n_train", JsonVal::Num(n_train as f64)),
        ("n_test", JsonVal::Num(n_test as f64)),
        ("runs", JsonVal::Arr(rows)),
    ]);
    println!("{}", out.to_json_string());
    Ok(())
}

fn estitch_res_to_json(r: &EStitchBenchResult) -> JsonVal {
    JsonVal::obj(vec![
        ("task", JsonVal::Str(r.task.clone())),
        ("depth", JsonVal::Num(r.depth as f64)),
        ("width", JsonVal::Num(r.width as f64)),
        ("seed", JsonVal::Num(r.seed as f64)),
        ("n_inferences", JsonVal::Num(r.n_inferences as f64)),
        ("full_hops", JsonVal::Num(r.full_hops as f64)),
        ("estitch_hops", JsonVal::Num(r.estitch_hops as f64)),
        ("all_shortcuts_active", JsonVal::Bool(r.all_shortcuts_active)),
        ("full_test_acc", JsonVal::Num(r.full_test_acc)),
        ("estitch_test_acc", JsonVal::Num(r.estitch_test_acc)),
        ("acc_delta_pp", JsonVal::Num(r.acc_delta_pp)),
        ("full_time_ms", JsonVal::Num(r.full_time_ms)),
        ("estitch_time_ms", JsonVal::Num(r.estitch_time_ms)),
        ("speedup_ratio", JsonVal::Num(r.speedup_ratio)),
        ("full_us_per_inf", JsonVal::Num(r.full_us_per_inf)),
        ("estitch_us_per_inf", JsonVal::Num(r.estitch_us_per_inf)),
        ("init_fb_alignment", JsonVal::Num(r.init_fb_alignment)),
        ("final_fb_alignment", JsonVal::Num(r.final_fb_alignment)),
    ])
}

fn cmd_bench_estitch(args: &[String]) -> Result<(), String> {
    let mut task = "hier_parity".to_string();
    let mut depths = vec![4usize, 8, 12, 16];
    let mut seeds = vec![101u64, 202, 303, 617, 733];
    let mut epochs = 40usize;
    let mut width = 32usize;
    let mut lr = 0.024f32;
    let mut n_train = 800usize;
    let mut n_test = 320usize;
    let mut n_inferences = 10_000usize;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--task" => { i += 1; task = args.get(i).ok_or("--task needs value")?.clone(); }
            "--depths" => { i += 1; depths = parse_csv_usize(args.get(i).ok_or("--depths needs value")?)?; }
            "--seeds" => { i += 1; seeds = parse_csv_u64(args.get(i).ok_or("--seeds needs value")?)?; }
            "--epochs" => { i += 1; epochs = args.get(i).ok_or("--epochs needs value")?.parse().map_err(|_| "Invalid --epochs")?; }
            "--width" => { i += 1; width = args.get(i).ok_or("--width needs value")?.parse().map_err(|_| "Invalid --width")?; }
            "--lr" => { i += 1; lr = args.get(i).ok_or("--lr needs value")?.parse().map_err(|_| "Invalid --lr")?; }
            "--n-train" => { i += 1; n_train = args.get(i).ok_or("--n-train needs value")?.parse().map_err(|_| "Invalid --n-train")?; }
            "--n-test" => { i += 1; n_test = args.get(i).ok_or("--n-test needs value")?.parse().map_err(|_| "Invalid --n-test")?; }
            "--n-inferences" => { i += 1; n_inferences = args.get(i).ok_or("--n-inferences needs value")?.parse().map_err(|_| "Invalid --n-inferences")?; }
            other => return Err(format!("Unknown flag '{}'", other)),
        }
        i += 1;
    }

    let mut jobs: Vec<(usize, u64)> = Vec::new();
    for &d in &depths {
        for &s in &seeds {
            jobs.push((d, s));
        }
    }
    let n_jobs = jobs.len();
    let trained_buf: Mutex<Vec<Option<(HybridEStitch, Dataset)>>> = Mutex::new(vec![None; n_jobs]);
    let cursor = AtomicUsize::new(0);
    let n_workers = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(4)
        .min(n_jobs.max(1));

    let task_ref = &task;
    let jobs_ref = &jobs;
    let buf_ref = &trained_buf;
    let cur_ref = &cursor;

    std::thread::scope(|s| {
        for _ in 0..n_workers {
            s.spawn(move || loop {
                let idx = cur_ref.fetch_add(1, Ordering::Relaxed);
                if idx >= n_jobs {
                    break;
                }
                let (depth, seed) = jobs_ref[idx];
                let ds = make_task_dataset(task_ref, seed, n_train, n_test).unwrap();
                let mut net = HybridEStitch::new(depth, width, seed);
                let _ = net.train_dataset(&ds, epochs, 16, lr, seed);
                buf_ref.lock().unwrap()[idx] = Some((net, ds));
            });
        }
    });

    let trained = trained_buf.into_inner().unwrap();
    let mut runs = Vec::with_capacity(n_jobs);
    for (idx, item) in trained.into_iter().enumerate() {
        let (_, seed) = jobs[idx];
        let (net, ds) = item.unwrap();
        let res = net.benchmark_estitch_wallclock(&task, &ds.test, n_inferences, seed);
        runs.push(estitch_res_to_json(&res));
    }

    let out = JsonVal::obj(vec![
        ("benchmark", JsonVal::Str("estitch_physical_speedup".to_string())),
        ("task", JsonVal::Str(task)),
        ("lr", JsonVal::Num(lr as f64)),
        ("n_inferences", JsonVal::Num(n_inferences as f64)),
        ("runs", JsonVal::Arr(runs)),
    ]);
    println!("{}", out.to_json_string());
    Ok(())
}

fn five_arm_to_json(r: &FiveArmEvalSummary) -> JsonVal {
    JsonVal::obj(vec![
        ("task", JsonVal::Str(r.task.clone())),
        ("regime", JsonVal::Str(r.regime.clone())),
        ("depth", JsonVal::Num(r.depth as f64)),
        ("width", JsonVal::Num(r.width as f64)),
        ("seed", JsonVal::Num(r.seed as f64)),
        ("tau_conf_v51", JsonVal::Num(r.tau_conf_v51 as f64)),
        ("q_max_cap", JsonVal::Num(r.q_max_cap)),
        ("q_max_effective", JsonVal::Num(r.q_max_effective)),
        ("n_test", JsonVal::Num(r.n_test as f64)),
        ("n_timed_queries", JsonVal::Num(r.n_timed_queries as f64)),
        ("hybrid_full_acc", JsonVal::Num(r.hybrid_full_acc)),
        ("estitch_only_acc", JsonVal::Num(r.estitch_only_acc)),
        ("mupc_always_v51_acc", JsonVal::Num(r.mupc_always_v51_acc)),
        ("mupc_ws_always_acc", JsonVal::Num(r.mupc_ws_always_acc)),
        ("router_v51_acc", JsonVal::Num(r.router_v51_acc)),
        ("router_v52_voi_acc", JsonVal::Num(r.router_v52_voi_acc)),
        ("v51_escalation_frac", JsonVal::Num(r.v51_escalation_frac)),
        ("v52_escalation_frac", JsonVal::Num(r.v52_escalation_frac)),
        ("v52_quota_throttled_frac", JsonVal::Num(r.v52_quota_throttled_frac)),
        ("v52_fast_subset_acc", JsonVal::Num(r.v52_fast_subset_acc)),
        ("v52_escalated_estitch_acc", JsonVal::Num(r.v52_escalated_estitch_acc)),
        ("v52_escalated_voi_acc", JsonVal::Num(r.v52_escalated_voi_acc)),
        ("v52_escalated_gain_pp", JsonVal::Num(r.v52_escalated_gain_pp)),
        ("v51_escalated_estitch_acc", JsonVal::Num(r.v51_escalated_estitch_acc)),
        ("v51_escalated_router_acc", JsonVal::Num(r.v51_escalated_router_acc)),
        ("v52_mean_sweeps_escalated", JsonVal::Num(r.v52_mean_sweeps_escalated)),
        ("v51_mean_sweeps_escalated", JsonVal::Num(r.v51_mean_sweeps_escalated)),
        ("v52_early_stop_frac", JsonVal::Num(r.v52_early_stop_frac)),
        ("v52_mean_epistemic_escalated", JsonVal::Num(r.v52_mean_epistemic_escalated)),
        ("v52_mean_epistemic_fast", JsonVal::Num(r.v52_mean_epistemic_fast)),
        ("v52_mean_aleatoric_rejected", JsonVal::Num(r.v52_mean_aleatoric_rejected)),
        ("v52_mean_hops", JsonVal::Num(r.v52_mean_hops)),
        ("mupc_v51_energy_violations", JsonVal::Num(r.mupc_v51_energy_violations as f64)),
        ("mupc_v52_ws_energy_violations", JsonVal::Num(r.mupc_v52_ws_energy_violations as f64)),
        ("hybrid_full_ms", JsonVal::Num(r.hybrid_full_ms)),
        ("estitch_only_ms", JsonVal::Num(r.estitch_only_ms)),
        ("mupc_always_v51_ms", JsonVal::Num(r.mupc_always_v51_ms)),
        ("mupc_ws_always_ms", JsonVal::Num(r.mupc_ws_always_ms)),
        ("router_v51_ms", JsonVal::Num(r.router_v51_ms)),
        ("router_v52_voi_ms", JsonVal::Num(r.router_v52_voi_ms)),
        ("estitch_cost_vs_full", JsonVal::Num(r.estitch_cost_vs_full)),
        ("mupc_always_v51_cost_vs_full", JsonVal::Num(r.mupc_always_v51_cost_vs_full)),
        ("mupc_ws_always_cost_vs_full", JsonVal::Num(r.mupc_ws_always_cost_vs_full)),
        ("router_v51_cost_vs_full", JsonVal::Num(r.router_v51_cost_vs_full)),
        ("router_v52_voi_cost_vs_full", JsonVal::Num(r.router_v52_voi_cost_vs_full)),
        ("v52_speedup_vs_v51", JsonVal::Num(r.v52_speedup_vs_v51)),
        ("v52_speedup_vs_mupc_always", JsonVal::Num(r.v52_speedup_vs_mupc_always)),
    ])
}

fn cmd_bench_voi(args: &[String]) -> Result<(), String> {
    let mut task = "hier_parity".to_string();
    let mut depths = vec![4usize, 8, 12, 16];
    let mut seeds = vec![101u64, 202, 303, 617, 733];
    let mut epochs_hybrid = 40usize;
    let mut epochs_mupc = 30usize;
    let mut width = 32usize;
    let mut tau_v51: Option<f32> = None;
    let mut q_max = 0.28f64;
    let mut min_sweeps = 2usize;
    let mut max_sweeps = 4usize;
    let mut n_train: Option<usize> = None;
    let mut n_test = 320usize;
    let mut n_timed = 1280usize;
    let mut noise_std = 0.45f32;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--task" => { i += 1; task = args.get(i).ok_or("--task needs value")?.clone(); }
            "--depths" => { i += 1; depths = parse_csv_usize(args.get(i).ok_or("--depths needs value")?)?; }
            "--seeds" => { i += 1; seeds = parse_csv_u64(args.get(i).ok_or("--seeds needs value")?)?; }
            "--epochs-hybrid" => { i += 1; epochs_hybrid = args.get(i).ok_or("--epochs-hybrid needs value")?.parse().map_err(|_| "Invalid --epochs-hybrid")?; }
            "--epochs-mupc" => { i += 1; epochs_mupc = args.get(i).ok_or("--epochs-mupc needs value")?.parse().map_err(|_| "Invalid --epochs-mupc")?; }
            "--width" => { i += 1; width = args.get(i).ok_or("--width needs value")?.parse().map_err(|_| "Invalid --width")?; }
            "--tau-v51" => { i += 1; tau_v51 = Some(args.get(i).ok_or("--tau-v51 needs value")?.parse().map_err(|_| "Invalid --tau-v51")?); }
            "--q-max" => { i += 1; q_max = args.get(i).ok_or("--q-max needs value")?.parse().map_err(|_| "Invalid --q-max")?; }
            "--min-sweeps" => { i += 1; min_sweeps = args.get(i).ok_or("--min-sweeps needs value")?.parse().map_err(|_| "Invalid --min-sweeps")?; }
            "--max-sweeps" => { i += 1; max_sweeps = args.get(i).ok_or("--max-sweeps needs value")?.parse().map_err(|_| "Invalid --max-sweeps")?; }
            "--n-train" => { i += 1; n_train = Some(args.get(i).ok_or("--n-train needs value")?.parse().map_err(|_| "Invalid --n-train")?); }
            "--n-test" => { i += 1; n_test = args.get(i).ok_or("--n-test needs value")?.parse().map_err(|_| "Invalid --n-test")?; }
            "--n-timed" => { i += 1; n_timed = args.get(i).ok_or("--n-timed needs value")?.parse().map_err(|_| "Invalid --n-timed")?; }
            "--noise-std" => { i += 1; noise_std = args.get(i).ok_or("--noise-std needs value")?.parse().map_err(|_| "Invalid --noise-std")?; }
            other => return Err(format!("Unknown flag '{}'", other)),
        }
        i += 1;
    }

    let tau_51 = tau_v51.unwrap_or(if task == "deep_chain" { 0.35 } else { 0.55 });
    let n_tr = n_train.unwrap_or(if task == "deep_chain" { 1080 } else { 920 });
    let es_cfg = EarlyStopConfig {
        min_sweeps,
        max_sweeps,
        ..EarlyStopConfig::default()
    };

    let mut jobs: Vec<(usize, u64)> = Vec::new();
    for &d in &depths {
        for &s in &seeds {
            jobs.push((d, s));
        }
    }
    let n_jobs = jobs.len();
    let trained_buf: Mutex<Vec<Option<(VoiRouter, Dataset)>>> = Mutex::new(vec![None; n_jobs]);
    let cursor = AtomicUsize::new(0);
    let n_workers = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(4)
        .min(n_jobs.max(1));

    let task_ref = &task;
    let jobs_ref = &jobs;
    let buf_ref = &trained_buf;
    let cur_ref = &cursor;

    std::thread::scope(|s| {
        for _ in 0..n_workers {
            s.spawn(move || loop {
                let idx = cur_ref.fetch_add(1, Ordering::Relaxed);
                if idx >= n_jobs {
                    break;
                }
                let (depth, seed) = jobs_ref[idx];
                let ds = make_task_dataset(task_ref, seed, n_tr, n_test).unwrap();
                let router = VoiRouter::train(
                    &ds,
                    depth,
                    width,
                    epochs_hybrid,
                    epochs_mupc,
                    16,
                    0.024,
                    0.008,
                    q_max,
                    es_cfg,
                    seed,
                );
                buf_ref.lock().unwrap()[idx] = Some((router, ds));
            });
        }
    });

    // Time SERIALLY to keep single-thread CPU wall-clock timings clean and contention-free!
    let trained = trained_buf.into_inner().unwrap();
    let mut runs = Vec::with_capacity(n_jobs * 3);
    for (idx, item) in trained.into_iter().enumerate() {
        let (_, seed) = jobs[idx];
        let (router, ds) = item.unwrap();
        let (clean, stress_noise, stress_mismatch) = router.evaluate_clean_stress_mismatch(
            &ds,
            tau_51,
            q_max,
            n_timed,
            noise_std,
            seed,
        );
        runs.push(five_arm_to_json(&clean));
        runs.push(five_arm_to_json(&stress_noise));
        runs.push(five_arm_to_json(&stress_mismatch));
    }

    let out = JsonVal::obj(vec![
        ("benchmark", JsonVal::Str("voi_router_5arm_v52".to_string())),
        ("task", JsonVal::Str(task)),
        ("tau_conf_v51", JsonVal::Num(tau_51 as f64)),
        ("q_max_cap", JsonVal::Num(q_max)),
        ("min_sweeps", JsonVal::Num(min_sweeps as f64)),
        ("max_sweeps", JsonVal::Num(max_sweeps as f64)),
        ("n_timed_queries", JsonVal::Num(n_timed as f64)),
        ("noise_std", JsonVal::Num(noise_std as f64)),
        ("runs", JsonVal::Arr(runs)),
    ]);
    println!("{}", out.to_json_string());
    Ok(())
}

fn cmd_route_infer(args: &[String]) -> Result<(), String> {
    let mut task = "hier_parity".to_string();
    let mut depth = 16usize;
    let mut seed = 101u64;
    let mut q_max = 0.28f64;
    let mut x_vec: Option<Vec<f32>> = None;
    let mut ctx_vec: Option<Vec<f32>> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--task" => { i += 1; task = args.get(i).ok_or("--task needs value")?.clone(); }
            "--depth" => { i += 1; depth = args.get(i).ok_or("--depth needs value")?.parse().map_err(|_| "Invalid --depth")?; }
            "--seed" => { i += 1; seed = args.get(i).ok_or("--seed needs value")?.parse().map_err(|_| "Invalid --seed")?; }
            "--q-max" => { i += 1; q_max = args.get(i).ok_or("--q-max needs value")?.parse().map_err(|_| "Invalid --q-max")?; }
            "--x" => { i += 1; x_vec = Some(parse_csv_f32(args.get(i).ok_or("--x needs value")?)?); }
            "--ctx" => { i += 1; ctx_vec = Some(parse_csv_f32(args.get(i).ok_or("--ctx needs value")?)?); }
            other => return Err(format!("Unknown flag '{}'", other)),
        }
        i += 1;
    }

    let ds = make_task_dataset(&task, seed, 540, 64)?;
    let router = VoiRouter::train(
        &ds,
        depth,
        32,
        24,
        18,
        16,
        0.024,
        0.008,
        q_max,
        EarlyStopConfig::default(),
        seed,
    );
    let mut x = ds.test[0].x;
    let mut ctx = ds.test[0].ctx;
    if let Some(xv) = x_vec {
        for (j, &v) in xv.iter().take(D_IN).enumerate() {
            x[j] = v;
        }
    }
    if let Some(cv) = ctx_vec {
        for (j, &v) in cv.iter().take(D_CTX).enumerate() {
            ctx[j] = v;
        }
    }
    // Interactive single-query burst = 1 so high-VoI query can escalate immediately
    let mut ws = router.make_workspace(1);
    let t0 = std::time::Instant::now();
    let dec = router.route_predict(&x, &ctx, &mut ws);
    let lat_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let out = JsonVal::obj(vec![
        ("pred", JsonVal::Num(dec.pred as f64)),
        ("probs", JsonVal::Arr(dec.probs.iter().map(|&p| JsonVal::Num(p as f64)).collect())),
        ("escalated", JsonVal::Bool(dec.escalated)),
        ("fast_exit", JsonVal::Bool(dec.fast_exit)),
        ("quota_throttled", JsonVal::Bool(dec.quota_throttled)),
        ("ruta", JsonVal::Str(if dec.escalated {
            "voi_warmstart_mupc_monotono".to_string()
        } else {
            "estitch_rapido".to_string()
        })),
        ("fast_margin", JsonVal::Num(dec.fast_margin as f64)),
        ("basal_apical_agree", JsonVal::Bool(dec.basal_apical_agree)),
        ("basal_apical_l1", JsonVal::Num(dec.basal_apical_l1 as f64)),
        ("e0_probe", JsonVal::Num(dec.e0_probe as f64)),
        ("epistemic_score", JsonVal::Num(dec.epistemic_score as f64)),
        ("aleatoric_score", JsonVal::Num(dec.aleatoric_score as f64)),
        ("voi_score", JsonVal::Num(dec.voi_score as f64)),
        ("q_max_effective", JsonVal::Num(router.calibrator.q_max_calibrated)),
        ("hops_executed", JsonVal::Num(dec.hops_executed as f64)),
        ("mupc_e_init", dec.mupc_e_init.map(JsonVal::Num).unwrap_or(JsonVal::Null)),
        ("mupc_e_final", dec.mupc_e_final.map(JsonVal::Num).unwrap_or(JsonVal::Null)),
        ("descenso_monotono_ok", JsonVal::Bool(match (dec.mupc_e_init, dec.mupc_e_final) {
            (Some(ei), Some(ef)) => ef <= ei + 1e-12,
            _ => true,
        })),
        ("mupc_sweeps", JsonVal::Num(dec.mupc_sweeps as f64)),
        ("mupc_backtracks", JsonVal::Num(dec.mupc_backtracks as f64)),
        ("early_stopped", JsonVal::Bool(dec.early_stopped)),
        ("latencia_ms", JsonVal::Num(lat_ms)),
    ]);
    println!("{}", out.to_json_string());
    Ok(())
}

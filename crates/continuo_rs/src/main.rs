//! CLI entrypoint for Glypton 5.1 · Pista 1 (`continuo_rs`).
//!
//! Zero external crates (`std` only), 0 backprop, 0 W^T transport, 0 `ctx` in `Hybrid-Auto`!
//!
//! Subcommands:
//!   - `info`
//!   - `bench-test1 [--depths 12,16] [--width 32] [--rank 8] [--epochs 24] [--n-train 240] [--n-test 120] [--seeds 101,202,303,404,505]`
//!   - `bench-test2 [--depth 12] [--width 32] [--rank 8] [--epochs 24] [--n-train 240] [--n-test 120] [--seeds 101,202,303,404,505]`
//!   - `bench-test3 [--depth 12] [--width 32] [--rank 6] [--epochs-3a 8] [--epochs-3b 18] [--seeds 101,202,303]`
//!   - `bench-test4 [--depth 12] [--width 32] [--rank 8] [--epochs-a 26] [--epochs-b 26] [--seeds 101,202,303,404,505]`
//!   - `bench-test5 [--depth 12] [--width 32] [--rank 8] [--epochs-a 30] [--epochs-b 28] [--n-train-b 96] [--seeds 101,202,303,404,505,617,733,887,941,1069]`
//!   - `serve [--dim 16] [--depth 12] [--width 32] [--rank 8] [--k-max 16] [--lr 0.024] [--seed 101]`

use std::env;
use std::io::{self, BufRead, Write};
use std::process;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

use continuo_rs::hybrid_auto::{
    run_continual_blind_eval, run_continual_oracle_eval, ContinualRunResult, HybridAuto,
    RouterMode, DEFAULT_LR_V51,
};
use continuo_rs::json_io::{parse_json, JsonVal};
use continuo_rs::resnet_bp::ResNetBackprop;
use continuo_rs::rng::Rng;
use continuo_rs::tasks::{
    linear_baseline_accuracy, make_test1_4tasks, make_test2_10tasks, make_test3_distinct_100,
    make_test3_recurring_100, make_test4_partial_interference, make_test5_positive_transfer,
    BlindSample,
};

#[cfg(windows)]
fn peak_rss_mb() -> f64 {
    #[repr(C)]
    struct ProcessMemoryCounters {
        cb: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
    }
    extern "system" {
        fn GetCurrentProcess() -> *mut core::ffi::c_void;
        fn K32GetProcessMemoryInfo(
            process: *mut core::ffi::c_void,
            ppsmem_counters: *mut ProcessMemoryCounters,
            cb: u32,
        ) -> i32;
    }
    unsafe {
        let mut pmc: ProcessMemoryCounters = std::mem::zeroed();
        pmc.cb = std::mem::size_of::<ProcessMemoryCounters>() as u32;
        if K32GetProcessMemoryInfo(GetCurrentProcess(), &mut pmc, pmc.cb) != 0 {
            return pmc.peak_working_set_size as f64 / (1024.0 * 1024.0);
        }
    }
    -1.0
}

#[cfg(not(windows))]
fn peak_rss_mb() -> f64 {
    -1.0
}

fn main() {
    if let Err(e) = run_cli() {
        eprintln!("continuo_rs error: {}", e);
        process::exit(1);
    }
}

fn run_cli() -> Result<(), String> {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        return Err(
            "Usage: continuo_rs <info | bench-test1 | bench-test2 | bench-test3 | bench-test4 | bench-test5 | serve>"
                .to_string(),
        );
    }
    match args[1].as_str() {
        "info" => cmd_info(),
        "bench-test1" => cmd_bench_test1(&args[2..]),
        "bench-test2" => cmd_bench_test2(&args[2..]),
        "bench-test3" => cmd_bench_test3(&args[2..]),
        "bench-test4" => cmd_bench_test4(&args[2..]),
        "bench-test5" => cmd_bench_test5(&args[2..]),
        "serve" => cmd_serve(&args[2..]),
        other => Err(format!("Unknown subcommand '{}'", other)),
    }
}

fn cmd_info() -> Result<(), String> {
    let out = JsonVal::obj(vec![
        (
            "subsystem",
            JsonVal::Str("Glypton 5.1 · Pista 1 (v51-continuo · HybridAuto)".to_string()),
        ),
        ("zero_external_crates", JsonVal::Bool(true)),
        ("zero_backprop", JsonVal::Bool(true)),
        ("zero_wt_transport", JsonVal::Bool(true)),
        ("zero_ctx_in_hybrid_auto", JsonVal::Bool(true)),
        ("zero_replay", JsonVal::Bool(true)),
        ("default_lr_m2_r23", JsonVal::Num(DEFAULT_LR_V51 as f64)),
        ("peak_rss_mb", JsonVal::Num(peak_rss_mb())),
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

fn continual_to_json(m: &ContinualRunResult) -> JsonVal {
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
        ("compartments_used", JsonVal::Num(m.compartments_used as f64)),
        ("reuse_events", JsonVal::Num(m.reuse_events as f64)),
        ("detected_shifts", JsonVal::Num(m.detected_shifts as f64)),
        ("cp_precision", JsonVal::Num(m.cp_precision)),
        ("cp_recall", JsonVal::Num(m.cp_recall)),
        ("cp_f1", JsonVal::Num(m.cp_f1)),
        ("cp_mean_delay", JsonVal::Num(m.cp_mean_delay)),
        ("init_fb_alignment", JsonVal::Num(m.init_fb_alignment)),
        ("final_fb_alignment", JsonVal::Num(m.final_fb_alignment)),
        ("train_time_ms", JsonVal::Num(m.train_time_ms)),
    ])
}

/// Test 1: Autonomous discovery WITHOUT `ctx` · 4 tasks at `L = 12, 16`, 5 seeds.
fn cmd_bench_test1(args: &[String]) -> Result<(), String> {
    let mut depths = vec![12usize, 16];
    let mut width = 32usize;
    let mut rank = 8usize;
    let mut epochs = 26usize;
    let mut batch_size = 16usize;
    let mut n_train = 240usize;
    let mut n_test = 120usize;
    let mut seeds = vec![101u64, 202, 303, 404, 505];
    let mut lr = DEFAULT_LR_V51;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--depths" => {
                i += 1;
                depths = parse_csv_usize(args.get(i).ok_or("--depths needs val")?)?;
            }
            "--width" => {
                i += 1;
                width = args.get(i).ok_or("--width needs val")?.parse().map_err(|_| "bad width")?;
            }
            "--rank" => {
                i += 1;
                rank = args.get(i).ok_or("--rank needs val")?.parse().map_err(|_| "bad rank")?;
            }
            "--epochs" => {
                i += 1;
                epochs = args.get(i).ok_or("--epochs needs val")?.parse().map_err(|_| "bad epochs")?;
            }
            "--batch-size" => {
                i += 1;
                batch_size = args.get(i).ok_or("--batch-size needs val")?.parse().map_err(|_| "bad bs")?;
            }
            "--n-train" => {
                i += 1;
                n_train = args.get(i).ok_or("--n-train needs val")?.parse().map_err(|_| "bad n-train")?;
            }
            "--n-test" => {
                i += 1;
                n_test = args.get(i).ok_or("--n-test needs val")?.parse().map_err(|_| "bad n-test")?;
            }
            "--seeds" => {
                i += 1;
                seeds = parse_csv_u64(args.get(i).ok_or("--seeds needs val")?)?;
            }
            "--lr" => {
                i += 1;
                lr = args.get(i).ok_or("--lr needs val")?.parse().map_err(|_| "bad lr")?;
            }
            other => return Err(format!("Unknown flag '{}'", other)),
        }
        i += 1;
    }

    let variants = ["hybrid_auto", "hybrid_oracle", "hybrid_sin_router", "resnet_bp"];
    let datasets: Vec<(u64, Vec<_>, f64)> = seeds
        .iter()
        .map(|&s| {
            let ts = make_test1_4tasks(s, n_train, n_test, None);
            let lin = linear_baseline_accuracy(&ts[0].train, &ts[0].test, ts[0].dim, s);
            (s, ts, lin)
        })
        .collect();

    let mut jobs = Vec::new();
    for si in 0..seeds.len() {
        for di in 0..depths.len() {
            for vi in 0..variants.len() {
                jobs.push((si, di, vi));
            }
        }
    }
    let n_jobs = jobs.len();
    let results: Mutex<Vec<Option<JsonVal>>> = Mutex::new(vec![None; n_jobs]);
    let cursor = AtomicUsize::new(0);
    let n_workers = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(4)
        .min(n_jobs.max(1));

    let ds_ref = &datasets;
    let depths_ref = &depths;
    let jobs_ref = &jobs;
    let res_ref = &results;
    let cur_ref = &cursor;

    std::thread::scope(|s| {
        for _ in 0..n_workers {
            s.spawn(move || loop {
                let idx = cur_ref.fetch_add(1, Ordering::Relaxed);
                if idx >= n_jobs {
                    break;
                }
                let (si, di, vi) = jobs_ref[idx];
                let (seed, ref tasks, _) = ds_ref[si];
                let depth = depths_ref[di];
                let r = match variants[vi] {
                    "hybrid_auto" => run_continual_blind_eval(
                        "hybrid_auto",
                        tasks,
                        depth,
                        width,
                        rank,
                        8,
                        RouterMode::Auto,
                        epochs,
                        batch_size,
                        lr,
                        seed,
                    ),
                    "hybrid_oracle" => {
                        run_continual_oracle_eval(tasks, depth, width, rank, epochs, batch_size, lr, seed)
                    }
                    "hybrid_sin_router" => run_continual_blind_eval(
                        "hybrid_sin_router",
                        tasks,
                        depth,
                        width,
                        rank,
                        1,
                        RouterMode::NoRouter,
                        epochs,
                        batch_size,
                        lr,
                        seed,
                    ),
                    "resnet_bp" => {
                        let mut net = ResNetBackprop::new(tasks[0].dim, depth, width, seed);
                        net.train_continual_eval(tasks, epochs, batch_size, 0.006, seed)
                    }
                    _ => unreachable!(),
                };
                res_ref.lock().unwrap()[idx] = Some(continual_to_json(&r));
            });
        }
    });

    let lin_mean = datasets.iter().map(|(_, _, l)| *l).sum::<f64>() / datasets.len().max(1) as f64;
    let runs: Vec<JsonVal> = results
        .into_inner()
        .unwrap()
        .into_iter()
        .map(|o| o.unwrap())
        .collect();

    let out = JsonVal::obj(vec![
        ("test", JsonVal::Str("test1_autonomous_4tasks".to_string())),
        ("lr", JsonVal::Num(lr as f64)),
        ("width", JsonVal::Num(width as f64)),
        ("rank", JsonVal::Num(rank as f64)),
        ("epochs_per_task", JsonVal::Num(epochs as f64)),
        ("n_train_per_task", JsonVal::Num(n_train as f64)),
        ("n_test_per_task", JsonVal::Num(n_test as f64)),
        ("linear_baseline_acc", JsonVal::Num(lin_mean)),
        ("peak_rss_mb", JsonVal::Num(peak_rss_mb())),
        ("runs", JsonVal::Arr(runs)),
    ]);
    println!("{}", out.to_json_string());
    Ok(())
}

/// Test 2: Saturation at 10 tasks — Fixed-4 vs Hybrid-Auto (K_max <= 10) vs ResNet-BP.
fn cmd_bench_test2(args: &[String]) -> Result<(), String> {
    let mut depth = 12usize;
    let mut width = 32usize;
    let mut rank = 8usize;
    let mut epochs = 24usize;
    let mut batch_size = 16usize;
    let mut n_train = 220usize;
    let mut n_test = 100usize;
    let mut seeds = vec![101u64, 202, 303, 404, 505];
    let mut lr = DEFAULT_LR_V51;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--depth" => {
                i += 1;
                depth = args.get(i).ok_or("--depth needs val")?.parse().map_err(|_| "bad depth")?;
            }
            "--width" => {
                i += 1;
                width = args.get(i).ok_or("--width needs val")?.parse().map_err(|_| "bad width")?;
            }
            "--rank" => {
                i += 1;
                rank = args.get(i).ok_or("--rank needs val")?.parse().map_err(|_| "bad rank")?;
            }
            "--epochs" => {
                i += 1;
                epochs = args.get(i).ok_or("--epochs needs val")?.parse().map_err(|_| "bad epochs")?;
            }
            "--batch-size" => {
                i += 1;
                batch_size = args.get(i).ok_or("--batch-size needs val")?.parse().map_err(|_| "bad bs")?;
            }
            "--n-train" => {
                i += 1;
                n_train = args.get(i).ok_or("--n-train needs val")?.parse().map_err(|_| "bad n-train")?;
            }
            "--n-test" => {
                i += 1;
                n_test = args.get(i).ok_or("--n-test needs val")?.parse().map_err(|_| "bad n-test")?;
            }
            "--seeds" => {
                i += 1;
                seeds = parse_csv_u64(args.get(i).ok_or("--seeds needs val")?)?;
            }
            "--lr" => {
                i += 1;
                lr = args.get(i).ok_or("--lr needs val")?.parse().map_err(|_| "bad lr")?;
            }
            other => return Err(format!("Unknown flag '{}'", other)),
        }
        i += 1;
    }

    let variants = ["hybrid_fixed4", "hybrid_auto_k10", "resnet_bp"];
    let datasets: Vec<(u64, Vec<_>, f64)> = seeds
        .iter()
        .map(|&s| {
            let ts = make_test2_10tasks(s, n_train, n_test);
            let lin = linear_baseline_accuracy(&ts[0].train, &ts[0].test, ts[0].dim, s);
            (s, ts, lin)
        })
        .collect();

    let mut jobs = Vec::new();
    for si in 0..seeds.len() {
        for vi in 0..variants.len() {
            jobs.push((si, vi));
        }
    }
    let n_jobs = jobs.len();
    let results: Mutex<Vec<Option<JsonVal>>> = Mutex::new(vec![None; n_jobs]);
    let cursor = AtomicUsize::new(0);
    let n_workers = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(4)
        .min(n_jobs.max(1));

    let ds_ref = &datasets;
    let jobs_ref = &jobs;
    let res_ref = &results;
    let cur_ref = &cursor;

    std::thread::scope(|s| {
        for _ in 0..n_workers {
            s.spawn(move || loop {
                let idx = cur_ref.fetch_add(1, Ordering::Relaxed);
                if idx >= n_jobs {
                    break;
                }
                let (si, vi) = jobs_ref[idx];
                let (seed, ref tasks, _) = ds_ref[si];
                let r = match variants[vi] {
                    "hybrid_fixed4" => run_continual_blind_eval(
                        "hybrid_fixed4",
                        tasks,
                        depth,
                        width,
                        rank,
                        4,
                        RouterMode::Auto,
                        epochs,
                        batch_size,
                        lr,
                        seed,
                    ),
                    "hybrid_auto_k10" => run_continual_blind_eval(
                        "hybrid_auto_k10",
                        tasks,
                        depth,
                        width,
                        rank,
                        10,
                        RouterMode::Auto,
                        epochs,
                        batch_size,
                        lr,
                        seed,
                    ),
                    "resnet_bp" => {
                        let mut net = ResNetBackprop::new(tasks[0].dim, depth, width, seed);
                        net.train_continual_eval(tasks, epochs, batch_size, 0.006, seed)
                    }
                    _ => unreachable!(),
                };
                res_ref.lock().unwrap()[idx] = Some(continual_to_json(&r));
            });
        }
    });

    let lin_mean = datasets.iter().map(|(_, _, l)| *l).sum::<f64>() / datasets.len().max(1) as f64;
    let runs: Vec<JsonVal> = results
        .into_inner()
        .unwrap()
        .into_iter()
        .map(|o| o.unwrap())
        .collect();

    let out = JsonVal::obj(vec![
        ("test", JsonVal::Str("test2_saturation_10tasks".to_string())),
        ("depth", JsonVal::Num(depth as f64)),
        ("lr", JsonVal::Num(lr as f64)),
        ("n_tasks", JsonVal::Num(10.0)),
        ("linear_baseline_acc", JsonVal::Num(lin_mean)),
        ("peak_rss_mb", JsonVal::Num(peak_rss_mb())),
        ("runs", JsonVal::Arr(runs)),
    ]);
    println!("{}", out.to_json_string());
    Ok(())
}

/// Test 3: Scalability at 100 tasks (BOTH 3A: 100 episodes over 16 recurring families with
/// bounded `K_max = 16` + reuse, AND 3B: 100 strictly distinct tasks with sparse growth!).
fn cmd_bench_test3(args: &[String]) -> Result<(), String> {
    let mut depth = 12usize;
    let mut width = 32usize;
    let mut rank = 6usize;
    let mut epochs_3a = 8usize;
    let mut epochs_3b = 18usize;
    let batch_size = 16usize;
    let mut n_train_3a = 140usize;
    let mut n_train_3b = 160usize;
    let mut n_test = 64usize;
    let mut seeds = vec![101u64, 202, 303];
    let mut lr = DEFAULT_LR_V51;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--depth" => {
                i += 1;
                depth = args.get(i).ok_or("--depth needs val")?.parse().map_err(|_| "bad depth")?;
            }
            "--width" => {
                i += 1;
                width = args.get(i).ok_or("--width needs val")?.parse().map_err(|_| "bad width")?;
            }
            "--rank" => {
                i += 1;
                rank = args.get(i).ok_or("--rank needs val")?.parse().map_err(|_| "bad rank")?;
            }
            "--epochs-3a" => {
                i += 1;
                epochs_3a = args.get(i).ok_or("--epochs-3a needs val")?.parse().map_err(|_| "bad ep3a")?;
            }
            "--epochs-3b" => {
                i += 1;
                epochs_3b = args.get(i).ok_or("--epochs-3b needs val")?.parse().map_err(|_| "bad ep3b")?;
            }
            "--n-train-3a" => {
                i += 1;
                n_train_3a = args.get(i).ok_or("--n-train-3a needs val")?.parse().map_err(|_| "bad nt3a")?;
            }
            "--n-train-3b" => {
                i += 1;
                n_train_3b = args.get(i).ok_or("--n-train-3b needs val")?.parse().map_err(|_| "bad nt3b")?;
            }
            "--n-test" => {
                i += 1;
                n_test = args.get(i).ok_or("--n-test needs val")?.parse().map_err(|_| "bad ntest")?;
            }
            "--seeds" => {
                i += 1;
                seeds = parse_csv_u64(args.get(i).ok_or("--seeds needs val")?)?;
            }
            "--lr" => {
                i += 1;
                lr = args.get(i).ok_or("--lr needs val")?.parse().map_err(|_| "bad lr")?;
            }
            other => return Err(format!("Unknown flag '{}'", other)),
        }
        i += 1;
    }

    // Sub-benchmark 3A: 100 episodes over 16 recurring latent regimes (parallelized across CPU cores!)
    let datasets_3a: Vec<_> = seeds
        .iter()
        .map(|&s| make_test3_recurring_100(s, 100, 16, n_train_3a, n_test))
        .collect();
    let variants_3a = [("hybrid_fixed4", 4usize), ("hybrid_auto_k16_reuse", 16usize)];
    let mut jobs_3a = Vec::new();
    for (si, &seed) in seeds.iter().enumerate() {
        for vi in 0..variants_3a.len() {
            jobs_3a.push((si, seed, vi));
        }
    }
    let n_jobs_3a = jobs_3a.len();
    let res_3a: Mutex<Vec<Option<JsonVal>>> = Mutex::new(vec![None; n_jobs_3a]);
    let cur_3a = AtomicUsize::new(0);
    let n_workers_3a = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(4)
        .min(n_jobs_3a.max(1));

    let ds3a_ref = &datasets_3a;
    let jobs3a_ref = &jobs_3a;
    let res3a_ref = &res_3a;
    let cur3a_ref = &cur_3a;

    std::thread::scope(|s| {
        for _ in 0..n_workers_3a {
            s.spawn(move || loop {
                let idx = cur3a_ref.fetch_add(1, Ordering::Relaxed);
                if idx >= n_jobs_3a {
                    break;
                }
                let (si, seed, vi) = jobs3a_ref[idx];
                let (vname, k_max) = variants_3a[vi];
                let (ref episodes, ref fam_evals) = ds3a_ref[si];
                let t0 = Instant::now();
                let mut net = HybridAuto::new(
                    episodes[0].dim,
                    depth,
                    width,
                    rank,
                    k_max,
                    RouterMode::Auto,
                    seed,
                );
                let mut rng = Rng::new(seed ^ 0x3A3A_5555);
                let mut fam_peak = vec![0.0f64; fam_evals.len()];
                let mut sample_off = 0usize;

                for ep_ds in episodes {
                    let mut order: Vec<usize> = (0..ep_ds.train.len()).collect();
                    for _e in 0..epochs_3a {
                        rng.shuffle(&mut order);
                        for chunk_idx in order.chunks(batch_size) {
                            let batch: Vec<BlindSample> =
                                chunk_idx.iter().map(|&i| ep_ds.train[i].clone()).collect();
                            net.base_lr = lr;
                            net.train_blind_batch(&batch, sample_off);
                            sample_off += batch.len();
                        }
                    }
                    let acc_now = net.evaluate_acc(&fam_evals[ep_ds.family_id].test);
                    if acc_now > fam_peak[ep_ds.family_id] {
                        fam_peak[ep_ds.family_id] = acc_now;
                    }
                }
                let fam_final: Vec<f64> = fam_evals
                    .iter()
                    .map(|f| net.evaluate_acc(&f.test))
                    .collect();
                let mean_final = fam_final.iter().sum::<f64>() / fam_final.len() as f64;
                let ret = fam_final
                    .iter()
                    .zip(fam_peak.iter())
                    .map(|(&f, &p)| f / p.max(0.01))
                    .sum::<f64>()
                    / fam_final.len() as f64;
                let bwt = fam_final
                    .iter()
                    .zip(fam_peak.iter())
                    .map(|(&f, &p)| f - p)
                    .sum::<f64>()
                    / fam_final.len() as f64;

                res3a_ref.lock().unwrap()[idx] = Some(JsonVal::obj(vec![
                    ("variant", JsonVal::Str(vname.to_string())),
                    ("seed", JsonVal::Num(seed as f64)),
                    ("n_episodes", JsonVal::Num(100.0)),
                    ("n_families", JsonVal::Num(16.0)),
                    ("k_max", JsonVal::Num(k_max as f64)),
                    ("compartments_used", JsonVal::Num(net.n_compartments() as f64)),
                    ("reuse_events", JsonVal::Num(net.detector.reuse_events as f64)),
                    ("mean_final_acc", JsonVal::Num(mean_final)),
                    ("retention_ratio", JsonVal::Num(ret)),
                    ("backward_transfer", JsonVal::Num(bwt)),
                    ("train_time_ms", JsonVal::Num(t0.elapsed().as_secs_f64() * 1000.0)),
                    ("peak_rss_mb", JsonVal::Num(peak_rss_mb())),
                ]));
            });
        }
    });

    let runs_3a: Vec<JsonVal> = res_3a
        .into_inner()
        .unwrap()
        .into_iter()
        .map(|o| o.unwrap())
        .collect();

    // Sub-benchmark 3B: 100 strictly distinct sequential tasks (hard capacity stress test!)
    let distinct_variants = [
        ("hybrid_fixed4", 4usize, rank),
        ("hybrid_auto_k16", 16usize, rank),
        ("hybrid_auto_sparse_k100", 100usize, 5usize),
    ];
    let mut jobs_3b = Vec::new();
    for (si, &seed) in seeds.iter().enumerate() {
        for vi in 0..distinct_variants.len() {
            jobs_3b.push((si, seed, vi));
        }
    }
    let datasets_3b: Vec<Vec<_>> = seeds
        .iter()
        .map(|&s| make_test3_distinct_100(s, 100, n_train_3b, n_test))
        .collect();

    let n_jobs = jobs_3b.len();
    let res_3b: Mutex<Vec<Option<JsonVal>>> = Mutex::new(vec![None; n_jobs]);
    let cur_3b = AtomicUsize::new(0);
    let n_workers = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(4)
        .min(n_jobs.max(1));

    let ds3b_ref = &datasets_3b;
    let jobs3b_ref = &jobs_3b;
    let res3b_ref = &res_3b;
    let cur3b_ref = &cur_3b;

    std::thread::scope(|s| {
        for _ in 0..n_workers {
            s.spawn(move || loop {
                let idx = cur3b_ref.fetch_add(1, Ordering::Relaxed);
                if idx >= n_jobs {
                    break;
                }
                let (si, seed, vi) = jobs3b_ref[idx];
                let (vname, k_max, r_use) = distinct_variants[vi];
                let tasks = &ds3b_ref[si];
                let r = run_continual_blind_eval(
                    vname,
                    tasks,
                    depth,
                    width,
                    r_use,
                    k_max,
                    RouterMode::Auto,
                    epochs_3b,
                    batch_size,
                    lr,
                    seed,
                );
                res3b_ref.lock().unwrap()[idx] = Some(JsonVal::obj(vec![
                    ("variant", JsonVal::Str(r.variant)),
                    ("seed", JsonVal::Num(r.seed as f64)),
                    ("n_tasks", JsonVal::Num(100.0)),
                    ("k_max", JsonVal::Num(k_max as f64)),
                    ("rank", JsonVal::Num(r_use as f64)),
                    ("compartments_used", JsonVal::Num(r.compartments_used as f64)),
                    ("reuse_events", JsonVal::Num(r.reuse_events as f64)),
                    ("detected_shifts", JsonVal::Num(r.detected_shifts as f64)),
                    ("cp_f1", JsonVal::Num(r.cp_f1)),
                    ("mean_final_acc", JsonVal::Num(r.mean_final_acc)),
                    ("retention_ratio", JsonVal::Num(r.retention_ratio)),
                    ("backward_transfer", JsonVal::Num(r.backward_transfer)),
                    ("init_fb_alignment", JsonVal::Num(r.init_fb_alignment)),
                    ("final_fb_alignment", JsonVal::Num(r.final_fb_alignment)),
                    ("train_time_ms", JsonVal::Num(r.train_time_ms)),
                    ("peak_rss_mb", JsonVal::Num(peak_rss_mb())),
                ]));
            });
        }
    });

    let runs_3b: Vec<JsonVal> = res_3b
        .into_inner()
        .unwrap()
        .into_iter()
        .map(|o| o.unwrap())
        .collect();

    let out = JsonVal::obj(vec![
        ("test", JsonVal::Str("test3_scalability_100tasks".to_string())),
        ("depth", JsonVal::Num(depth as f64)),
        ("lr", JsonVal::Num(lr as f64)),
        ("peak_rss_mb", JsonVal::Num(peak_rss_mb())),
        ("runs_3a_recurring_100episodes_16families", JsonVal::Arr(runs_3a)),
        ("runs_3b_distinct_100tasks", JsonVal::Arr(runs_3b)),
    ]);
    println!("{}", out.to_json_string());
    Ok(())
}

/// Test 4: Partial Interference — 50% shared, 50% inverted on the EXACT SAME input distribution `P(x)`!
/// Tracks epoch-by-epoch `shared_acc` (detecting transient collapse!), `conflict_acc`, and compares:
///   - `hybrid_auto_shunting` (Shunting Veto + Selective Metaplasticity)
///   - `hybrid_sin_shunting` (Metaplasticity only, no shunting veto)
///   - `hybrid_sin_meta_sin_shunt` (No shunting, no metaplasticity)
///   - `resnet_bp` (Exact Backprop + Adam)
fn cmd_bench_test4(args: &[String]) -> Result<(), String> {
    let mut depth = 12usize;
    let mut width = 32usize;
    let mut rank = 8usize;
    let mut epochs_a = 28usize;
    let mut epochs_b = 28usize;
    let batch_size = 16usize;
    let n_train_a = 360usize;
    let n_train_b = 360usize;
    let n_test_half = 120usize;
    let mut seeds = vec![101u64, 202, 303, 404, 505];
    let mut lr = DEFAULT_LR_V51;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--depth" => {
                i += 1;
                depth = args.get(i).ok_or("--depth needs val")?.parse().map_err(|_| "bad depth")?;
            }
            "--width" => {
                i += 1;
                width = args.get(i).ok_or("--width needs val")?.parse().map_err(|_| "bad width")?;
            }
            "--rank" => {
                i += 1;
                rank = args.get(i).ok_or("--rank needs val")?.parse().map_err(|_| "bad rank")?;
            }
            "--epochs-a" => {
                i += 1;
                epochs_a = args.get(i).ok_or("--epochs-a needs val")?.parse().map_err(|_| "bad epa")?;
            }
            "--epochs-b" => {
                i += 1;
                epochs_b = args.get(i).ok_or("--epochs-b needs val")?.parse().map_err(|_| "bad epb")?;
            }
            "--seeds" => {
                i += 1;
                seeds = parse_csv_u64(args.get(i).ok_or("--seeds needs val")?)?;
            }
            "--lr" => {
                i += 1;
                lr = args.get(i).ok_or("--lr needs val")?.parse().map_err(|_| "bad lr")?;
            }
            other => return Err(format!("Unknown flag '{}'", other)),
        }
        i += 1;
    }

    let variants = [
        "hybrid_auto_shunting",
        "hybrid_sin_shunting",
        "hybrid_sin_meta_sin_shunt",
        "resnet_bp",
    ];
    let pairs: Vec<(u64, _, f64)> = seeds
        .iter()
        .map(|&s| {
            let p = make_test4_partial_interference(s, n_train_a, n_train_b, n_test_half);
            let lin = linear_baseline_accuracy(&p.task_a_train, &p.task_a_test_shared, p.dim, s);
            (s, p, lin)
        })
        .collect();

    let mut jobs = Vec::new();
    for si in 0..seeds.len() {
        for vi in 0..variants.len() {
            jobs.push((si, vi));
        }
    }
    let n_jobs = jobs.len();
    let results: Mutex<Vec<Option<JsonVal>>> = Mutex::new(vec![None; n_jobs]);
    let cursor = AtomicUsize::new(0);
    let n_workers = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(4)
        .min(n_jobs.max(1));

    let pairs_ref = &pairs;
    let jobs_ref = &jobs;
    let res_ref = &results;
    let cur_ref = &cursor;

    std::thread::scope(|s| {
        for _ in 0..n_workers {
            s.spawn(move || loop {
                let idx = cur_ref.fetch_add(1, Ordering::Relaxed);
                if idx >= n_jobs {
                    break;
                }
                let (si, vi) = jobs_ref[idx];
                let (seed, ref pair, _) = pairs_ref[si];
                let vname = variants[vi];
                let t0 = Instant::now();
                let mut rng = Rng::new(seed ^ 0x4444_ABCD);

                let (
                    a_shared_peak,
                    a_conflict_peak,
                    b_shared_min,
                    b_shared_final,
                    b_conflict_final,
                    veto_splits,
                    comps_used,
                    shared_curve,
                    conflict_curve,
                ) = if vname == "resnet_bp" {
                    let mut net = ResNetBackprop::new(pair.dim, depth, width, seed);
                    net.train_samples(&pair.task_a_train, epochs_a, batch_size, 0.006, seed);
                    let a_sh = net.evaluate_acc(&pair.task_a_test_shared);
                    let a_co = net.evaluate_acc(&pair.task_a_test_conflict);

                    let mut sh_min = 1.0f64;
                    let mut sh_curve = Vec::with_capacity(epochs_b);
                    let mut co_curve = Vec::with_capacity(epochs_b);
                    for ep in 0..epochs_b {
                        net.train_samples(&pair.task_b_train, 1, batch_size, 0.005, seed + 100 + ep as u64);
                        let sh = net.evaluate_acc(&pair.task_b_test_shared);
                        let co = net.evaluate_acc(&pair.task_b_test_conflict);
                        if sh < sh_min {
                            sh_min = sh;
                        }
                        sh_curve.push(sh);
                        co_curve.push(co);
                    }
                    let b_sh = net.evaluate_acc(&pair.task_b_test_shared);
                    let b_co = net.evaluate_acc(&pair.task_b_test_conflict);
                    (a_sh, a_co, sh_min, b_sh, b_co, 0usize, 1usize, sh_curve, co_curve)
                } else {
                    let mode = match vname {
                        "hybrid_auto_shunting" => RouterMode::Auto,
                        "hybrid_sin_shunting" => RouterMode::NoShunt,
                        "hybrid_sin_meta_sin_shunt" => RouterMode::NoShuntNoMeta,
                        _ => unreachable!(),
                    };
                    let mut net = HybridAuto::new(pair.dim, depth, width, rank, 4, mode, seed);
                    let mut sample_off = 0usize;

                    // Phase A: learn Task A (0 ctx, 0 boundaries!)
                    let mut order_a: Vec<usize> = (0..pair.task_a_train.len()).collect();
                    for _ep in 0..epochs_a {
                        rng.shuffle(&mut order_a);
                        for chunk_idx in order_a.chunks(batch_size) {
                            let batch: Vec<BlindSample> =
                                chunk_idx.iter().map(|&idx| pair.task_a_train[idx].clone()).collect();
                            net.base_lr = lr;
                            net.train_blind_batch(&batch, sample_off);
                            sample_off += batch.len();
                        }
                    }
                    let a_sh = net.evaluate_acc(&pair.task_a_test_shared);
                    let a_co = net.evaluate_acc(&pair.task_a_test_conflict);

                    // For `NoShunt` ablation (metaplasticity ON, shunting OFF), consolidate Task A
                    // weights metaplastically without installing a shunting veto!
                    if mode == RouterMode::NoShunt {
                        net.consolidate_ablation_no_shunt();
                    }

                    // Phase B: Task B arrives seamlessly on the EXACT SAME input distribution (0 ctx!)
                    let mut sh_min = 1.0f64;
                    let mut sh_curve = Vec::with_capacity(epochs_b);
                    let mut co_curve = Vec::with_capacity(epochs_b);
                    let mut order_b: Vec<usize> = (0..pair.task_b_train.len()).collect();
                    for _ep in 0..epochs_b {
                        rng.shuffle(&mut order_b);
                        for chunk_idx in order_b.chunks(batch_size) {
                            let batch: Vec<BlindSample> =
                                chunk_idx.iter().map(|&idx| pair.task_b_train[idx].clone()).collect();
                            net.base_lr = lr;
                            net.train_blind_batch(&batch, sample_off);
                            sample_off += batch.len();
                        }
                        let sh = net.evaluate_acc(&pair.task_b_test_shared);
                        let co = net.evaluate_acc(&pair.task_b_test_conflict);
                        if sh < sh_min {
                            sh_min = sh;
                        }
                        sh_curve.push(sh);
                        co_curve.push(co);
                    }
                    let b_sh = net.evaluate_acc(&pair.task_b_test_shared);
                    let b_co = net.evaluate_acc(&pair.task_b_test_conflict);
                    (
                        a_sh,
                        a_co,
                        sh_min,
                        b_sh,
                        b_co,
                        net.detector.veto_split_count,
                        net.n_compartments(),
                        sh_curve,
                        co_curve,
                    )
                };

                let shared_drop_worst = (a_shared_peak - b_shared_min).max(0.0);
                let joint_b_final = 0.5 * (b_shared_final + b_conflict_final);
                res_ref.lock().unwrap()[idx] = Some(JsonVal::obj(vec![
                    ("variant", JsonVal::Str(vname.to_string())),
                    ("seed", JsonVal::Num(seed as f64)),
                    ("a_shared_peak", JsonVal::Num(a_shared_peak)),
                    ("a_conflict_peak", JsonVal::Num(a_conflict_peak)),
                    ("b_shared_min_during_adapt", JsonVal::Num(b_shared_min)),
                    ("b_shared_worst_drop", JsonVal::Num(shared_drop_worst)),
                    ("b_shared_final", JsonVal::Num(b_shared_final)),
                    ("b_conflict_final", JsonVal::Num(b_conflict_final)),
                    ("b_joint_final", JsonVal::Num(joint_b_final)),
                    ("veto_splits", JsonVal::Num(veto_splits as f64)),
                    ("compartments_used", JsonVal::Num(comps_used as f64)),
                    (
                        "shared_curve",
                        JsonVal::Arr(shared_curve.iter().map(|&v| JsonVal::Num(v)).collect()),
                    ),
                    (
                        "conflict_curve",
                        JsonVal::Arr(conflict_curve.iter().map(|&v| JsonVal::Num(v)).collect()),
                    ),
                    ("train_time_ms", JsonVal::Num(t0.elapsed().as_secs_f64() * 1000.0)),
                ]));
            });
        }
    });

    let lin_mean = pairs.iter().map(|(_, _, l)| *l).sum::<f64>() / pairs.len().max(1) as f64;
    let runs: Vec<JsonVal> = results
        .into_inner()
        .unwrap()
        .into_iter()
        .map(|o| o.unwrap())
        .collect();

    let out = JsonVal::obj(vec![
        ("test", JsonVal::Str("test4_partial_interference".to_string())),
        ("depth", JsonVal::Num(depth as f64)),
        ("lr", JsonVal::Num(lr as f64)),
        ("linear_baseline_acc", JsonVal::Num(lin_mean)),
        ("peak_rss_mb", JsonVal::Num(peak_rss_mb())),
        ("runs", JsonVal::Arr(runs)),
    ]);
    println!("{}", out.to_json_string());
    Ok(())
}

/// Test 5: Positive Transfer — Few-shot Task B (0% label agreement with Task A, 0% linear baseline)
/// comparing paired `Hybrid-Auto (Pretrained on A -> B, 0 ctx)` vs `Hybrid-Auto (Scratch -> B, 0 ctx)`!
fn cmd_bench_test5(args: &[String]) -> Result<(), String> {
    let mut depth = 12usize;
    let mut width = 32usize;
    let mut rank = 8usize;
    let mut epochs_a = 34usize;
    let mut epochs_b = 26usize;
    let batch_size = 16usize;
    let n_train_a = 560usize;
    let n_test_a = 200usize;
    let mut n_train_b = 96usize;
    let n_test_b = 240usize;
    let mut seeds = vec![101u64, 202, 303, 404, 505, 617, 733, 887, 941, 1069];
    let mut lr = DEFAULT_LR_V51;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--depth" => {
                i += 1;
                depth = args.get(i).ok_or("--depth needs val")?.parse().map_err(|_| "bad depth")?;
            }
            "--width" => {
                i += 1;
                width = args.get(i).ok_or("--width needs val")?.parse().map_err(|_| "bad width")?;
            }
            "--rank" => {
                i += 1;
                rank = args.get(i).ok_or("--rank needs val")?.parse().map_err(|_| "bad rank")?;
            }
            "--epochs-a" => {
                i += 1;
                epochs_a = args.get(i).ok_or("--epochs-a needs val")?.parse().map_err(|_| "bad epa")?;
            }
            "--epochs-b" => {
                i += 1;
                epochs_b = args.get(i).ok_or("--epochs-b needs val")?.parse().map_err(|_| "bad epb")?;
            }
            "--n-train-b" => {
                i += 1;
                n_train_b = args.get(i).ok_or("--n-train-b needs val")?.parse().map_err(|_| "bad ntb")?;
            }
            "--seeds" => {
                i += 1;
                seeds = parse_csv_u64(args.get(i).ok_or("--seeds needs val")?)?;
            }
            "--lr" => {
                i += 1;
                lr = args.get(i).ok_or("--lr needs val")?.parse().map_err(|_| "bad lr")?;
            }
            other => return Err(format!("Unknown flag '{}'", other)),
        }
        i += 1;
    }

    let pairs: Vec<(u64, _, f64, f64)> = seeds
        .iter()
        .map(|&s| {
            let tp = make_test5_positive_transfer(s, n_train_a, n_test_a, n_train_b, n_test_b);
            let lin_a = linear_baseline_accuracy(&tp.task_a.train, &tp.task_a.test, tp.dim, s);
            let lin_b = linear_baseline_accuracy(
                &tp.task_b_fewshot.train,
                &tp.task_b_fewshot.test,
                tp.dim,
                s ^ 0xBB,
            );
            (s, tp, lin_a, lin_b)
        })
        .collect();

    let n_jobs = pairs.len();
    let results: Mutex<Vec<Option<JsonVal>>> = Mutex::new(vec![None; n_jobs]);
    let cursor = AtomicUsize::new(0);
    let n_workers = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(4)
        .min(n_jobs.max(1));

    let pairs_ref = &pairs;
    let res_ref = &results;
    let cur_ref = &cursor;

    std::thread::scope(|s| {
        for _ in 0..n_workers {
            s.spawn(move || loop {
                let idx = cur_ref.fetch_add(1, Ordering::Relaxed);
                if idx >= n_jobs {
                    break;
                }
                let (seed, ref tp, lin_a, lin_b) = pairs_ref[idx];
                let t0 = Instant::now();

                // Arm 1: `Hybrid-Auto` FROM SCRATCH on few-shot Task B (0 ctx!)
                let mut net_scratch =
                    HybridAuto::new(tp.dim, depth, width, rank, 4, RouterMode::Auto, seed);
                let mut rng_s = Rng::new(seed ^ 0x5C4A_7C40);
                let mut ord_b: Vec<usize> = (0..tp.task_b_fewshot.train.len()).collect();
                let mut off_s = 0usize;
                for _ep in 0..epochs_b {
                    rng_s.shuffle(&mut ord_b);
                    for chunk_idx in ord_b.chunks(batch_size) {
                        let batch: Vec<BlindSample> = chunk_idx
                            .iter()
                            .map(|&i| tp.task_b_fewshot.train[i].clone())
                            .collect();
                        net_scratch.base_lr = lr;
                        net_scratch.train_blind_batch(&batch, off_s);
                        off_s += batch.len();
                    }
                }
                let scratch_b_acc = net_scratch.evaluate_acc(&tp.task_b_fewshot.test);

                // Arm 2: `Hybrid-Auto` PRETRAINED on Task A -> few-shot Task B (0 ctx, 0 boundaries!)
                let mut net_pre =
                    HybridAuto::new(tp.dim, depth, width, rank, 4, RouterMode::Auto, seed);
                let mut rng_p = Rng::new(seed ^ 0x94E7_0001);
                let mut ord_a: Vec<usize> = (0..tp.task_a.train.len()).collect();
                let mut off_p = 0usize;
                for _ep in 0..epochs_a {
                    rng_p.shuffle(&mut ord_a);
                    for chunk_idx in ord_a.chunks(batch_size) {
                        let batch: Vec<BlindSample> =
                            chunk_idx.iter().map(|&i| tp.task_a.train[i].clone()).collect();
                        net_pre.base_lr = lr;
                        net_pre.train_blind_batch(&batch, off_p);
                        off_p += batch.len();
                    }
                }
                let pre_a_peak = net_pre.evaluate_acc(&tp.task_a.test);

                let mut rng_pb = Rng::new(seed ^ 0x5C4A_7C40);
                let mut ord_pb: Vec<usize> = (0..tp.task_b_fewshot.train.len()).collect();
                for _ep in 0..epochs_b {
                    rng_pb.shuffle(&mut ord_pb);
                    for chunk_idx in ord_pb.chunks(batch_size) {
                        let batch: Vec<BlindSample> = chunk_idx
                            .iter()
                            .map(|&i| tp.task_b_fewshot.train[i].clone())
                            .collect();
                        net_pre.base_lr = lr;
                        net_pre.train_blind_batch(&batch, off_p);
                        off_p += batch.len();
                    }
                }
                let pre_b_acc = net_pre.evaluate_acc(&tp.task_b_fewshot.test);
                let pre_a_final = net_pre.evaluate_acc(&tp.task_a.test);
                let transfer_delta = pre_b_acc - scratch_b_acc;

                res_ref.lock().unwrap()[idx] = Some(JsonVal::obj(vec![
                    ("seed", JsonVal::Num(seed as f64)),
                    ("scratch_b_acc", JsonVal::Num(scratch_b_acc)),
                    ("pretrained_b_acc", JsonVal::Num(pre_b_acc)),
                    ("transfer_delta", JsonVal::Num(transfer_delta)),
                    ("pretrained_a_peak", JsonVal::Num(pre_a_peak)),
                    ("pretrained_a_final", JsonVal::Num(pre_a_final)),
                    (
                        "pretrained_a_retention",
                        JsonVal::Num(pre_a_final / pre_a_peak.max(0.01)),
                    ),
                    ("trunk_frozen", JsonVal::Bool(net_pre.trunk_frozen)),
                    ("compartments_used", JsonVal::Num(net_pre.n_compartments() as f64)),
                    ("label_agreement_ab", JsonVal::Num(tp.empirical_label_agreement)),
                    ("lin_a", JsonVal::Num(lin_a)),
                    ("lin_b", JsonVal::Num(lin_b)),
                    ("train_time_ms", JsonVal::Num(t0.elapsed().as_secs_f64() * 1000.0)),
                ]));
            });
        }
    });

    let runs: Vec<JsonVal> = results
        .into_inner()
        .unwrap()
        .into_iter()
        .map(|o| o.unwrap())
        .collect();

    let out = JsonVal::obj(vec![
        ("test", JsonVal::Str("test5_positive_transfer".to_string())),
        ("depth", JsonVal::Num(depth as f64)),
        ("lr", JsonVal::Num(lr as f64)),
        ("n_train_a", JsonVal::Num(n_train_a as f64)),
        ("n_train_b_fewshot", JsonVal::Num(n_train_b as f64)),
        ("peak_rss_mb", JsonVal::Num(peak_rss_mb())),
        ("runs", JsonVal::Arr(runs)),
    ]);
    println!("{}", out.to_json_string());
    Ok(())
}

/// Persistent JSON-lines session server for `MotorContinuoAutonomo` (`v51-integrador`).
fn cmd_serve(args: &[String]) -> Result<(), String> {
    let mut dim = 16usize;
    let mut depth = 12usize;
    let mut width = 32usize;
    let mut rank = 8usize;
    let mut k_max = 16usize;
    let mut lr = DEFAULT_LR_V51;
    let mut seed = 101u64;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--dim" => {
                i += 1;
                dim = args.get(i).ok_or("--dim")?.parse().map_err(|_| "bad dim")?;
            }
            "--depth" => {
                i += 1;
                depth = args.get(i).ok_or("--depth")?.parse().map_err(|_| "bad depth")?;
            }
            "--width" => {
                i += 1;
                width = args.get(i).ok_or("--width")?.parse().map_err(|_| "bad width")?;
            }
            "--rank" => {
                i += 1;
                rank = args.get(i).ok_or("--rank")?.parse().map_err(|_| "bad rank")?;
            }
            "--k-max" => {
                i += 1;
                k_max = args.get(i).ok_or("--k-max")?.parse().map_err(|_| "bad k-max")?;
            }
            "--lr" => {
                i += 1;
                lr = args.get(i).ok_or("--lr")?.parse().map_err(|_| "bad lr")?;
            }
            "--seed" => {
                i += 1;
                seed = args.get(i).ok_or("--seed")?.parse().map_err(|_| "bad seed")?;
            }
            other => return Err(format!("Unknown serve flag '{}'", other)),
        }
        i += 1;
    }

    let mut net = HybridAuto::new(dim, depth, width, rank, k_max, RouterMode::Auto, seed);
    net.base_lr = lr;

    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out_w = io::BufWriter::new(stdout.lock());

    let parse_vec_x = |val: &JsonVal, d: usize| -> Result<Vec<f32>, String> {
        let arr = val
            .get("x")
            .and_then(|v| v.as_arr())
            .ok_or_else(|| "Missing 'x' array".to_string())?;
        let mut x = vec![0.0f32; d];
        for (j, item) in arr.iter().take(d).enumerate() {
            x[j] = item.as_f64().ok_or("Non-numeric entry in x")? as f32;
        }
        Ok(x)
    };

    for line_res in stdin.lock().lines() {
        let line = line_res.map_err(|e| format!("stdin read error: {}", e))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req = match parse_json(trimmed) {
            Ok(v) => v,
            Err(e) => {
                let err = JsonVal::obj(vec![("ok", JsonVal::Bool(false)), ("error", JsonVal::Str(e))]);
                let _ = writeln!(out_w, "{}", err.to_json_string());
                let _ = out_w.flush();
                continue;
            }
        };
        let cmd = req.get("cmd").and_then(|v| v.as_str()).unwrap_or("");
        let resp = match cmd {
            "quit" => {
                let ok = JsonVal::obj(vec![("ok", JsonVal::Bool(true)), ("bye", JsonVal::Bool(true))]);
                let _ = writeln!(out_w, "{}", ok.to_json_string());
                let _ = out_w.flush();
                break;
            }
            "predict" => match parse_vec_x(&req, net.dim) {
                Ok(x) => {
                    let info = net.predict_info(&x);
                    JsonVal::obj(vec![
                        ("ok", JsonVal::Bool(true)),
                        ("pred", JsonVal::Num(info.pred as f64)),
                        (
                            "probs",
                            JsonVal::Arr(info.probs.iter().map(|&p| JsonVal::Num(p as f64)).collect()),
                        ),
                        ("compartimento", JsonVal::Num(info.compartment as f64)),
                        ("nll", JsonVal::Num(info.nll as f64)),
                        ("veto_activo", JsonVal::Bool(info.veto_active)),
                        ("zero_ctx", JsonVal::Bool(true)),
                    ])
                }
                Err(e) => JsonVal::obj(vec![("ok", JsonVal::Bool(false)), ("error", JsonVal::Str(e))]),
            },
            "step" => match parse_vec_x(&req, net.dim) {
                Ok(x) => {
                    let y = req.get("y").and_then(|v| v.as_usize());
                    let info = net.observe_single(x, y);
                    JsonVal::obj(vec![
                        ("ok", JsonVal::Bool(true)),
                        ("pred", JsonVal::Num(info.pred as f64)),
                        (
                            "probs",
                            JsonVal::Arr(info.probs.iter().map(|&p| JsonVal::Num(p as f64)).collect()),
                        ),
                        ("compartimento", JsonVal::Num(info.compartment as f64)),
                        ("nll", JsonVal::Num(info.nll as f64)),
                        ("veto_activo", JsonVal::Bool(info.veto_active)),
                        ("e_nov", JsonVal::Num(net.detector.e_nov.r_val)),
                        ("e_err", JsonVal::Num(net.detector.e_err.r_val)),
                        ("compartimentos_activos", JsonVal::Num(net.n_compartments() as f64)),
                        ("zero_ctx", JsonVal::Bool(true)),
                    ])
                }
                Err(e) => JsonVal::obj(vec![("ok", JsonVal::Bool(false)), ("error", JsonVal::Str(e))]),
            },
            "train_batch" => {
                let mut samples = Vec::new();
                let mut parse_err = None;
                if let Some(arr) = req.get("samples").and_then(|v| v.as_arr()) {
                    for item in arr {
                        match (
                            parse_vec_x(item, net.dim),
                            item.get("y").and_then(|v| v.as_usize()),
                        ) {
                            (Ok(x), Some(y)) => samples.push(BlindSample { x, y: y % 4 }),
                            _ => {
                                parse_err = Some("Each sample needs numeric 'x' and integer 'y'".to_string());
                                break;
                            }
                        }
                    }
                } else {
                    parse_err = Some("Missing 'samples' array".to_string());
                }
                if let Some(e) = parse_err {
                    JsonVal::obj(vec![("ok", JsonVal::Bool(false)), ("error", JsonVal::Str(e))])
                } else {
                    let bs = req.get("batch_size").and_then(|v| v.as_usize()).unwrap_or(16);
                    let epochs = req.get("epochs").and_then(|v| v.as_usize()).unwrap_or(1);
                    let mut rng = Rng::new(seed ^ (net.total_train_steps as u64 + 17));
                    for _ in 0..epochs {
                        rng.shuffle(&mut samples);
                        net.train_blind_stream(&samples, bs, net.base_lr);
                    }
                    JsonVal::obj(vec![
                        ("ok", JsonVal::Bool(true)),
                        ("samples_processed", JsonVal::Num((samples.len() * epochs) as f64)),
                        ("compartimentos_activos", JsonVal::Num(net.n_compartments() as f64)),
                        ("cambios_detectados", JsonVal::Num(net.detector.detected_shifts.len() as f64)),
                        ("vetos_shunting", JsonVal::Num(net.detector.veto_split_count as f64)),
                        ("reutilizaciones", JsonVal::Num(net.detector.reuse_events as f64)),
                    ])
                }
            }
            "status" => JsonVal::obj(vec![
                ("ok", JsonVal::Bool(true)),
                ("dim", JsonVal::Num(net.dim as f64)),
                ("depth", JsonVal::Num(net.depth as f64)),
                ("width", JsonVal::Num(net.width as f64)),
                ("rank", JsonVal::Num(net.rank as f64)),
                ("lr", JsonVal::Num(net.base_lr as f64)),
                ("k_max", JsonVal::Num(net.k_max as f64)),
                ("compartimentos_activos", JsonVal::Num(net.n_compartments() as f64)),
                ("atp_usado", JsonVal::Num(net.n_compartments() as f64)),
                ("cambios_detectados", JsonVal::Num(net.detector.detected_shifts.len() as f64)),
                ("reutilizaciones", JsonVal::Num(net.detector.reuse_events as f64)),
                ("vetos_shunting", JsonVal::Num(net.detector.veto_split_count as f64)),
                ("tronco_congelado", JsonVal::Bool(net.trunk_frozen)),
                ("muestras_vistas", JsonVal::Num(net.detector.total_samples_seen as f64)),
                ("stream_cursor", JsonVal::Num(net.stream_cursor as f64)),
                ("e_nov", JsonVal::Num(net.detector.e_nov.r_val)),
                ("e_err", JsonVal::Num(net.detector.e_err.r_val)),
                ("fb_alignment", JsonVal::Num(net.mean_feedback_alignment())),
                ("zero_ctx", JsonVal::Bool(true)),
                ("zero_wt", JsonVal::Bool(true)),
                ("zero_backprop", JsonVal::Bool(true)),
                ("peak_rss_mb", JsonVal::Num(peak_rss_mb())),
            ]),
            "reset" | "forget" => {
                let new_seed = req.get("seed").and_then(|v| v.as_u64());
                net.reset_clean(new_seed);
                JsonVal::obj(vec![
                    ("ok", JsonVal::Bool(true)),
                    ("residuos", JsonVal::Num(0.0)),
                    ("compartimentos_activos", JsonVal::Num(net.n_compartments() as f64)),
                    ("muestras_vistas", JsonVal::Num(0.0)),
                ])
            }
            other => JsonVal::obj(vec![
                ("ok", JsonVal::Bool(false)),
                ("error", JsonVal::Str(format!("Unknown command '{}'", other))),
            ]),
        };
        let _ = writeln!(out_w, "{}", resp.to_json_string());
        let _ = out_w.flush();
    }
    Ok(())
}

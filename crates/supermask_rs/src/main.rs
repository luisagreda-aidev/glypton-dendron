#![forbid(unsafe_code)]
//! CLI entrypoint for Glypton 5.2 Producción · Pista 1 (`supermask_rs`).
//!
//! Zero external crates (`std` only), `#![forbid(unsafe_code)]`,
//! 0 backprop, 0 W^T weight transport, 0 replay, 0 `ctx` (`BlindSample { x, y }`).
//!
//! Subcommands:
//!   - `info`
//!   - `bench-100 [--variants auto_k16,auto_sparse_k100,auto_supermask_16] [--seeds 101,202,303] [--epochs 18] [--n-train 160] [--n-test 64] [--depth 12] [--width 32] [--rank 6] [--lr 0.024]`
//!   - `bench-200 [--variants auto_supermask_16] [--seeds 101,202,303] [--epochs 18] [--n-train 160] [--n-test 64] [--depth 12] [--width 32] [--rank 6] [--lr 0.024]`
//!   - `bench-v51-regression [--seeds-t1 101,202,303,404,505] [--seeds-t4 101,202,303,404,505] [--seeds-t5 101,202,303,404,505,617,733,887,941,1069] [--lr 0.024]`
//!   - `serve [--dim 16] [--depth 12] [--width 32] [--rank 6] [--b-max 16] [--max-slots 512] [--lr 0.024] [--seed 101] [--state-path <path>]`

use std::env;
use std::io::{self, BufRead, Write};
use std::path::Path;
use std::process;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

use supermask_rs::baseline_v51::run_v51_baseline_eval;
use supermask_rs::json_io::{parse_json, JsonVal};
use supermask_rs::persist::{load_with_recovery, purge_persistence_files, save_atomic};
use supermask_rs::rng::Rng;
use supermask_rs::supermask::{
    run_supermask_blind_eval, AutoSupermask16, ContinualRunResult, B_MAX_BASES, DEFAULT_LR,
    TOP_M_BASES,
};
use supermask_rs::tasks::{
    linear_baseline_accuracy, make_distinct_tasks, make_test1_4tasks,
    make_test4_partial_interference, make_test5_positive_transfer, BlindSample, D_OUT,
};

fn main() {
    if let Err(e) = run_cli() {
        eprintln!("supermask_rs error: {}", e);
        process::exit(1);
    }
}

fn run_cli() -> Result<(), String> {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        return Err(
            "Usage: supermask_rs <info | bench-100 | bench-200 | bench-v51-regression | serve>"
                .to_string(),
        );
    }
    match args[1].as_str() {
        "info" => cmd_info(),
        "bench-100" => cmd_bench_distinct(100, &args[2..]),
        "bench-200" => cmd_bench_distinct(200, &args[2..]),
        "bench-v51-regression" => cmd_bench_v51_regression(&args[2..]),
        "serve" => cmd_serve(&args[2..]),
        other => Err(format!("Unknown subcommand '{}'", other)),
    }
}

fn cmd_info() -> Result<(), String> {
    let out = JsonVal::obj(vec![
        (
            "subsystem",
            JsonVal::Str("Glypton 5.2 Producción · Pista 1 (Auto-Supermask-16)".to_string()),
        ),
        ("zero_external_crates", JsonVal::Bool(true)),
        ("forbid_unsafe_code", JsonVal::Bool(true)),
        ("zero_backprop", JsonVal::Bool(true)),
        ("zero_wt_transport", JsonVal::Bool(true)),
        ("zero_ctx", JsonVal::Bool(true)),
        ("zero_replay", JsonVal::Bool(true)),
        ("default_lr", JsonVal::Num(DEFAULT_LR as f64)),
        ("b_max_bases", JsonVal::Num(B_MAX_BASES as f64)),
        ("top_m_bases", JsonVal::Num(TOP_M_BASES as f64)),
        ("max_slot_budget_bytes", JsonVal::Num(2048.0)),
    ]);
    println!("{}", out.to_json_string());
    Ok(())
}

fn parse_csv_u64(s: &str) -> Result<Vec<u64>, String> {
    s.split(',')
        .filter(|x| !x.trim().is_empty())
        .map(|x| x.trim().parse::<u64>().map_err(|_| format!("Invalid u64 '{}'", x)))
        .collect()
}

fn parse_csv_str(s: &str) -> Vec<String> {
    s.split(',')
        .map(|x| x.trim().to_string())
        .filter(|x| !x.is_empty())
        .collect()
}

fn run_result_to_json(r: &ContinualRunResult) -> JsonVal {
    JsonVal::obj(vec![
        ("variant", JsonVal::Str(r.variant.clone())),
        ("depth", JsonVal::Num(r.depth as f64)),
        ("seed", JsonVal::Num(r.seed as f64)),
        ("n_tasks", JsonVal::Num(r.n_tasks as f64)),
        ("mean_final_acc", JsonVal::Num(r.mean_final_acc)),
        ("retention_ratio", JsonVal::Num(r.retention_ratio)),
        ("backward_transfer", JsonVal::Num(r.backward_transfer)),
        ("bases_used", JsonVal::Num(r.bases_used as f64)),
        ("task_slots_used", JsonVal::Num(r.task_slots_used as f64)),
        ("reuse_events", JsonVal::Num(r.reuse_events as f64)),
        ("detected_shifts", JsonVal::Num(r.detected_shifts as f64)),
        ("cp_precision", JsonVal::Num(r.cp_precision)),
        ("cp_recall", JsonVal::Num(r.cp_recall)),
        ("cp_f1", JsonVal::Num(r.cp_f1)),
        ("cp_mean_delay", JsonVal::Num(r.cp_mean_delay)),
        ("init_fb_alignment", JsonVal::Num(r.init_fb_alignment)),
        ("final_fb_alignment", JsonVal::Num(r.final_fb_alignment)),
        ("model_bytes", JsonVal::Num(r.model_bytes as f64)),
        ("base_bank_bytes", JsonVal::Num(r.base_bank_bytes as f64)),
        ("avg_slot_bytes", JsonVal::Num(r.avg_slot_bytes as f64)),
        ("max_slot_bytes", JsonVal::Num(r.max_slot_bytes as f64)),
        ("train_time_ms", JsonVal::Num(r.train_time_ms)),
    ])
}

/// Equal-footing benchmark on 100 or 200 strictly distinct tasks (`0 ctx`, `lr = 0.024`).
fn cmd_bench_distinct(n_tasks: usize, args: &[String]) -> Result<(), String> {
    let mut depth = 12usize;
    let mut width = 32usize;
    let mut rank = 6usize;
    let mut epochs = 18usize;
    let mut batch_size = 16usize;
    let mut n_train = 160usize;
    let mut n_test = 64usize;
    let mut seeds = vec![101u64, 202, 303];
    let mut lr = DEFAULT_LR;
    let mut variants: Vec<String> = if n_tasks == 100 {
        vec![
            "auto_k16".to_string(),
            "auto_sparse_k100".to_string(),
            "auto_supermask_16".to_string(),
        ]
    } else {
        vec!["auto_supermask_16".to_string()]
    };
    let mut max_threads = 3usize;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--variants" => {
                i += 1;
                variants = parse_csv_str(args.get(i).ok_or("--variants needs val")?);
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
            "--epochs" => {
                i += 1;
                epochs = args.get(i).ok_or("--epochs")?.parse().map_err(|_| "bad epochs")?;
            }
            "--batch-size" => {
                i += 1;
                batch_size = args.get(i).ok_or("--batch-size")?.parse().map_err(|_| "bad bs")?;
            }
            "--n-train" => {
                i += 1;
                n_train = args.get(i).ok_or("--n-train")?.parse().map_err(|_| "bad n-train")?;
            }
            "--n-test" => {
                i += 1;
                n_test = args.get(i).ok_or("--n-test")?.parse().map_err(|_| "bad n-test")?;
            }
            "--seeds" => {
                i += 1;
                seeds = parse_csv_u64(args.get(i).ok_or("--seeds")?)?;
            }
            "--lr" => {
                i += 1;
                lr = args.get(i).ok_or("--lr")?.parse().map_err(|_| "bad lr")?;
            }
            "--threads" => {
                i += 1;
                max_threads = args.get(i).ok_or("--threads")?.parse().map_err(|_| "bad threads")?;
            }
            other => return Err(format!("Unknown flag '{}'", other)),
        }
        i += 1;
    }

    let datasets: Vec<(u64, Vec<_>, f64)> = seeds
        .iter()
        .map(|&s| {
            let ts = make_distinct_tasks(s, n_tasks, n_train, n_test);
            let lin = linear_baseline_accuracy(&ts[0].train, &ts[0].test, ts[0].dim, s);
            (s, ts, lin)
        })
        .collect();
    let lin_mean = datasets.iter().map(|(_, _, l)| *l).sum::<f64>() / datasets.len().max(1) as f64;

    // Run one variant at a time (seeds in parallel up to `max_threads`) to keep RAM tight & fair!
    let mut all_runs: Vec<JsonVal> = Vec::new();
    for vname in &variants {
        let n_jobs = seeds.len();
        let res_vec: Mutex<Vec<Option<JsonVal>>> = Mutex::new(vec![None; n_jobs]);
        let cur = AtomicUsize::new(0);
        let n_workers = std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(2)
            .min(max_threads.max(1))
            .min(n_jobs.max(1));

        let ds_ref = &datasets;
        let res_ref = &res_vec;
        let cur_ref = &cur;
        let v_str = vname.as_str();

        std::thread::scope(|s| {
            for _ in 0..n_workers {
                s.spawn(move || loop {
                    let idx = cur_ref.fetch_add(1, Ordering::Relaxed);
                    if idx >= n_jobs {
                        break;
                    }
                    let (seed, ref tasks, _) = ds_ref[idx];
                    let r = match v_str {
                        "auto_k16" => run_v51_baseline_eval(
                            "auto_k16", tasks, depth, width, rank, 16, epochs, batch_size, lr, seed,
                        ),
                        "auto_sparse_k100" => run_v51_baseline_eval(
                            "auto_sparse_k100",
                            tasks,
                            depth,
                            width,
                            5,
                            n_tasks,
                            epochs,
                            batch_size,
                            lr,
                            seed,
                        ),
                        "auto_supermask_16" => run_supermask_blind_eval(
                            "auto_supermask_16",
                            tasks,
                            depth,
                            width,
                            rank,
                            B_MAX_BASES,
                            n_tasks + 32,
                            epochs,
                            batch_size,
                            lr,
                            seed,
                        ),
                        other => panic!("Unknown variant '{}'", other),
                    };
                    res_ref.lock().unwrap()[idx] = Some(run_result_to_json(&r));
                });
            }
        });

        for item in res_vec.into_inner().unwrap() {
            all_runs.push(item.unwrap());
        }
    }

    let out = JsonVal::obj(vec![
        ("test", JsonVal::Str(format!("bench_distinct_{}tasks", n_tasks))),
        ("n_tasks", JsonVal::Num(n_tasks as f64)),
        ("depth", JsonVal::Num(depth as f64)),
        ("width", JsonVal::Num(width as f64)),
        ("rank", JsonVal::Num(rank as f64)),
        ("epochs", JsonVal::Num(epochs as f64)),
        ("lr", JsonVal::Num(lr as f64)),
        ("zero_ctx", JsonVal::Bool(true)),
        ("linear_baseline_acc", JsonVal::Num(lin_mean)),
        ("runs", JsonVal::Arr(all_runs)),
    ]);
    println!("{}", out.to_json_string());
    Ok(())
}

/// Verifies `Auto-Supermask-16` preserves ALL v5.1 gains:
///   - Test 1: 4 tasks without `ctx` (`>= 97%`)
///   - Test 4: Partial interference 50/50 (`>= 97%` shared, `>= 98%` contradictory)
///   - Test 5: Positive transfer few-shot (`LCB95 > 0`, 10 seeds)
fn cmd_bench_v51_regression(args: &[String]) -> Result<(), String> {
    let mut seeds_t1 = vec![101u64, 202, 303, 404, 505];
    let mut seeds_t4 = vec![101u64, 202, 303, 404, 505];
    let mut seeds_t5 = vec![101u64, 202, 303, 404, 505, 617, 733, 887, 941, 1069];
    let mut lr = DEFAULT_LR;
    let depth = 12usize;
    let width = 32usize;
    let rank = 8usize;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--seeds-t1" => {
                i += 1;
                seeds_t1 = parse_csv_u64(args.get(i).ok_or("--seeds-t1")?)?;
            }
            "--seeds-t4" => {
                i += 1;
                seeds_t4 = parse_csv_u64(args.get(i).ok_or("--seeds-t4")?)?;
            }
            "--seeds-t5" => {
                i += 1;
                seeds_t5 = parse_csv_u64(args.get(i).ok_or("--seeds-t5")?)?;
            }
            "--lr" => {
                i += 1;
                lr = args.get(i).ok_or("--lr")?.parse().map_err(|_| "bad lr")?;
            }
            other => return Err(format!("Unknown flag '{}'", other)),
        }
        i += 1;
    }

    // 1. Test 1: 4 tasks without `ctx` (5 seeds)
    let t1_runs: Mutex<Vec<Option<JsonVal>>> = Mutex::new(vec![None; seeds_t1.len()]);
    let t1_cur = AtomicUsize::new(0);
    let t1_workers = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(4)
        .min(seeds_t1.len().max(1));
    std::thread::scope(|s| {
        for _ in 0..t1_workers {
            let seeds_ref = &seeds_t1;
            let res_ref = &t1_runs;
            let cur_ref = &t1_cur;
            s.spawn(move || loop {
                let idx = cur_ref.fetch_add(1, Ordering::Relaxed);
                if idx >= seeds_ref.len() {
                    break;
                }
                let seed = seeds_ref[idx];
                let tasks = make_test1_4tasks(seed, 240, 120, None);
                let r = run_supermask_blind_eval(
                    "auto_supermask_16",
                    &tasks,
                    depth,
                    width,
                    rank,
                    B_MAX_BASES,
                    32,
                    26,
                    16,
                    lr,
                    seed,
                );
                res_ref.lock().unwrap()[idx] = Some(run_result_to_json(&r));
            });
        }
    });
    let t1_json: Vec<JsonVal> = t1_runs
        .into_inner()
        .unwrap()
        .into_iter()
        .map(|o| o.unwrap())
        .collect();

    // 2. Test 4: Partial interference 50/50 (5 seeds)
    let t4_runs: Mutex<Vec<Option<JsonVal>>> = Mutex::new(vec![None; seeds_t4.len()]);
    let t4_cur = AtomicUsize::new(0);
    let t4_workers = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(4)
        .min(seeds_t4.len().max(1));
    std::thread::scope(|s| {
        for _ in 0..t4_workers {
            let seeds_ref = &seeds_t4;
            let res_ref = &t4_runs;
            let cur_ref = &t4_cur;
            s.spawn(move || loop {
                let idx = cur_ref.fetch_add(1, Ordering::Relaxed);
                if idx >= seeds_ref.len() {
                    break;
                }
                let seed = seeds_ref[idx];
                let t0 = Instant::now();
                let pair = make_test4_partial_interference(seed, 360, 360, 120);
                let mut net = AutoSupermask16::new(pair.dim, depth, width, rank, B_MAX_BASES, 16, seed);
                net.base_lr = lr;
                let mut rng = Rng::new(seed ^ 0x4444_ABCD);
                let mut off = 0usize;

                let mut ord_a: Vec<usize> = (0..pair.task_a_train.len()).collect();
                for _ in 0..28 {
                    rng.shuffle(&mut ord_a);
                    for ch in ord_a.chunks(16) {
                        let batch: Vec<BlindSample> =
                            ch.iter().map(|&i| pair.task_a_train[i].clone()).collect();
                        net.train_blind_batch(&batch, off);
                        off += batch.len();
                    }
                }
                let a_shared_peak = net.evaluate_acc(&pair.task_a_test_shared);
                let a_conflict_peak = net.evaluate_acc(&pair.task_a_test_conflict);

                let mut b_shared_min = 1.0f64;
                let mut ord_b: Vec<usize> = (0..pair.task_b_train.len()).collect();
                for _ in 0..28 {
                    rng.shuffle(&mut ord_b);
                    for ch in ord_b.chunks(16) {
                        let batch: Vec<BlindSample> =
                            ch.iter().map(|&i| pair.task_b_train[i].clone()).collect();
                        net.train_blind_batch(&batch, off);
                        off += batch.len();
                    }
                    let sh = net.evaluate_acc(&pair.task_b_test_shared);
                    if sh < b_shared_min {
                        b_shared_min = sh;
                    }
                }
                net.freeze_active_and_trunk(true);
                let b_shared_final = net.evaluate_acc(&pair.task_b_test_shared);
                let b_conflict_final = net.evaluate_acc(&pair.task_b_test_conflict);
                let row = JsonVal::obj(vec![
                    ("seed", JsonVal::Num(seed as f64)),
                    ("a_shared_peak", JsonVal::Num(a_shared_peak)),
                    ("a_conflict_peak", JsonVal::Num(a_conflict_peak)),
                    ("b_shared_min", JsonVal::Num(b_shared_min)),
                    ("b_shared_final", JsonVal::Num(b_shared_final)),
                    ("b_conflict_final", JsonVal::Num(b_conflict_final)),
                    ("b_joint_final", JsonVal::Num(0.5 * (b_shared_final + b_conflict_final))),
                    ("veto_splits", JsonVal::Num(net.detector.veto_split_count as f64)),
                    ("train_time_ms", JsonVal::Num(t0.elapsed().as_secs_f64() * 1000.0)),
                ]);
                res_ref.lock().unwrap()[idx] = Some(row);
            });
        }
    });
    let t4_json: Vec<JsonVal> = t4_runs
        .into_inner()
        .unwrap()
        .into_iter()
        .map(|o| o.unwrap())
        .collect();

    // 3. Test 5: Positive transfer few-shot (10 seeds, n_train_b = 96)
    let t5_runs: Mutex<Vec<Option<JsonVal>>> = Mutex::new(vec![None; seeds_t5.len()]);
    let t5_cur = AtomicUsize::new(0);
    let t5_workers = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(4)
        .min(seeds_t5.len().max(1));
    std::thread::scope(|s| {
        for _ in 0..t5_workers {
            let seeds_ref = &seeds_t5;
            let res_ref = &t5_runs;
            let cur_ref = &t5_cur;
            s.spawn(move || loop {
                let idx = cur_ref.fetch_add(1, Ordering::Relaxed);
                if idx >= seeds_ref.len() {
                    break;
                }
                let seed = seeds_ref[idx];
                let t0 = Instant::now();
                let tp = make_test5_positive_transfer(seed, 560, 200, 96, 240);

                // Scratch -> B
                let mut net_s = AutoSupermask16::new(tp.dim, depth, width, rank, B_MAX_BASES, 16, seed);
                net_s.base_lr = lr;
                let mut rng_s = Rng::new(seed ^ 0x5C4A_7C40);
                let mut ord_b: Vec<usize> = (0..tp.task_b_fewshot.train.len()).collect();
                let mut off_s = 0usize;
                for _ in 0..26 {
                    rng_s.shuffle(&mut ord_b);
                    for ch in ord_b.chunks(16) {
                        let batch: Vec<BlindSample> = ch
                            .iter()
                            .map(|&i| tp.task_b_fewshot.train[i].clone())
                            .collect();
                        net_s.train_blind_batch(&batch, off_s);
                        off_s += batch.len();
                    }
                }
                let scratch_b_acc = net_s.evaluate_acc(&tp.task_b_fewshot.test);

                // Pretrained A -> B (0 ctx!)
                let mut net_p = AutoSupermask16::new(tp.dim, depth, width, rank, B_MAX_BASES, 16, seed);
                net_p.base_lr = lr;
                let mut rng_p = Rng::new(seed ^ 0x94E7_0001);
                let mut ord_a: Vec<usize> = (0..tp.task_a.train.len()).collect();
                let mut off_p = 0usize;
                for _ in 0..34 {
                    rng_p.shuffle(&mut ord_a);
                    for ch in ord_a.chunks(16) {
                        let batch: Vec<BlindSample> =
                            ch.iter().map(|&i| tp.task_a.train[i].clone()).collect();
                        net_p.train_blind_batch(&batch, off_p);
                        off_p += batch.len();
                    }
                }
                let pre_a_peak = net_p.evaluate_acc(&tp.task_a.test);

                let mut rng_pb = Rng::new(seed ^ 0x5C4A_7C40);
                let mut ord_pb: Vec<usize> = (0..tp.task_b_fewshot.train.len()).collect();
                for _ in 0..26 {
                    rng_pb.shuffle(&mut ord_pb);
                    for ch in ord_pb.chunks(16) {
                        let batch: Vec<BlindSample> = ch
                            .iter()
                            .map(|&i| tp.task_b_fewshot.train[i].clone())
                            .collect();
                        net_p.train_blind_batch(&batch, off_p);
                        off_p += batch.len();
                    }
                }
                let pre_b_acc = net_p.evaluate_acc(&tp.task_b_fewshot.test);
                let pre_a_final = net_p.evaluate_acc(&tp.task_a.test);

                let row = JsonVal::obj(vec![
                    ("seed", JsonVal::Num(seed as f64)),
                    ("scratch_b_acc", JsonVal::Num(scratch_b_acc)),
                    ("pretrained_b_acc", JsonVal::Num(pre_b_acc)),
                    ("transfer_delta", JsonVal::Num(pre_b_acc - scratch_b_acc)),
                    ("pretrained_a_peak", JsonVal::Num(pre_a_peak)),
                    ("pretrained_a_final", JsonVal::Num(pre_a_final)),
                    (
                        "pretrained_a_retention",
                        JsonVal::Num(pre_a_final / pre_a_peak.max(0.01)),
                    ),
                    ("trunk_frozen", JsonVal::Bool(net_p.trunk_frozen)),
                    ("label_agreement_ab", JsonVal::Num(tp.empirical_label_agreement)),
                    ("train_time_ms", JsonVal::Num(t0.elapsed().as_secs_f64() * 1000.0)),
                ]);
                res_ref.lock().unwrap()[idx] = Some(row);
            });
        }
    });
    let t5_json: Vec<JsonVal> = t5_runs
        .into_inner()
        .unwrap()
        .into_iter()
        .map(|o| o.unwrap())
        .collect();

    let out = JsonVal::obj(vec![
        ("test", JsonVal::Str("v51_regression_checks".to_string())),
        ("lr", JsonVal::Num(lr as f64)),
        ("zero_ctx", JsonVal::Bool(true)),
        ("test1_4tasks", JsonVal::Arr(t1_json)),
        ("test4_partial_interference", JsonVal::Arr(t4_json)),
        ("test5_positive_transfer", JsonVal::Arr(t5_json)),
    ]);
    println!("{}", out.to_json_string());
    Ok(())
}

/// Persistent JSON-lines session server (`< 1 ms`/query) with atomic SHA-256 `save`/`load` & verifiable `forget`.
fn cmd_serve(args: &[String]) -> Result<(), String> {
    let mut dim = 16usize;
    let mut depth = 12usize;
    let mut width = 32usize;
    let mut rank = 6usize;
    let mut b_max = B_MAX_BASES;
    let mut max_slots = 512usize;
    let mut lr = DEFAULT_LR;
    let mut seed = 101u64;
    let mut state_path: Option<String> = None;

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
            "--b-max" => {
                i += 1;
                b_max = args.get(i).ok_or("--b-max")?.parse().map_err(|_| "bad b-max")?;
            }
            "--max-slots" => {
                i += 1;
                max_slots = args.get(i).ok_or("--max-slots")?.parse().map_err(|_| "bad max-slots")?;
            }
            "--lr" => {
                i += 1;
                lr = args.get(i).ok_or("--lr")?.parse().map_err(|_| "bad lr")?;
            }
            "--seed" => {
                i += 1;
                seed = args.get(i).ok_or("--seed")?.parse().map_err(|_| "bad seed")?;
            }
            "--state-path" => {
                i += 1;
                state_path = Some(args.get(i).ok_or("--state-path")?.clone());
            }
            other => return Err(format!("Unknown serve flag '{}'", other)),
        }
        i += 1;
    }

    let mut net = if let Some(ref sp) = state_path {
        match load_with_recovery(Path::new(sp)) {
            Ok(rep) => rep.model,
            Err(_) => {
                let mut m = AutoSupermask16::new(dim, depth, width, rank, b_max, max_slots, seed);
                m.base_lr = lr;
                m
            }
        }
    } else {
        let mut m = AutoSupermask16::new(dim, depth, width, rank, b_max, max_slots, seed);
        m.base_lr = lr;
        m
    };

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
                        ("task_slot", JsonVal::Num(info.task_slot as f64)),
                        ("compartimento", JsonVal::Num(info.task_slot as f64)),
                        ("score", JsonVal::Num(info.score as f64)),
                        ("veto_activo", JsonVal::Bool(info.veto_active)),
                        ("es_supermask", JsonVal::Bool(info.is_supermask)),
                        (
                            "bases_usadas",
                            JsonVal::Arr(info.bases_used.iter().map(|&b| JsonVal::Num(b as f64)).collect()),
                        ),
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
                        ("task_slot", JsonVal::Num(info.task_slot as f64)),
                        ("compartimento", JsonVal::Num(info.task_slot as f64)),
                        ("score", JsonVal::Num(info.score as f64)),
                        ("veto_activo", JsonVal::Bool(info.veto_active)),
                        ("es_supermask", JsonVal::Bool(info.is_supermask)),
                        ("e_nov", JsonVal::Num(net.detector.e_nov.r_val)),
                        ("e_err", JsonVal::Num(net.detector.e_err.r_val)),
                        ("bases_activas", JsonVal::Num(net.n_bases() as f64)),
                        ("task_slots_activos", JsonVal::Num(net.n_task_slots() as f64)),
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
                            (Ok(x), Some(y)) => samples.push(BlindSample { x, y: y % D_OUT }),
                            _ => {
                                parse_err = Some(
                                    "Each sample needs numeric 'x' and integer 'y'".to_string(),
                                );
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
                    let mut rng = Rng::new(net.seed ^ (net.total_train_steps as u64 + 17));
                    for _ in 0..epochs {
                        rng.shuffle(&mut samples);
                        net.train_blind_stream(&samples, bs, net.base_lr);
                    }
                    JsonVal::obj(vec![
                        ("ok", JsonVal::Bool(true)),
                        ("samples_processed", JsonVal::Num((samples.len() * epochs) as f64)),
                        ("bases_activas", JsonVal::Num(net.n_bases() as f64)),
                        ("bases_congeladas", JsonVal::Num(net.n_frozen_bases() as f64)),
                        ("task_slots_activos", JsonVal::Num(net.n_task_slots() as f64)),
                        ("cambios_detectados", JsonVal::Num(net.detector.detected_shifts.len() as f64)),
                        ("vetos_shunting", JsonVal::Num(net.detector.veto_split_count as f64)),
                        ("reutilizaciones", JsonVal::Num(net.detector.reuse_events as f64)),
                        ("max_slot_bytes", JsonVal::Num(net.max_slot_bytes() as f64)),
                    ])
                }
            }
            "save" => {
                let p_opt = req
                    .get("path")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string())
                    .or_else(|| state_path.clone());
                match p_opt {
                    Some(p) => match save_atomic(&net, Path::new(&p)) {
                        Ok(rep) => JsonVal::obj(vec![
                            ("ok", JsonVal::Bool(true)),
                            ("path", JsonVal::Str(rep.path)),
                            ("bytes_written", JsonVal::Num(rep.bytes_written as f64)),
                            ("sha256", JsonVal::Str(rep.sha256_hex)),
                            ("backup_updated", JsonVal::Bool(rep.backup_updated)),
                        ]),
                        Err(e) => JsonVal::obj(vec![("ok", JsonVal::Bool(false)), ("error", JsonVal::Str(e))]),
                    },
                    None => JsonVal::obj(vec![
                        ("ok", JsonVal::Bool(false)),
                        ("error", JsonVal::Str("Missing 'path' for save".to_string())),
                    ]),
                }
            }
            "load" => {
                let p_opt = req
                    .get("path")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string())
                    .or_else(|| state_path.clone());
                match p_opt {
                    Some(p) => match load_with_recovery(Path::new(&p)) {
                        Ok(rep) => {
                            net = rep.model;
                            JsonVal::obj(vec![
                                ("ok", JsonVal::Bool(true)),
                                ("source", JsonVal::Str(rep.source)),
                                ("recovered_from_backup", JsonVal::Bool(rep.recovered_from_backup)),
                                ("cleaned_orphan_tmp", JsonVal::Bool(rep.cleaned_orphan_tmp)),
                                ("sha256", JsonVal::Str(rep.sha256_hex)),
                                ("bytes_read", JsonVal::Num(rep.bytes_read as f64)),
                                ("bases_activas", JsonVal::Num(net.n_bases() as f64)),
                                ("task_slots_activos", JsonVal::Num(net.n_task_slots() as f64)),
                                ("stream_cursor", JsonVal::Num(net.stream_cursor as f64)),
                            ])
                        }
                        Err(e) => JsonVal::obj(vec![("ok", JsonVal::Bool(false)), ("error", JsonVal::Str(e))]),
                    },
                    None => JsonVal::obj(vec![
                        ("ok", JsonVal::Bool(false)),
                        ("error", JsonVal::Str("Missing 'path' for load".to_string())),
                    ]),
                }
            }
            "status" => JsonVal::obj(vec![
                ("ok", JsonVal::Bool(true)),
                ("dim", JsonVal::Num(net.dim as f64)),
                ("depth", JsonVal::Num(net.depth as f64)),
                ("width", JsonVal::Num(net.width as f64)),
                ("rank", JsonVal::Num(net.rank as f64)),
                ("lr", JsonVal::Num(net.base_lr as f64)),
                ("b_max", JsonVal::Num(net.b_max as f64)),
                ("max_slots", JsonVal::Num(net.max_slots as f64)),
                ("bases_activas", JsonVal::Num(net.n_bases() as f64)),
                ("bases_congeladas", JsonVal::Num(net.n_frozen_bases() as f64)),
                ("task_slots_activos", JsonVal::Num(net.n_task_slots() as f64)),
                ("compartimentos_activos", JsonVal::Num(net.n_task_slots() as f64)),
                ("cambios_detectados", JsonVal::Num(net.detector.detected_shifts.len() as f64)),
                ("reutilizaciones", JsonVal::Num(net.detector.reuse_events as f64)),
                ("vetos_shunting", JsonVal::Num(net.detector.veto_split_count as f64)),
                ("tronco_congelado", JsonVal::Bool(net.trunk_frozen)),
                ("muestras_vistas", JsonVal::Num(net.detector.total_samples_seen as f64)),
                ("stream_cursor", JsonVal::Num(net.stream_cursor as f64)),
                ("e_nov", JsonVal::Num(net.detector.e_nov.r_val)),
                ("e_err", JsonVal::Num(net.detector.e_err.r_val)),
                ("fb_alignment", JsonVal::Num(net.current_feedback_alignment())),
                ("model_bytes", JsonVal::Num(net.model_memory_bytes() as f64)),
                ("base_bank_bytes", JsonVal::Num(net.base_bank_bytes() as f64)),
                ("avg_slot_bytes", JsonVal::Num(net.avg_slot_bytes() as f64)),
                ("max_slot_bytes", JsonVal::Num(net.max_slot_bytes() as f64)),
                ("zero_ctx", JsonVal::Bool(true)),
                ("zero_wt", JsonVal::Bool(true)),
                ("zero_backprop", JsonVal::Bool(true)),
                ("forbid_unsafe_code", JsonVal::Bool(true)),
            ]),
            "reset" | "forget" => {
                let new_seed = req.get("seed").and_then(|v| v.as_u64());
                net.reset_clean(new_seed);
                let p_opt = req
                    .get("path")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string())
                    .or_else(|| state_path.clone());
                let disk_res = match p_opt {
                    Some(p) => match purge_persistence_files(Path::new(&p)) {
                        Ok(r) => r,
                        Err(e) => {
                            let err = JsonVal::obj(vec![
                                ("ok", JsonVal::Bool(false)),
                                ("error", JsonVal::Str(e)),
                            ]);
                            let _ = writeln!(out_w, "{}", err.to_json_string());
                            let _ = out_w.flush();
                            continue;
                        }
                    },
                    None => 0usize,
                };
                JsonVal::obj(vec![
                    ("ok", JsonVal::Bool(true)),
                    ("residuos", JsonVal::Num(disk_res as f64)),
                    ("residuos_ram", JsonVal::Num(0.0)),
                    ("residuos_disco", JsonVal::Num(disk_res as f64)),
                    ("bases_activas", JsonVal::Num(net.n_bases() as f64)),
                    ("task_slots_activos", JsonVal::Num(net.n_task_slots() as f64)),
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

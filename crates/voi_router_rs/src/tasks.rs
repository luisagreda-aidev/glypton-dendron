//! Exact Muro 2 Benchmark Tasks (compatible 1:1 with Glypton 5.0 / 5.1)
//! plus deterministic perturbed/ambiguous and noise+mismatch stress evaluation sets.
//! Zero label leakage.

use crate::rng::Rng;

pub const D_BASE: usize = 12;
pub const D_CTX: usize = 4;
pub const D_IN: usize = D_BASE + D_CTX; // 16
pub const D_OUT: usize = 4;

#[derive(Debug, Clone)]
pub struct Sample {
    pub x: [f32; D_IN],
    pub ctx: [f32; D_CTX],
    pub y: usize,
}

#[derive(Debug, Clone)]
pub struct Dataset {
    pub name: String,
    pub train: Vec<Sample>,
    pub test: Vec<Sample>,
}

/// Task D4-A: Hierarchical Routed Multi-Hop Parity (exact match to Glypton 5.0 / 5.1).
pub fn make_hier_parity_dataset(seed: u64, n_train: usize, n_test: usize) -> Dataset {
    let mut rng = Rng::new(seed ^ 0xA11C_E001);
    let ctx = [1.0f32, 0.0, 0.0, 0.0];
    let gen_one = |rng: &mut Rng| -> Sample {
        let mut bits = [0.0f32; 8];
        for b in &mut bits {
            *b = if rng.next_u64() & 1 == 1 { 1.0 } else { -1.0 };
        }
        let p0 = bits[0] * bits[1];
        let p1 = bits[2] * bits[3];
        let p2 = bits[4] * bits[5];
        let p3 = bits[0] * bits[2];
        let y0 = if bits[6] > 0.0 { p0 } else { p1 };
        let y1 = if bits[7] > 0.0 { p2 } else { p3 };
        let y = (if y0 > 0.0 { 1 } else { 0 }) + 2 * (if y1 > 0.0 { 1 } else { 0 });

        let mut x = [0.0f32; D_IN];
        for i in 0..8 {
            x[i] = bits[i] + rng.normal(0.16);
        }
        for i in 8..D_BASE {
            x[i] = rng.normal(0.8);
        }
        x[D_BASE..D_IN].copy_from_slice(&ctx);
        Sample { x, ctx, y }
    };

    let train = (0..n_train).map(|_| gen_one(&mut rng)).collect();
    let test = (0..n_test).map(|_| gen_one(&mut rng)).collect();
    Dataset {
        name: "hier_parity".to_string(),
        train,
        test,
    }
}

/// Task D4-B: Deep 3-Hop Even-Symmetry Nonlinear Transformation Chain (exact match to Glypton 5.0 / 5.1).
pub fn make_deep_chain_dataset(seed: u64, n_train: usize, n_test: usize) -> Dataset {
    let mut rng_t = Rng::new(seed ^ 0xD33B_C4A1);
    let mut q1 = [0.0f32; 16];
    for v in &mut q1 {
        *v = rng_t.normal(0.65);
    }
    for i in 0..4 {
        q1[i * 4 + i] += if i % 2 == 0 { 0.85 } else { -0.85 };
    }

    let eval_chain = |xr: &[f32; D_BASE]| -> (f32, f32) {
        let u = [
            (1.2 * (xr[0] * xr[1] - xr[2] * xr[3])).tanh(),
            (1.2 * (xr[4] * xr[5] - xr[6] * xr[7])).tanh(),
            (0.7 * (xr[0] * xr[0] + xr[1] * xr[1] - xr[2] * xr[2] - xr[3] * xr[3])).tanh(),
            (0.7 * (xr[4] * xr[4] + xr[5] * xr[5] - xr[6] * xr[6] - xr[7] * xr[7])).tanh(),
        ];
        let mut v = [0.0f32; 4];
        for r in 0..4 {
            let mut s = 0.0f32;
            for c in 0..4 {
                s += q1[r * 4 + c] * u[c];
            }
            v[r] = (1.3 * s).tanh();
        }
        let w0 = v[0] * (1.0 + 0.5 * v[2]) - 0.6 * v[1] * v[3];
        let w1 = v[1] * (1.0 + 0.5 * v[3]) + 0.6 * v[0] * v[2];
        (w0, w1)
    };

    let mut rng_cal = Rng::new(seed ^ 0xCA11_B4A7);
    let mut w0s = Vec::with_capacity(512);
    let mut w1s = Vec::with_capacity(512);
    for _ in 0..512 {
        let mut xr = [0.0f32; D_BASE];
        for v in &mut xr {
            *v = rng_cal.normal(1.0);
        }
        let (a, b) = eval_chain(&xr);
        w0s.push(a);
        w1s.push(b);
    }
    w0s.sort_by(|a, b| a.total_cmp(b));
    w1s.sort_by(|a, b| a.total_cmp(b));
    let med0 = w0s[256];
    let med1 = w1s[256];

    let mut rng_data = Rng::new(seed ^ 0xDA7A_C4A1);
    let ctx = [0.0f32, 1.0, 0.0, 0.0];
    let gen_one = |rng: &mut Rng| -> Sample {
        let mut xr = [0.0f32; D_BASE];
        for v in &mut xr[0..8] {
            *v = rng.normal(1.0);
        }
        for v in &mut xr[8..D_BASE] {
            *v = rng.normal(0.4);
        }
        let (a, b) = eval_chain(&xr);
        let y = (if a >= med0 { 1 } else { 0 }) + 2 * (if b >= med1 { 1 } else { 0 });
        let mut x = [0.0f32; D_IN];
        x[0..D_BASE].copy_from_slice(&xr);
        x[D_BASE..D_IN].copy_from_slice(&ctx);
        Sample { x, ctx, y }
    };

    let train = (0..n_train).map(|_| gen_one(&mut rng_data)).collect();
    let test = (0..n_test).map(|_| gen_one(&mut rng_data)).collect();
    Dataset {
        name: "deep_chain".to_string(),
        train,
        test,
    }
}

/// Creates a noisy/ambiguous stress variant of a sample set (feature jitter on `x[0..D_BASE]`).
pub fn make_perturbed_samples(samples: &[Sample], noise_std: f32, seed: u64) -> Vec<Sample> {
    let mut rng = Rng::new(seed ^ 0x57AE_5501);
    samples
        .iter()
        .map(|s| {
            let mut x = s.x;
            for v in &mut x[0..D_BASE] {
                *v += rng.normal(noise_std);
            }
            Sample {
                x,
                ctx: s.ctx,
                y: s.y,
            }
        })
        .collect()
}

/// Creates a combined noise + mild covariate-shift stress variant (feature noise + gain/offset drift
/// on distractor & sensory channels) to stress-test epistemic detection without corrupting labels.
pub fn make_stress_mismatch_samples(
    samples: &[Sample],
    noise_std: f32,
    drift_scale: f32,
    seed: u64,
) -> Vec<Sample> {
    let mut rng = Rng::new(seed ^ 0x57AE_5599);
    samples
        .iter()
        .map(|s| {
            let mut x = s.x;
            for (i, v) in x[0..D_BASE].iter_mut().enumerate() {
                let gain = 1.0 + if i % 2 == 0 { drift_scale } else { -drift_scale };
                let shift = if i >= 8 { rng.normal(drift_scale * 2.5) } else { 0.0 };
                *v = (*v) * gain + shift + rng.normal(noise_std);
            }
            Sample {
                x,
                ctx: s.ctx,
                y: s.y,
            }
        })
        .collect()
}

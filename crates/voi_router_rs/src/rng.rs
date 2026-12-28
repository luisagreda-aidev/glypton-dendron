//! Deterministic PRNG (SplitMix64 + Xoshiro256**) and pure-Rust numerical helpers.
//! Includes pure-Rust Cholesky SPD solver for local ridge warm-start projections.
//! Zero external crates.

#[derive(Debug, Clone)]
pub struct Rng {
    s: [u64; 4],
    spare_normal: Option<f32>,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        let mut z = seed.wrapping_add(0x9e3779b97f4a7c15);
        let mut next_sm = || {
            z = z.wrapping_add(0x9e3779b97f4a7c15);
            let mut x = z;
            x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
            x ^ (x >> 31)
        };
        Self {
            s: [next_sm(), next_sm(), next_sm(), next_sm()],
            spare_normal: None,
        }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let res = self.s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        res
    }

    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }

    #[inline]
    pub fn normal(&mut self, std: f32) -> f32 {
        if let Some(z) = self.spare_normal.take() {
            return z * std;
        }
        let u1 = self.next_f32().max(1e-7);
        let u2 = self.next_f32();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f32::consts::PI * u2;
        self.spare_normal = Some(r * theta.sin());
        r * theta.cos() * std
    }

    #[inline]
    pub fn gen_range(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            return 0;
        }
        (self.next_u64() as usize) % bound
    }

    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = self.gen_range(i + 1);
            slice.swap(i, j);
        }
    }
}

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    let xc = x.clamp(-20.0, 20.0);
    1.0 / (1.0 + (-xc).exp())
}

#[inline]
pub fn sigmoid_f64(x: f64) -> f64 {
    let xc = x.clamp(-30.0, 30.0);
    1.0 / (1.0 + (-xc).exp())
}

/// Smooth dendritic plateau/dCaAP-inspired activation:
/// `tanh(z) + 0.25 * z * exp(-0.5 * z^2)`.
#[inline]
pub fn dendron_act(z: f32) -> f32 {
    let zc = z.clamp(-12.0, 12.0);
    let t = zc.tanh();
    let e = (-0.5 * zc * zc).exp();
    t + 0.25 * zc * e
}

#[inline]
pub fn dendron_act_deriv(z: f32) -> f32 {
    let zc = z.clamp(-12.0, 12.0);
    let t = zc.tanh();
    let e = (-0.5 * zc * zc).exp();
    (1.0 - t * t) + 0.25 * (1.0 - zc * zc) * e
}

#[inline]
pub fn dendron_act_and_deriv(z: f32) -> (f32, f32) {
    let zc = z.clamp(-12.0, 12.0);
    let t = zc.tanh();
    let e = (-0.5 * zc * zc).exp();
    let act = t + 0.25 * zc * e;
    let deriv = (1.0 - t * t) + 0.25 * (1.0 - zc * zc) * e;
    (act, deriv)
}

#[inline]
pub fn softmax_inplace(logits: &[f32], probs: &mut [f32]) -> f32 {
    let mut m = f32::NEG_INFINITY;
    for &v in logits {
        if v > m {
            m = v;
        }
    }
    let mut z = 0.0f32;
    for (p, &v) in probs.iter_mut().zip(logits.iter()) {
        let e = (v - m).clamp(-35.0, 35.0).exp();
        *p = e;
        z += e;
    }
    let inv = 1.0 / z.max(1e-12);
    for p in probs.iter_mut() {
        *p *= inv;
    }
    m + z.max(1e-12).ln()
}

/// Exact f64 log-sum-exp for numerically watertight energy evaluations.
#[inline]
pub fn log_sum_exp_f64(logits: &[f64]) -> f64 {
    let mut m = f64::NEG_INFINITY;
    for &v in logits {
        if v > m {
            m = v;
        }
    }
    let mut z = 0.0f64;
    for &v in logits {
        z += (v - m).clamp(-60.0, 60.0).exp();
    }
    m + z.max(1e-300).ln()
}

#[inline]
pub fn argmax(vals: &[f32]) -> usize {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in vals.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i
}

/// Returns `(top1_idx, top1_prob - top2_prob)` confidence margin in `[0, 1]`.
#[inline]
pub fn argmax_and_margin(probs: &[f32]) -> (usize, f32) {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    let mut second_v = f32::NEG_INFINITY;
    for (i, &v) in probs.iter().enumerate() {
        if v > best_v {
            second_v = best_v;
            best_v = v;
            best_i = i;
        } else if v > second_v {
            second_v = v;
        }
    }
    let margin = if second_v.is_finite() {
        (best_v - second_v).max(0.0)
    } else {
        best_v
    };
    (best_i, margin)
}

/// Normalized Shannon entropy in `[0, 1]` for a probability simplex vector.
#[inline]
pub fn normalized_entropy(probs: &[f32]) -> f32 {
    if probs.len() <= 1 {
        return 0.0;
    }
    let inv_log_k = 1.0f32 / (probs.len() as f32).ln();
    let mut h = 0.0f32;
    for &p in probs {
        if p > 1e-12 {
            h -= p * p.ln();
        }
    }
    (h * inv_log_k).clamp(0.0, 1.0)
}

/// Total variation distance `0.5 * sum_i |p[i] - q[i]|` in `[0, 1]`.
#[inline]
pub fn total_variation_dist(p: &[f32], q: &[f32]) -> f32 {
    let mut s = 0.0f32;
    for (&a, &b) in p.iter().zip(q.iter()) {
        s += (a - b).abs();
    }
    (0.5 * s).clamp(0.0, 1.0)
}

pub fn cosine_wt_y(w: &[f32], y: &[f32], rows: usize, cols: usize) -> f32 {
    let mut dot = 0.0f64;
    let mut nw = 0.0f64;
    let mut ny = 0.0f64;
    for r in 0..rows {
        for c in 0..cols {
            let wv = w[r * cols + c] as f64;
            let yv = y[c * rows + r] as f64;
            dot += wv * yv;
            nw += wv * wv;
            ny += yv * yv;
        }
    }
    let denom = (nw * ny).sqrt();
    if denom < 1e-12 {
        0.0
    } else {
        (dot / denom) as f32
    }
}

pub fn mean_sq(v: &[f32]) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    let s: f64 = v.iter().map(|&x| (x as f64) * (x as f64)).sum();
    s / (v.len() as f64)
}

pub fn compute_evpe_stats(layer_err_var: &[f64]) -> (f64, f64) {
    if layer_err_var.is_empty() {
        return (1.0, 0.0);
    }
    let v_first = layer_err_var[0].max(1e-30);
    let v_last = layer_err_var[layer_err_var.len() - 1].max(1e-30);
    let ratio = v_first / v_last;
    let mut vmin = f64::INFINITY;
    let mut vmax = 0.0f64;
    for &v in layer_err_var {
        let vc = v.max(1e-30);
        if vc < vmin {
            vmin = vc;
        }
        if vc > vmax {
            vmax = vc;
        }
    }
    let log10_spread = (vmax / vmin.max(1e-30)).log10().max(0.0);
    (ratio, log10_spread)
}

/// Solves a symmetric positive-definite linear system `A * X = B` in `f64` via Cholesky factorization,
/// where `A` is `d x d` (row-major) and `B` is `d x k` (row-major). Returns `X` (`d x k`, row-major).
/// Pure Rust, 0 external crates; used offline for local ridge warm-start projections (0 backprop, 0 labels).
pub fn cholesky_solve_multi(a: &[f64], b: &[f64], d: usize, k: usize) -> Vec<f64> {
    let mut l = vec![0.0f64; d * d];
    for i in 0..d {
        for j in 0..=i {
            let mut sum = a[i * d + j];
            for p in 0..j {
                sum -= l[i * d + p] * l[j * d + p];
            }
            if i == j {
                l[i * d + j] = sum.max(1e-12).sqrt();
            } else {
                l[i * d + j] = sum / l[j * d + j];
            }
        }
    }

    // Forward substitution: L * Y = B
    let mut y = vec![0.0f64; d * k];
    for i in 0..d {
        let diag = l[i * d + i];
        for col in 0..k {
            let mut sum = b[i * k + col];
            for p in 0..i {
                sum -= l[i * d + p] * y[p * k + col];
            }
            y[i * k + col] = sum / diag;
        }
    }

    // Backward substitution: L^T * X = Y
    let mut x = vec![0.0f64; d * k];
    for i in (0..d).rev() {
        let diag = l[i * d + i];
        for col in 0..k {
            let mut sum = y[i * k + col];
            for p in (i + 1)..d {
                sum -= l[p * d + i] * x[p * k + col];
            }
            x[i * k + col] = sum / diag;
        }
    }
    x
}

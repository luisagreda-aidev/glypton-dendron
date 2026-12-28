//! Deterministic PRNG (SplitMix64 + Xoshiro256**) and pure-Rust numerical helpers.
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
    pub fn uniform(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.next_f32()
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

/// Smooth dendritic plateau/dCaAP-inspired activation:
/// Combines saturating dendritic plateau `tanh(z)` with a non-monotonic coincidence bump
/// `0.25 * z * exp(-0.5 * z^2)`. Smooth, bounded, well-behaved derivative everywhere.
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

pub fn softmax_vec(vals: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let mut m = f32::NEG_INFINITY;
    for &v in vals {
        if v > m {
            m = v;
        }
    }
    let mut exps = Vec::with_capacity(vals.len());
    let mut z = 0.0f32;
    for &v in vals {
        let e = (v - m).clamp(-40.0, 40.0).exp();
        exps.push(e);
        z += e;
    }
    let log_z = m + z.max(1e-12).ln();
    let inv = 1.0 / z.max(1e-12);
    let probs: Vec<f32> = exps.into_iter().map(|e| e * inv).collect();
    let log_probs: Vec<f32> = vals.iter().map(|&v| v - log_z).collect();
    (probs, log_probs)
}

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

/// Cosine similarity between `W^T` (where `W` is `[rows x cols]`) and `Y` (`[cols x rows]`).
/// Used strictly for diagnostic telemetry of Kolen-Pollack + Weight Mirroring alignment.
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

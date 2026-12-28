//! Deterministic PRNG (SplitMix64 + Xoshiro256**), IEEE-754 f16 packing,
//! dendritic activations (dCaAP plateau + dCaAP XOR bell), and numerical helpers.
//! Zero external crates, zero unsafe code.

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

    pub fn state(&self) -> [u64; 4] {
        self.s
    }

    pub fn from_state(s: [u64; 4]) -> Self {
        Self {
            s,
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

/// Generates a deterministic dense random orthogonal matrix `Q` of shape `[dim x dim]`
/// via Modified Gram-Schmidt QR decomposition. Guarantees zero axis-aligned leakage!
pub fn random_orthogonal_matrix(dim: usize, rng: &mut Rng) -> Vec<f32> {
    let mut cols: Vec<Vec<f64>> = (0..dim)
        .map(|_| (0..dim).map(|_| rng.normal(1.0) as f64).collect())
        .collect();
    for i in 0..dim {
        for j in 0..i {
            let mut dot = 0.0f64;
            for r in 0..dim {
                dot += cols[i][r] * cols[j][r];
            }
            for r in 0..dim {
                cols[i][r] -= dot * cols[j][r];
            }
        }
        let mut norm_sq = 0.0f64;
        for r in 0..dim {
            norm_sq += cols[i][r] * cols[i][r];
        }
        let norm = norm_sq.sqrt().max(1e-12);
        for r in 0..dim {
            cols[i][r] /= norm;
        }
    }
    let mut q = vec![0.0f32; dim * dim];
    for r in 0..dim {
        for c in 0..dim {
            q[r * dim + c] = cols[c][r] as f32;
        }
    }
    q
}

#[inline]
pub fn mat_vec_mul(mat: &[f32], v: &[f32], dim: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; dim];
    for r in 0..dim {
        let row = &mat[r * dim..(r + 1) * dim];
        let mut acc = 0.0f32;
        for c in 0..dim {
            acc += row[c] * v[c];
        }
        out[r] = acc;
    }
    out
}

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    let xc = x.clamp(-20.0, 20.0);
    1.0 / (1.0 + (-xc).exp())
}

/// Smooth odd dendritic plateau activation: `tanh(z) + 0.25 * z * exp(-0.5 * z^2)`.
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

/// Biological non-monotonic dCaAP dendritic spike activation (Gidon et al., Science 2020):
/// bell-shaped centered spike `exp(-0.5 * z^2) - 0.5` enabling XOR in a single dendritic branch.
#[inline]
pub fn dcaap_bell(z: f32) -> f32 {
    let zc = z.clamp(-8.0, 8.0);
    (-0.5 * zc * zc).exp() - 0.5
}

#[inline]
pub fn dcaap_bell_deriv(z: f32) -> f32 {
    let zc = z.clamp(-8.0, 8.0);
    -zc * (-0.5 * zc * zc).exp()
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

/// Pure safe-Rust IEEE-754 binary16 (f16) encoder for compact `<= 2 KB` frozen task adapters.
#[inline]
pub fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;

    if exp == 255 {
        // Inf or NaN -> clamp to max finite or zero
        if frac != 0 {
            return sign;
        }
        return sign | 0x7BFF;
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7BFF; // saturate to max finite f16 (65504.0)
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let mant = (frac | 0x0080_0000) >> (14 - new_exp);
        let rounded = (mant + 1) >> 1;
        return sign | (rounded as u16);
    }
    let rounded_frac = frac + 0x0000_1000;
    if (rounded_frac & 0x0080_0000) != 0 {
        let e = new_exp + 1;
        if e >= 31 {
            return sign | 0x7BFF;
        }
        return sign | ((e as u16) << 10);
    }
    sign | ((new_exp as u16) << 10) | ((rounded_frac >> 13) as u16)
}

/// Pure safe-Rust IEEE-754 binary16 (f16) decoder.
#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1F) as i32;
    let frac = (h & 0x03FF) as u32;

    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal
        let mut f = frac;
        let mut e = -14i32;
        while (f & 0x0400) == 0 {
            f <<= 1;
            e -= 1;
        }
        f &= 0x03FF;
        let bits = sign | (((e + 127) as u32) << 23) | (f << 13);
        return f32::from_bits(bits);
    }
    if exp == 31 {
        let bits = sign | (0xFF << 23) | (frac << 13);
        return f32::from_bits(bits);
    }
    let bits = sign | (((exp - 15 + 127) as u32) << 23) | (frac << 13);
    f32::from_bits(bits)
}

/// Diagnostic ONLY: cosine similarity between `W^T` (`W` is `[rows x cols]`) and `Y` (`[cols x rows]`).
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_f16_roundtrip_accuracy() {
        let vals = [0.0f32, -0.0, 1.0, -1.0, 0.024, -3.75, 0.00025, 12.5, -42.125];
        for &v in &vals {
            let h = f32_to_f16(v);
            let back = f16_to_f32(h);
            let tol = (v.abs() * 0.002).max(1e-4);
            assert!(
                (back - v).abs() <= tol,
                "f16 roundtrip error for {}: got {} (tol {})",
                v,
                back,
                tol
            );
        }
    }
}

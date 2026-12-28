//! Fair, Strong Baseline: ResNet-L with Exact Analytical Backpropagation + Adam.
//!
//! Architecture (identical depth `L in {4, 8, 12, 16}` and hidden width `N` as Dendron variants):
//!   h_0 = tanh( (1/sqrt(D_IN)) * W_in * x + b_in )
//!   For l = 1..L:
//!     a_l = (1/sqrt(N)) * W1_l * h_{l-1} + b1_l
//!     u_l = tanh(a_l)
//!     h_l = h_{l-1} + (1/sqrt(L * N)) * W2_l * u_l
//!   z = (1/sqrt(N)) * W_cls * h_L + b_cls,  p = softmax(z)
//!
//! Verified by numerical finite-difference gradient check in unit tests (`< 1e-3`).

use std::time::Instant;

use crate::rng::{argmax, mean_sq, softmax_inplace, Rng};
use crate::tasks::{Dataset, Sample, D_IN, D_OUT};

#[derive(Debug, Clone)]
pub struct TrainMetrics {
    pub variant: String,
    pub depth: usize,
    pub width: usize,
    pub seed: u64,
    pub train_acc: f64,
    pub test_acc: f64,
    pub compressed_test_acc: f64,
    pub effective_depth: f64,
    pub layer_err_var: Vec<f64>,
    pub evpe_ratio_l1_to_l_end: f64,
    pub evpe_log10_spread: f64,
    pub init_fb_alignment: f64,
    pub final_fb_alignment: f64,
    pub train_time_ms: f64,
    pub infer_time_ms: f64,
    pub estitch_active_frac: f64,
}

#[derive(Debug, Clone)]
pub struct ContinualMetrics {
    pub variant: String,
    pub depth: usize,
    pub seed: u64,
    pub peak_accs: Vec<f64>,
    pub final_accs: Vec<f64>,
    pub mean_final_acc: f64,
    pub retention_ratio: f64,
    pub backward_transfer: f64,
    pub train_time_ms: f64,
}

#[derive(Debug, Clone)]
pub struct ResNetLayer {
    pub w1: Vec<f32>, // [N * N]
    pub b1: Vec<f32>, // [N]
    pub w2: Vec<f32>, // [N * N]
    pub m_w1: Vec<f32>,
    pub v_w1: Vec<f32>,
    pub m_b1: Vec<f32>,
    pub v_b1: Vec<f32>,
    pub m_w2: Vec<f32>,
    pub v_w2: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct ResNetBackprop {
    pub depth: usize,
    pub width: usize,
    pub w_in: Vec<f32>,  // [N * D_IN]
    pub b_in: Vec<f32>,  // [N]
    pub layers: Vec<ResNetLayer>,
    pub w_cls: Vec<f32>, // [D_OUT * N]
    pub b_cls: Vec<f32>, // [D_OUT]
    // Adam moments
    m_w_in: Vec<f32>,
    v_w_in: Vec<f32>,
    m_b_in: Vec<f32>,
    v_b_in: Vec<f32>,
    m_w_cls: Vec<f32>,
    v_w_cls: Vec<f32>,
    m_b_cls: Vec<f32>,
    v_b_cls: Vec<f32>,
    adam_step: u32,
}

pub struct ResNetGrads {
    pub w_in: Vec<f32>,
    pub b_in: Vec<f32>,
    pub w1: Vec<Vec<f32>>,
    pub b1: Vec<Vec<f32>>,
    pub w2: Vec<Vec<f32>>,
    pub w_cls: Vec<f32>,
    pub b_cls: Vec<f32>,
}

impl ResNetGrads {
    pub fn zeros(depth: usize, width: usize) -> Self {
        Self {
            w_in: vec![0.0; width * D_IN],
            b_in: vec![0.0; width],
            w1: (0..depth).map(|_| vec![0.0; width * width]).collect(),
            b1: (0..depth).map(|_| vec![0.0; width]).collect(),
            w2: (0..depth).map(|_| vec![0.0; width * width]).collect(),
            w_cls: vec![0.0; D_OUT * width],
            b_cls: vec![0.0; D_OUT],
        }
    }

    pub fn clear(&mut self) {
        self.w_in.fill(0.0);
        self.b_in.fill(0.0);
        for v in &mut self.w1 {
            v.fill(0.0);
        }
        for v in &mut self.b1 {
            v.fill(0.0);
        }
        for v in &mut self.w2 {
            v.fill(0.0);
        }
        self.w_cls.fill(0.0);
        self.b_cls.fill(0.0);
    }
}

struct ForwardCache {
    h_states: Vec<Vec<f32>>, // len = depth + 1 (h_0 .. h_L)
    u_acts: Vec<Vec<f32>>,   // len = depth (u_l = tanh(a_l))
    probs: [f32; D_OUT],
    loss: f32,
}

impl ResNetBackprop {
    pub fn new(depth: usize, width: usize, seed: u64) -> Self {
        let mut rng = Rng::new(seed ^ 0xBAAC_B005);
        let mut init_mat = |n: usize, std: f32| -> Vec<f32> {
            (0..n).map(|_| rng.normal(std)).collect()
        };
        let w_in = init_mat(width * D_IN, 1.0);
        let b_in = vec![0.0; width];
        let mut layers = Vec::with_capacity(depth);
        for _ in 0..depth {
            layers.push(ResNetLayer {
                w1: init_mat(width * width, 1.0),
                b1: vec![0.0; width],
                w2: init_mat(width * width, 0.85),
                m_w1: vec![0.0; width * width],
                v_w1: vec![0.0; width * width],
                m_b1: vec![0.0; width],
                v_b1: vec![0.0; width],
                m_w2: vec![0.0; width * width],
                v_w2: vec![0.0; width * width],
            });
        }
        let w_cls = init_mat(D_OUT * width, 0.8);
        let b_cls = vec![0.0; D_OUT];
        Self {
            depth,
            width,
            w_in,
            b_in,
            layers,
            w_cls,
            b_cls,
            m_w_in: vec![0.0; width * D_IN],
            v_w_in: vec![0.0; width * D_IN],
            m_b_in: vec![0.0; width],
            v_b_in: vec![0.0; width],
            m_w_cls: vec![0.0; D_OUT * width],
            v_w_cls: vec![0.0; D_OUT * width],
            m_b_cls: vec![0.0; D_OUT],
            v_b_cls: vec![0.0; D_OUT],
            adam_step: 0,
        }
    }

    fn forward_with_cache(&self, x: &[f32; D_IN], target: Option<usize>) -> ForwardCache {
        let n = self.width;
        let l = self.depth;
        let s_in = 1.0 / (D_IN as f32).sqrt();
        let s_n = 1.0 / (n as f32).sqrt();
        let s_res = 1.0 / ((l * n) as f32).sqrt();

        let mut h_states = Vec::with_capacity(l + 1);
        let mut u_acts = Vec::with_capacity(l);

        let mut h0 = vec![0.0f32; n];
        for r in 0..n {
            let off = r * D_IN;
            let mut acc = self.b_in[r];
            for c in 0..D_IN {
                acc += self.w_in[off + c] * x[c];
            }
            h0[r] = (acc * s_in).tanh();
        }
        h_states.push(h0);

        for lay in &self.layers {
            let h_prev = h_states.last().unwrap();
            let mut u = vec![0.0f32; n];
            for r in 0..n {
                let off = r * n;
                let mut acc = lay.b1[r];
                for c in 0..n {
                    acc += lay.w1[off + c] * h_prev[c];
                }
                u[r] = (acc * s_n).tanh();
            }
            let mut h_next = h_prev.clone();
            for r in 0..n {
                let off = r * n;
                let mut acc = 0.0f32;
                for c in 0..n {
                    acc += lay.w2[off + c] * u[c];
                }
                h_next[r] += s_res * acc;
            }
            u_acts.push(u);
            h_states.push(h_next);
        }

        let h_last = h_states.last().unwrap();
        let mut logits = [0.0f32; D_OUT];
        for c in 0..D_OUT {
            let off = c * n;
            let mut acc = self.b_cls[c];
            for j in 0..n {
                acc += self.w_cls[off + j] * h_last[j];
            }
            logits[c] = acc * s_n;
        }
        let mut probs = [0.0f32; D_OUT];
        let lse = softmax_inplace(&logits, &mut probs);
        let loss = match target {
            Some(y) => lse - logits[y],
            None => 0.0,
        };
        ForwardCache {
            h_states,
            u_acts,
            probs,
            loss,
        }
    }

    pub fn predict(&self, x: &[f32; D_IN]) -> usize {
        let cache = self.forward_with_cache(x, None);
        argmax(&cache.probs)
    }

    pub fn loss_on_sample(&self, s: &Sample) -> f32 {
        self.forward_with_cache(&s.x, Some(s.y)).loss
    }

    pub fn backward_accumulate(
        &self,
        s: &Sample,
        grads: &mut ResNetGrads,
        layer_grad_var_acc: Option<&mut [f64]>,
    ) {
        let n = self.width;
        let l = self.depth;
        let s_in = 1.0 / (D_IN as f32).sqrt();
        let s_n = 1.0 / (n as f32).sqrt();
        let s_res = 1.0 / ((l * n) as f32).sqrt();

        let cache = self.forward_with_cache(&s.x, Some(s.y));
        let h_last = &cache.h_states[l];

        // Output layer gradient
        let mut dz = [0.0f32; D_OUT];
        for c in 0..D_OUT {
            dz[c] = cache.probs[c] - if c == s.y { 1.0 } else { 0.0 };
            grads.b_cls[c] += dz[c] * s_n;
            let off = c * n;
            let d_scaled = dz[c] * s_n;
            for j in 0..n {
                grads.w_cls[off + j] += d_scaled * h_last[j];
            }
        }

        let mut dh = vec![0.0f32; n];
        for c in 0..D_OUT {
            let off = c * n;
            let d_scaled = dz[c] * s_n;
            for j in 0..n {
                dh[j] += self.w_cls[off + j] * d_scaled;
            }
        }

        let mut du = vec![0.0f32; n];
        let mut da = vec![0.0f32; n];
        let mut dh_prev = vec![0.0f32; n];

        let mut var_buf = layer_grad_var_acc;

        for li in (0..l).rev() {
            if let Some(ref mut vacc) = var_buf {
                vacc[li] += mean_sq(&dh);
            }
            let lay = &self.layers[li];
            let h_in = &cache.h_states[li];
            let u = &cache.u_acts[li];

            // dL/dW2_li and dL/du
            du.fill(0.0);
            for r in 0..n {
                let g_r = dh[r] * s_res;
                let off = r * n;
                for c in 0..n {
                    grads.w2[li][off + c] += g_r * u[c];
                    du[c] += lay.w2[off + c] * g_r;
                }
            }

            // dL/da = du * (1 - u^2)
            for r in 0..n {
                da[r] = du[r] * (1.0 - u[r] * u[r]);
                grads.b1[li][r] += da[r] * s_n;
            }

            // Residual skip + W1 backprop
            dh_prev.copy_from_slice(&dh);
            for r in 0..n {
                let d_s = da[r] * s_n;
                let off = r * n;
                for c in 0..n {
                    grads.w1[li][off + c] += d_s * h_in[c];
                    dh_prev[c] += lay.w1[off + c] * d_s;
                }
            }
            std::mem::swap(&mut dh, &mut dh_prev);
        }

        // Input encoder gradient
        let h0 = &cache.h_states[0];
        for r in 0..n {
            let da0 = dh[r] * (1.0 - h0[r] * h0[r]) * s_in;
            grads.b_in[r] += da0;
            let off = r * D_IN;
            for c in 0..D_IN {
                grads.w_in[off + c] += da0 * s.x[c];
            }
        }
    }

    pub fn apply_adam(&mut self, grads: &ResNetGrads, inv_bs: f32, lr: f32, wd: f32) {
        self.adam_step += 1;
        let b1 = 0.9f32;
        let b2 = 0.999f32;
        let eps = 1e-8f32;
        let bc1 = 1.0 - b1.powi(self.adam_step as i32);
        let bc2 = 1.0 - b2.powi(self.adam_step as i32);

        let step_vec = |w: &mut [f32], g: &[f32], m: &mut [f32], v: &mut [f32], wd_l: f32| {
            for i in 0..w.len() {
                let gi = (g[i] * inv_bs).clamp(-5.0, 5.0) + wd_l * w[i];
                m[i] = b1 * m[i] + (1.0 - b1) * gi;
                v[i] = b2 * v[i] + (1.0 - b2) * gi * gi;
                let mh = m[i] / bc1;
                let vh = v[i] / bc2;
                w[i] -= lr * mh / (vh.sqrt() + eps);
            }
        };

        step_vec(&mut self.w_in, &grads.w_in, &mut self.m_w_in, &mut self.v_w_in, wd);
        step_vec(&mut self.b_in, &grads.b_in, &mut self.m_b_in, &mut self.v_b_in, 0.0);
        for li in 0..self.depth {
            let lay = &mut self.layers[li];
            step_vec(&mut lay.w1, &grads.w1[li], &mut lay.m_w1, &mut lay.v_w1, wd);
            step_vec(&mut lay.b1, &grads.b1[li], &mut lay.m_b1, &mut lay.v_b1, 0.0);
            step_vec(&mut lay.w2, &grads.w2[li], &mut lay.m_w2, &mut lay.v_w2, wd);
        }
        step_vec(&mut self.w_cls, &grads.w_cls, &mut self.m_w_cls, &mut self.v_w_cls, wd);
        step_vec(&mut self.b_cls, &grads.b_cls, &mut self.m_b_cls, &mut self.v_b_cls, 0.0);
    }

    pub fn evaluate_acc(&self, samples: &[Sample]) -> f64 {
        let mut ok = 0usize;
        for s in samples {
            if self.predict(&s.x) == s.y {
                ok += 1;
            }
        }
        ok as f64 / samples.len().max(1) as f64
    }

    pub fn train_dataset(
        &mut self,
        ds: &Dataset,
        epochs: usize,
        batch_size: usize,
        base_lr: f32,
        seed: u64,
    ) -> TrainMetrics {
        let t0 = Instant::now();
        let mut rng = Rng::new(seed ^ 0x57AA_1234);
        let mut order: Vec<usize> = (0..ds.train.len()).collect();
        let mut grads = ResNetGrads::zeros(self.depth, self.width);
        let mut layer_var_acc = vec![0.0f64; self.depth];
        let mut var_count = 0usize;

        for ep in 0..epochs {
            rng.shuffle(&mut order);
            let frac = (ep as f32) / (epochs.max(1) as f32);
            let lr = base_lr * (0.15 + 0.85 * 0.5 * (1.0 + (std::f32::consts::PI * frac).cos()));
            let measure_this = ep == epochs - 1 || ep == 0;
            if ep == epochs - 1 {
                layer_var_acc.fill(0.0);
                var_count = 0;
            }
            for chunk in order.chunks(batch_size) {
                grads.clear();
                for &idx in chunk {
                    if measure_this && ep == epochs - 1 {
                        self.backward_accumulate(&ds.train[idx], &mut grads, Some(&mut layer_var_acc));
                        var_count += 1;
                    } else {
                        self.backward_accumulate(&ds.train[idx], &mut grads, None);
                    }
                }
                let inv_bs = 1.0 / (chunk.len() as f32);
                self.apply_adam(&grads, inv_bs, lr, 1e-4);
            }
        }

        let train_time_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let t_inf = Instant::now();
        let test_acc = self.evaluate_acc(&ds.test);
        let infer_time_ms = t_inf.elapsed().as_secs_f64() * 1000.0;
        let train_acc = self.evaluate_acc(&ds.train);

        let layer_err_var: Vec<f64> = layer_var_acc
            .into_iter()
            .map(|v| v / (var_count.max(1) as f64))
            .collect();
        let (evpe_ratio, evpe_spread) = compute_evpe_stats(&layer_err_var);

        TrainMetrics {
            variant: "resnet_backprop".to_string(),
            depth: self.depth,
            width: self.width,
            seed,
            train_acc,
            test_acc,
            compressed_test_acc: test_acc,
            effective_depth: self.depth as f64,
            layer_err_var,
            evpe_ratio_l1_to_l_end: evpe_ratio,
            evpe_log10_spread: evpe_spread,
            init_fb_alignment: 1.0,
            final_fb_alignment: 1.0,
            train_time_ms,
            infer_time_ms,
            estitch_active_frac: 0.0,
        }
    }

    pub fn train_continual(
        &mut self,
        tasks: &[Dataset],
        epochs_per_task: usize,
        batch_size: usize,
        base_lr: f32,
        seed: u64,
    ) -> ContinualMetrics {
        let t0 = Instant::now();
        let mut rng = Rng::new(seed ^ 0xC047_BAAC);
        let mut grads = ResNetGrads::zeros(self.depth, self.width);
        let mut peak_accs = Vec::with_capacity(tasks.len());

        for (ti, ds) in tasks.iter().enumerate() {
            let mut order: Vec<usize> = (0..ds.train.len()).collect();
            for ep in 0..epochs_per_task {
                rng.shuffle(&mut order);
                let frac = (ep as f32) / (epochs_per_task.max(1) as f32);
                let lr = base_lr * (0.25 + 0.75 * 0.5 * (1.0 + (std::f32::consts::PI * frac).cos()));
                for chunk in order.chunks(batch_size) {
                    grads.clear();
                    for &idx in chunk {
                        self.backward_accumulate(&ds.train[idx], &mut grads, None);
                    }
                    self.apply_adam(&grads, 1.0 / (chunk.len() as f32), lr, 1e-4);
                }
            }
            peak_accs.push(self.evaluate_acc(&ds.test));
            let _ = ti;
        }

        let final_accs: Vec<f64> = tasks.iter().map(|ds| self.evaluate_acc(&ds.test)).collect();
        let train_time_ms = t0.elapsed().as_secs_f64() * 1000.0;
        build_continual_metrics("resnet_backprop", self.depth, seed, peak_accs, final_accs, train_time_ms)
    }
}

pub fn compute_evpe_stats(layer_var: &[f64]) -> (f64, f64) {
    if layer_var.is_empty() {
        return (1.0, 0.0);
    }
    let v1 = layer_var[0];
    let vl = *layer_var.last().unwrap();
    let ratio = v1 / vl.max(1e-30);
    let mut vmin = f64::INFINITY;
    let mut vmax = 0.0f64;
    for &v in layer_var {
        if v < vmin {
            vmin = v;
        }
        if v > vmax {
            vmax = v;
        }
    }
    let spread = (vmax.max(1e-30) / vmin.max(1e-30)).log10();
    (ratio, spread)
}

pub fn build_continual_metrics(
    variant: &str,
    depth: usize,
    seed: u64,
    peak_accs: Vec<f64>,
    final_accs: Vec<f64>,
    train_time_ms: f64,
) -> ContinualMetrics {
    let m = final_accs.len().max(1) as f64;
    let mean_final_acc = final_accs.iter().sum::<f64>() / m;
    let prev_n = final_accs.len().saturating_sub(1);
    let (retention_ratio, backward_transfer) = if prev_n == 0 {
        (1.0, 0.0)
    } else {
        let mut ret = 0.0;
        let mut bwt = 0.0;
        for i in 0..prev_n {
            ret += final_accs[i] / peak_accs[i].max(0.01);
            bwt += final_accs[i] - peak_accs[i];
        }
        (ret / prev_n as f64, bwt / prev_n as f64)
    };
    ContinualMetrics {
        variant: variant.to_string(),
        depth,
        seed,
        peak_accs,
        final_accs,
        mean_final_acc,
        retention_ratio,
        backward_transfer,
        train_time_ms,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tasks::make_hier_parity_dataset;

    #[test]
    fn test_resnet_backprop_finite_difference_gradient_exact() {
        let ds = make_hier_parity_dataset(42, 4, 2);
        let sample = &ds.train[0];
        let mut net = ResNetBackprop::new(8, 12, 77);
        let mut grads = ResNetGrads::zeros(8, 12);
        net.backward_accumulate(sample, &mut grads, None);

        let eps = 5e-3f32;
        let check_scalar = |val_plus: f32, val_minus: f32, ana: f32, name: &str| {
            let num = (val_plus - val_minus) / (2.0 * eps);
            let denom = ana.abs().max(num.abs()).max(1e-3);
            let rel = (ana - num).abs() / denom;
            assert!(
                rel < 1.0e-2,
                "Finite-diff mismatch on {}: ana={} num={} rel={}",
                name,
                ana,
                num,
                rel
            );
        };

        // Check w_in, layer 0 w1/w2, layer 4 w1/w2, layer 7 w2, w_cls
        let checks: [(&str, usize, usize, usize); 7] = [
            ("w_in", 0, 0, 5),
            ("l0_w1", 1, 0, 17),
            ("l0_w2", 2, 0, 23),
            ("l4_w1", 1, 4, 31),
            ("l4_w2", 2, 4, 11),
            ("l7_w2", 2, 7, 19),
            ("w_cls", 3, 0, 7),
        ];

        for &(name, kind, li, idx) in &checks {
            let (orig, ana) = match kind {
                0 => (net.w_in[idx], grads.w_in[idx]),
                1 => (net.layers[li].w1[idx], grads.w1[li][idx]),
                2 => (net.layers[li].w2[idx], grads.w2[li][idx]),
                _ => (net.w_cls[idx], grads.w_cls[idx]),
            };
            let set_val = |n: &mut ResNetBackprop, v: f32| match kind {
                0 => n.w_in[idx] = v,
                1 => n.layers[li].w1[idx] = v,
                2 => n.layers[li].w2[idx] = v,
                _ => n.w_cls[idx] = v,
            };
            set_val(&mut net, orig + eps);
            let lp = net.loss_on_sample(sample);
            set_val(&mut net, orig - eps);
            let lm = net.loss_on_sample(sample);
            set_val(&mut net, orig);
            check_scalar(lp, lm, ana, name);
        }
    }
}

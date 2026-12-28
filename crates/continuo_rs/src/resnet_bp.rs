//! Fair, Strong Baseline: ResNet-L with Exact Analytical Backpropagation + Adam.
//! Takes the EXACT SAME `BlindSample { x, y }` input as `Hybrid-Auto` (ZERO `ctx`!).
//! Verified by numerical finite-difference gradient check in unit tests (`< 1e-2`).

use std::time::Instant;

use crate::hybrid_auto::ContinualRunResult;
use crate::rng::{argmax, softmax_inplace, Rng};
use crate::tasks::{BlindSample, TaskDataset, D_OUT};

#[derive(Debug, Clone)]
pub struct ResNetLayer {
    pub w1: Vec<f32>,
    pub b1: Vec<f32>,
    pub w2: Vec<f32>,
    m_w1: Vec<f32>,
    v_w1: Vec<f32>,
    m_b1: Vec<f32>,
    v_b1: Vec<f32>,
    m_w2: Vec<f32>,
    v_w2: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct ResNetBackprop {
    pub dim: usize,
    pub depth: usize,
    pub width: usize,
    pub w_in: Vec<f32>,
    pub b_in: Vec<f32>,
    pub layers: Vec<ResNetLayer>,
    pub w_cls: Vec<f32>,
    pub b_cls: Vec<f32>,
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
    pub fn zeros(dim: usize, depth: usize, width: usize) -> Self {
        Self {
            w_in: vec![0.0; width * dim],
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
    h_states: Vec<Vec<f32>>,
    u_acts: Vec<Vec<f32>>,
    probs: [f32; D_OUT],
    loss: f32,
}

impl ResNetBackprop {
    pub fn new(dim: usize, depth: usize, width: usize, seed: u64) -> Self {
        let mut rng = Rng::new(seed ^ 0xBAAC_B005);
        let mut init_mat = |n: usize, std: f32| -> Vec<f32> {
            (0..n).map(|_| rng.normal(std)).collect()
        };
        let w_in = init_mat(width * dim, 1.0);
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
            dim,
            depth,
            width,
            w_in,
            b_in,
            layers,
            w_cls,
            b_cls,
            m_w_in: vec![0.0; width * dim],
            v_w_in: vec![0.0; width * dim],
            m_b_in: vec![0.0; width],
            v_b_in: vec![0.0; width],
            m_w_cls: vec![0.0; D_OUT * width],
            v_w_cls: vec![0.0; D_OUT * width],
            m_b_cls: vec![0.0; D_OUT],
            v_b_cls: vec![0.0; D_OUT],
            adam_step: 0,
        }
    }

    fn forward_with_cache(&self, x: &[f32], target: Option<usize>) -> ForwardCache {
        let d = self.dim;
        let n = self.width;
        let l = self.depth;
        let s_in = 1.0 / (d as f32).sqrt();
        let s_n = 1.0 / (n as f32).sqrt();
        let s_res = 1.0 / ((l * n) as f32).sqrt();

        let mut h_states = Vec::with_capacity(l + 1);
        let mut u_acts = Vec::with_capacity(l);

        let mut h0 = vec![0.0f32; n];
        for r in 0..n {
            let off = r * d;
            let mut acc = self.b_in[r];
            for c in 0..d {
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

    pub fn predict(&self, x: &[f32]) -> usize {
        argmax(&self.forward_with_cache(x, None).probs)
    }

    pub fn loss_on_sample(&self, s: &BlindSample) -> f32 {
        self.forward_with_cache(&s.x, Some(s.y)).loss
    }

    pub fn backward_accumulate(&self, s: &BlindSample, grads: &mut ResNetGrads) {
        let d = self.dim;
        let n = self.width;
        let l = self.depth;
        let s_in = 1.0 / (d as f32).sqrt();
        let s_n = 1.0 / (n as f32).sqrt();
        let s_res = 1.0 / ((l * n) as f32).sqrt();

        let cache = self.forward_with_cache(&s.x, Some(s.y));
        let h_last = &cache.h_states[l];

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

        for li in (0..l).rev() {
            let lay = &self.layers[li];
            let h_in = &cache.h_states[li];
            let u = &cache.u_acts[li];

            du.fill(0.0);
            for r in 0..n {
                let g_r = dh[r] * s_res;
                let off = r * n;
                for c in 0..n {
                    grads.w2[li][off + c] += g_r * u[c];
                    du[c] += lay.w2[off + c] * g_r;
                }
            }
            for r in 0..n {
                da[r] = du[r] * (1.0 - u[r] * u[r]);
                grads.b1[li][r] += da[r] * s_n;
            }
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

        let h0 = &cache.h_states[0];
        for r in 0..n {
            let da0 = dh[r] * (1.0 - h0[r] * h0[r]) * s_in;
            grads.b_in[r] += da0;
            let off = r * d;
            for c in 0..d {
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
                w[i] -= lr * (m[i] / bc1) / ((v[i] / bc2).sqrt() + eps);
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

    pub fn evaluate_acc(&self, samples: &[BlindSample]) -> f64 {
        let mut ok = 0usize;
        for s in samples {
            if self.predict(&s.x) == s.y {
                ok += 1;
            }
        }
        ok as f64 / samples.len().max(1) as f64
    }

    pub fn train_samples(
        &mut self,
        samples: &[BlindSample],
        epochs: usize,
        batch_size: usize,
        base_lr: f32,
        seed: u64,
    ) {
        let mut rng = Rng::new(seed ^ 0xBAAC_57AA);
        let mut grads = ResNetGrads::zeros(self.dim, self.depth, self.width);
        let mut order: Vec<usize> = (0..samples.len()).collect();
        for ep in 0..epochs {
            rng.shuffle(&mut order);
            let frac = (ep as f32) / (epochs.max(1) as f32);
            let lr = base_lr * (0.25 + 0.75 * 0.5 * (1.0 + (std::f32::consts::PI * frac).cos()));
            for chunk in order.chunks(batch_size.max(1)) {
                grads.clear();
                for &idx in chunk {
                    self.backward_accumulate(&samples[idx], &mut grads);
                }
                self.apply_adam(&grads, 1.0 / (chunk.len() as f32), lr, 1e-4);
            }
        }
    }

    pub fn train_continual_eval(
        &mut self,
        tasks: &[TaskDataset],
        epochs_per_task: usize,
        batch_size: usize,
        base_lr: f32,
        seed: u64,
    ) -> ContinualRunResult {
        let t0 = Instant::now();
        let mut peak_accs = Vec::with_capacity(tasks.len());
        for (ti, ds) in tasks.iter().enumerate() {
            self.train_samples(
                &ds.train,
                epochs_per_task,
                batch_size,
                base_lr,
                seed + ti as u64 * 31,
            );
            peak_accs.push(self.evaluate_acc(&ds.test));
        }
        let final_accs: Vec<f64> = tasks.iter().map(|ds| self.evaluate_acc(&ds.test)).collect();
        let train_time_ms = t0.elapsed().as_secs_f64() * 1000.0;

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

        ContinualRunResult {
            variant: "resnet_bp".to_string(),
            depth: self.depth,
            seed,
            peak_accs,
            final_accs,
            mean_final_acc,
            retention_ratio,
            backward_transfer,
            compartments_used: 1,
            reuse_events: 0,
            detected_shifts: 0,
            cp_precision: 0.0,
            cp_recall: 0.0,
            cp_f1: 0.0,
            cp_mean_delay: 0.0,
            init_fb_alignment: 1.0,
            final_fb_alignment: 1.0,
            train_time_ms,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tasks::make_test1_4tasks;

    #[test]
    fn test_resnet_bp_finite_difference_exact() {
        let tasks = make_test1_4tasks(42, 4, 2, None);
        let sample = &tasks[0].train[0];
        let mut net = ResNetBackprop::new(16, 8, 12, 77);
        let mut grads = ResNetGrads::zeros(16, 8, 12);
        net.backward_accumulate(sample, &mut grads);

        let eps = 5e-3f32;
        let checks: [(&str, usize, usize, usize); 5] = [
            ("w_in", 0, 0, 5),
            ("l0_w1", 1, 0, 17),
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
            let num = (lp - lm) / (2.0 * eps);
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
        }
    }
}

//! Variant B: Burstprop-Dendron (Basal/Apical Multiplexing + Kolen-Pollack + Weight Mirroring).
//!
//! ZERO W^T WEIGHT TRANSPORT GUARANTEE:
//!   - Every layer stores strictly separate forward weights `w_fwd` and apical feedback weights `y_fb`,
//!     initialized from INDEPENDENT random streams (`cos(W^T, Y) ~ 0.0` at init).
//!   - Output readout stores strictly separate `w_cls` and `y_cls`, initialized independently.
//!   - During backward apical burst propagation, `w_fwd` and `w_cls` are NEVER READ.
//!   - Feedback weights `y_fb` and `y_cls` align locally to `W^T` ONLY via:
//!       (1) Kolen-Pollack reciprocal local co-activity updates + identical decay `-lambda * Y`,
//!       (2) Local Weight Mirroring noise probes (observing forward postsynaptic response to
//!           local presynaptic Gaussian perturbations, purely local to the synapse).

use std::time::Instant;

use crate::backprop::{build_continual_metrics, compute_evpe_stats, ContinualMetrics, TrainMetrics};
use crate::rng::{argmax, cosine_wt_y, dendron_act, dendron_act_deriv, mean_sq, sigmoid, softmax_inplace, Rng};
use crate::tasks::{Dataset, Sample, D_CTX, D_IN, D_OUT};

#[derive(Debug, Clone)]
struct BurstLayer {
    // Basal forward weights (NEVER read in apical feedback propagation!)
    w_fwd: Vec<f32>, // [N * N]
    b_fwd: Vec<f32>, // [N]
    // Apical context modulation weights
    w_api: Vec<f32>, // [N * D_CTX]
    b_api: Vec<f32>, // [N]
    // Strictly separate apical feedback weights (learned ONLY locally via KP + Weight Mirroring)
    y_fb: Vec<f32>,  // [N * N] maps layer l burst delta -> layer l-1 apical potential
    // Local adaptive statistics for forward weights
    m_fwd: Vec<f32>,
    v_fwd: Vec<f32>,
    m_bf: Vec<f32>,
    v_bf: Vec<f32>,
    m_api: Vec<f32>,
    v_api: Vec<f32>,
    m_ba: Vec<f32>,
    v_ba: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct BurstpropDendron {
    pub depth: usize,
    pub width: usize,
    w_in: Vec<f32>,  // [N * D_IN]
    b_in: Vec<f32>,  // [N]
    layers: Vec<BurstLayer>,
    w_cls: Vec<f32>, // [D_OUT * N]
    b_cls: Vec<f32>, // [D_OUT]
    y_cls: Vec<f32>, // [N * D_OUT] strictly separate output feedback matrix!
    // Local adaptive stats
    m_in: Vec<f32>,
    v_in: Vec<f32>,
    m_bin: Vec<f32>,
    v_bin: Vec<f32>,
    m_cls: Vec<f32>,
    v_cls: Vec<f32>,
    m_bcls: Vec<f32>,
    v_bcls: Vec<f32>,
    step_cnt: u32,
    pub init_alignment: f64,
}

impl BurstpropDendron {
    pub fn new(depth: usize, width: usize, seed: u64) -> Self {
        let mut rng_fwd = Rng::new(seed ^ 0xB045_7F0D);
        // Strictly independent RNG for feedback weights so cos(W^T, Y) ~ 0 at init!
        let mut rng_fb = Rng::new(seed ^ 0xFB00_9911_55AA);

        let w_in = (0..(width * D_IN)).map(|_| rng_fwd.normal(1.0)).collect();
        let b_in = vec![0.0; width];
        let mut layers = Vec::with_capacity(depth);
        for _ in 0..depth {
            layers.push(BurstLayer {
                w_fwd: (0..(width * width)).map(|_| rng_fwd.normal(0.9)).collect(),
                b_fwd: vec![0.0; width],
                w_api: (0..(width * D_CTX)).map(|_| rng_fwd.normal(0.5)).collect(),
                b_api: vec![0.0; width],
                y_fb: (0..(width * width)).map(|_| rng_fb.normal(0.9)).collect(),
                m_fwd: vec![0.0; width * width],
                v_fwd: vec![0.0; width * width],
                m_bf: vec![0.0; width],
                v_bf: vec![0.0; width],
                m_api: vec![0.0; width * D_CTX],
                v_api: vec![0.0; width * D_CTX],
                m_ba: vec![0.0; width],
                v_ba: vec![0.0; width],
            });
        }
        let w_cls = (0..(D_OUT * width)).map(|_| rng_fwd.normal(0.8)).collect();
        let b_cls = vec![0.0; D_OUT];
        let y_cls = (0..(width * D_OUT)).map(|_| rng_fb.normal(0.8)).collect();

        let mut net = Self {
            depth,
            width,
            w_in,
            b_in,
            layers,
            w_cls,
            b_cls,
            y_cls,
            m_in: vec![0.0; width * D_IN],
            v_in: vec![0.0; width * D_IN],
            m_bin: vec![0.0; width],
            v_bin: vec![0.0; width],
            m_cls: vec![0.0; D_OUT * width],
            v_cls: vec![0.0; D_OUT * width],
            m_bcls: vec![0.0; D_OUT],
            v_bcls: vec![0.0; D_OUT],
            step_cnt: 0,
            init_alignment: 0.0,
        };
        net.init_alignment = net.mean_feedback_alignment();
        net
    }

    /// Diagnostic ONLY: computes mean cosine similarity `cos(W_fwd^T, Y_fb)` across all layers + output.
    /// NEVER used in learning or inference.
    pub fn mean_feedback_alignment(&self) -> f64 {
        let n = self.width;
        let mut acc = cosine_wt_y(&self.w_cls, &self.y_cls, D_OUT, n) as f64;
        for lay in &self.layers {
            acc += cosine_wt_y(&lay.w_fwd, &lay.y_fb, n, n) as f64;
        }
        acc / ((self.depth + 1) as f64)
    }

    /// Local Weight Mirroring phase (Akrout et al. 2019):
    /// Injects small isotropic noise `xi ~ N(0, sigma^2 I)` into presynaptic activities,
    /// observes ONLY the forward postsynaptic response `delta_r = f(h + xi) - f(h)`,
    /// and updates `Y_fb` locally via `xi * delta_r^T` (ZERO access to `W^T`!).
    pub fn weight_mirroring_step(&mut self, rng: &mut Rng, n_probes: usize, lr_wm: f32) {
        let n = self.width;
        let s_n = 1.0 / (n as f32).sqrt();
        let sigma = 0.25f32;
        let inv_var = (n as f32).sqrt() / (sigma * sigma * (n_probes.max(1) as f32));
        let mut xi = vec![0.0f32; n];
        let mut dr = vec![0.0f32; n];

        // 1. Align each hidden layer's separate feedback matrix `y_fb`
        for lay in &mut self.layers {
            let mut dy = vec![0.0f32; n * n];
            for _ in 0..n_probes {
                for v in &mut xi {
                    *v = rng.normal(sigma);
                }
                // Forward postsynaptic response change around local baseline
                for r in 0..n {
                    let off = r * n;
                    let mut s_pos = lay.b_fwd[r];
                    let mut s_neg = lay.b_fwd[r];
                    for c in 0..n {
                        let wv = lay.w_fwd[off + c] * xi[c] * s_n;
                        s_pos += wv;
                        s_neg -= wv;
                    }
                    // Symmetric finite probe eliminates even bias terms cleanly (purely forward!)
                    dr[r] = 0.5 * (dendron_act(s_pos) - dendron_act(s_neg));
                }
                for c in 0..n {
                    let xc = xi[c];
                    let yoff = c * n;
                    for r in 0..n {
                        dy[yoff + r] += xc * dr[r];
                    }
                }
            }
            for i in 0..(n * n) {
                lay.y_fb[i] = (1.0 - lr_wm) * lay.y_fb[i] + lr_wm * (dy[i] * inv_var);
            }
        }

        // 2. Align output feedback matrix `y_cls` (`[N x D_OUT]`)
        let mut dy_cls = vec![0.0f32; n * D_OUT];
        let mut dz = [0.0f32; D_OUT];
        for _ in 0..n_probes {
            for v in &mut xi {
                *v = rng.normal(sigma);
            }
            for c in 0..D_OUT {
                let off = c * n;
                let mut acc = 0.0f32;
                for j in 0..n {
                    acc += self.w_cls[off + j] * xi[j];
                }
                dz[c] = acc * s_n;
            }
            for j in 0..n {
                let xj = xi[j];
                let yoff = j * D_OUT;
                for c in 0..D_OUT {
                    dy_cls[yoff + c] += xj * dz[c];
                }
            }
        }
        for i in 0..(n * D_OUT) {
            self.y_cls[i] = (1.0 - lr_wm) * self.y_cls[i] + lr_wm * (dy_cls[i] * inv_var);
        }
    }

    fn forward_basal(
        &self,
        s: &Sample,
    ) -> (Vec<Vec<f32>>, Vec<Vec<f32>>, Vec<Vec<f32>>, Vec<Vec<f32>>, [f32; D_OUT]) {
        let n = self.width;
        let l = self.depth;
        let s_in = 1.0 / (D_IN as f32).sqrt();
        let s_n = 1.0 / (n as f32).sqrt();
        let s_l = 1.0 / (l as f32).sqrt();

        let mut h = Vec::with_capacity(l + 1);
        let mut a_all = Vec::with_capacity(l);
        let mut g_all = Vec::with_capacity(l);
        let mut gd_all = Vec::with_capacity(l);

        let mut h0 = vec![0.0f32; n];
        for r in 0..n {
            let off = r * D_IN;
            let mut acc = self.b_in[r];
            for c in 0..D_IN {
                acc += self.w_in[off + c] * s.x[c];
            }
            h0[r] = (acc * s_in).tanh();
        }
        h.push(h0);

        for lay in &self.layers {
            let h_prev = h.last().unwrap();
            let mut a = vec![0.0f32; n];
            let mut g = vec![0.0f32; n];
            let mut gd = vec![0.0f32; n];
            let mut h_next = h_prev.clone();
            for r in 0..n {
                let off = r * n;
                let mut sb = lay.b_fwd[r];
                for c in 0..n {
                    sb += lay.w_fwd[off + c] * h_prev[c];
                }
                let ar = sb * s_n;
                a[r] = ar;

                let aoff = r * D_CTX;
                let mut sa = lay.b_api[r];
                for k in 0..D_CTX {
                    sa += lay.w_api[aoff + k] * s.ctx[k];
                }
                let ta = sa.tanh();
                let gr = 1.0 + 0.5 * ta;
                g[r] = gr;
                gd[r] = 0.5 * (1.0 - ta * ta);

                h_next[r] += s_l * dendron_act(ar) * gr;
            }
            a_all.push(a);
            g_all.push(g);
            gd_all.push(gd);
            h.push(h_next);
        }

        let h_last = &h[l];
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
        softmax_inplace(&logits, &mut probs);
        (h, a_all, g_all, gd_all, probs)
    }

    pub fn predict(&self, s: &Sample) -> usize {
        let (_, _, _, _, probs) = self.forward_basal(s);
        argmax(&probs)
    }

    pub fn evaluate_acc(&self, samples: &[Sample]) -> f64 {
        let mut ok = 0usize;
        for s in samples {
            if self.predict(s) == s.y {
                ok += 1;
            }
        }
        ok as f64 / samples.len().max(1) as f64
    }

    /// 1-phase coupled basal/apical Burstprop training with Kolen-Pollack + Weight Mirroring.
    /// Strictly ZERO access to `w_fwd^T` or `w_cls^T` in apical feedback propagation!
    pub fn train_dataset(
        &mut self,
        ds: &Dataset,
        epochs: usize,
        batch_size: usize,
        base_lr: f32,
        seed: u64,
    ) -> TrainMetrics {
        let t0 = Instant::now();
        let n = self.width;
        let l = self.depth;
        let s_in = 1.0 / (D_IN as f32).sqrt();
        let s_n = 1.0 / (n as f32).sqrt();
        let s_l = 1.0 / (l as f32).sqrt();
        let beta_burst = 1.2f32;

        let mut rng = Rng::new(seed ^ 0xB045_57AA);

        // Brief pre-training local Weight Mirroring warm-up (spontaneous cortical noise phase, 0 labels!)
        for _ in 0..18 {
            self.weight_mirroring_step(&mut rng, 16, 0.22);
        }

        let mut order: Vec<usize> = (0..ds.train.len()).collect();
        let mut g_in = vec![0.0f32; n * D_IN];
        let mut g_bin = vec![0.0f32; n];
        let mut g_fwd: Vec<Vec<f32>> = (0..l).map(|_| vec![0.0; n * n]).collect();
        let mut g_bf: Vec<Vec<f32>> = (0..l).map(|_| vec![0.0; n]).collect();
        let mut g_api: Vec<Vec<f32>> = (0..l).map(|_| vec![0.0; n * D_CTX]).collect();
        let mut g_ba: Vec<Vec<f32>> = (0..l).map(|_| vec![0.0; n]).collect();
        let mut g_yfb: Vec<Vec<f32>> = (0..l).map(|_| vec![0.0; n * n]).collect();
        let mut g_cls = vec![0.0f32; D_OUT * n];
        let mut g_bcls = vec![0.0f32; D_OUT];
        let mut g_ycls = vec![0.0f32; n * D_OUT];

        let mut u_apical = vec![0.0f32; n];
        let mut u_next = vec![0.0f32; n];
        let mut delta_l = vec![0.0f32; n];

        let mut layer_var_acc = vec![0.0f64; l];
        let mut var_count = 0usize;

        for ep in 0..epochs {
            rng.shuffle(&mut order);
            let frac = (ep as f32) / (epochs.max(1) as f32);
            let lr = base_lr * (0.20 + 0.80 * 0.5 * (1.0 + (std::f32::consts::PI * frac).cos()));
            let measure_this = ep == epochs - 1;
            if measure_this {
                layer_var_acc.fill(0.0);
                var_count = 0;
            }

            for (bi, chunk) in order.chunks(batch_size).enumerate() {
                g_in.fill(0.0);
                g_bin.fill(0.0);
                for li in 0..l {
                    g_fwd[li].fill(0.0);
                    g_bf[li].fill(0.0);
                    g_api[li].fill(0.0);
                    g_ba[li].fill(0.0);
                    g_yfb[li].fill(0.0);
                }
                g_cls.fill(0.0);
                g_bcls.fill(0.0);
                g_ycls.fill(0.0);

                for &idx in chunk {
                    let s = &ds.train[idx];
                    let (h, a_all, g_all, gd_all, probs) = self.forward_basal(s);

                    // Top teaching error e_out = y_onehot - probs
                    let mut e_out = [0.0f32; D_OUT];
                    for c in 0..D_OUT {
                        e_out[c] = (if c == s.y { 1.0 } else { 0.0 }) - probs[c];
                    }

                    // Output forward & Kolen-Pollack reciprocal feedback updates
                    let h_last = &h[l];
                    for c in 0..D_OUT {
                        let ec = e_out[c] * s_n;
                        g_bcls[c] += ec;
                        let off = c * n;
                        for j in 0..n {
                            g_cls[off + j] += ec * h_last[j];
                        }
                    }
                    for j in 0..n {
                        let hj = h_last[j] * s_n;
                        let yoff = j * D_OUT;
                        for c in 0..D_OUT {
                            g_ycls[yoff + c] += hj * e_out[c];
                        }
                    }

                    // Apical top potential via STRICTLY SEPARATE `y_cls` (ZERO access to `w_cls^T`!)
                    for j in 0..n {
                        let yoff = j * D_OUT;
                        let mut acc = 0.0f32;
                        for c in 0..D_OUT {
                            acc += self.y_cls[yoff + c] * e_out[c];
                        }
                        u_apical[j] = acc * s_n;
                    }

                    // Coupled apical burst propagation backward through layers L-1..0 using ONLY `y_fb`!
                    for li in (0..l).rev() {
                        if measure_this {
                            layer_var_acc[li] += mean_sq(&u_apical);
                        }
                        let lay = &self.layers[li];
                        let h_prev = &h[li];
                        let a_l = &a_all[li];
                        let g_l = &g_all[li];
                        let gd_l = &gd_all[li];

                        // Burst probability p_l = sigmoid(beta * u_apical), baseline p_bar = 0.5
                        for r in 0..n {
                            let p_burst = sigmoid(beta_burst * u_apical[r]);
                            let burst_dev = (4.0 / beta_burst) * (p_burst - 0.5);
                            let d_bas = burst_dev * s_l * g_l[r] * dendron_act_deriv(a_l[r]) * s_n;
                            delta_l[r] = d_bas;
                            g_bf[li][r] += d_bas;
                            let off = r * n;
                            for c in 0..n {
                                g_fwd[li][off + c] += d_bas * h_prev[c];
                            }

                            // Apical context gate local update
                            let d_api = burst_dev * s_l * dendron_act(a_l[r]) * gd_l[r];
                            g_ba[li][r] += d_api;
                            let aoff = r * D_CTX;
                            for k in 0..D_CTX {
                                g_api[li][aoff + k] += d_api * s.ctx[k];
                            }
                        }

                        // Kolen-Pollack reciprocal local update on `y_fb` (`h_prev * delta_l^T`)
                        for c in 0..n {
                            let hc = h_prev[c];
                            let yoff = c * n;
                            for r in 0..n {
                                g_yfb[li][yoff + r] += hc * delta_l[r];
                            }
                        }

                        // Propagate apical signal to layer li-1 via identity skip + SEPARATE `y_fb`
                        // (NEVER reads `lay.w_fwd`!)
                        u_next.copy_from_slice(&u_apical);
                        for c in 0..n {
                            let yoff = c * n;
                            let mut acc = 0.0f32;
                            for r in 0..n {
                                acc += lay.y_fb[yoff + r] * delta_l[r];
                            }
                            u_next[c] += acc;
                        }
                        std::mem::swap(&mut u_apical, &mut u_next);
                    }
                    if measure_this {
                        var_count += 1;
                    }

                    // Input encoder receives apical burst potential `u_apical` at layer 0
                    let h0 = &h[0];
                    for r in 0..n {
                        let p0 = sigmoid(beta_burst * u_apical[r]);
                        let b0 = (4.0 / beta_burst) * (p0 - 0.5);
                        let d0 = b0 * (1.0 - h0[r] * h0[r]) * s_in;
                        g_bin[r] += d0;
                        let off = r * D_IN;
                        for c in 0..D_IN {
                            g_in[off + c] += d0 * s.x[c];
                        }
                    }
                }

                // Apply local burst-gated updates (sign convention: ascent on positive teaching signal)
                self.step_cnt += 1;
                let inv_bs = 1.0 / (chunk.len() as f32);
                let b1 = 0.9f32;
                let b2 = 0.999f32;
                let eps_a = 1e-8f32;
                let bc1 = 1.0 - b1.powi(self.step_cnt as i32);
                let bc2 = 1.0 - b2.powi(self.step_cnt as i32);
                let wd_kp = 5e-4f32;

                let step_ascent = |w: &mut [f32], g: &[f32], m: &mut [f32], v: &mut [f32], lr_l: f32, wd_l: f32| {
                    for i in 0..w.len() {
                        let gi = (g[i] * inv_bs).clamp(-5.0, 5.0) - wd_l * w[i];
                        m[i] = b1 * m[i] + (1.0 - b1) * gi;
                        v[i] = b2 * v[i] + (1.0 - b2) * gi * gi;
                        w[i] += lr_l * (m[i] / bc1) / ((v[i] / bc2).sqrt() + eps_a);
                    }
                };

                step_ascent(&mut self.w_in, &g_in, &mut self.m_in, &mut self.v_in, lr, wd_kp);
                step_ascent(&mut self.b_in, &g_bin, &mut self.m_bin, &mut self.v_bin, lr, 0.0);
                for li in 0..l {
                    let lay = &mut self.layers[li];
                    step_ascent(&mut lay.w_fwd, &g_fwd[li], &mut lay.m_fwd, &mut lay.v_fwd, lr, wd_kp);
                    step_ascent(&mut lay.b_fwd, &g_bf[li], &mut lay.m_bf, &mut lay.v_bf, lr, 0.0);
                    step_ascent(&mut lay.w_api, &g_api[li], &mut lay.m_api, &mut lay.v_api, lr, wd_kp);
                    step_ascent(&mut lay.b_api, &g_ba[li], &mut lay.m_ba, &mut lay.v_ba, lr, 0.0);
                    // Kolen-Pollack feedback update with matched decay
                    let lr_kp = lr * 1.5;
                    for i in 0..lay.y_fb.len() {
                        let gy = (g_yfb[li][i] * inv_bs).clamp(-5.0, 5.0) - wd_kp * lay.y_fb[i];
                        lay.y_fb[i] += lr_kp * gy;
                    }
                }
                step_ascent(&mut self.w_cls, &g_cls, &mut self.m_cls, &mut self.v_cls, lr * 1.2, wd_kp);
                step_ascent(&mut self.b_cls, &g_bcls, &mut self.m_bcls, &mut self.v_bcls, lr * 1.2, 0.0);
                let lr_kp_cls = lr * 1.8;
                for i in 0..self.y_cls.len() {
                    let gy = (g_ycls[i] * inv_bs).clamp(-5.0, 5.0) - wd_kp * self.y_cls[i];
                    self.y_cls[i] += lr_kp_cls * gy;
                }

                // Periodic fast local Weight Mirroring micro-cycle keeps Y aligned as W evolves!
                if bi % 8 == 0 {
                    self.weight_mirroring_step(&mut rng, 4, 0.08);
                }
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
        let final_fb_alignment = self.mean_feedback_alignment();

        TrainMetrics {
            variant: "burstprop_dendron".to_string(),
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
            init_fb_alignment: self.init_alignment,
            final_fb_alignment,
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
        let mut peak_accs = Vec::with_capacity(tasks.len());
        for (ti, ds) in tasks.iter().enumerate() {
            let _ = self.train_dataset(ds, epochs_per_task, batch_size, base_lr, seed + ti as u64 * 43);
            peak_accs.push(self.evaluate_acc(&ds.test));
        }
        let final_accs: Vec<f64> = tasks.iter().map(|ds| self.evaluate_acc(&ds.test)).collect();
        let train_time_ms = t0.elapsed().as_secs_f64() * 1000.0;
        build_continual_metrics("burstprop_dendron", self.depth, seed, peak_accs, final_accs, train_time_ms)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_burstprop_no_wt_init_and_local_alignment() {
        let mut net = BurstpropDendron::new(12, 32, 202);
        // Initially Y_fb and W_fwd are completely independent: |cos(W^T, Y)| must be near 0!
        assert!(
            net.init_alignment.abs() < 0.15,
            "Init feedback alignment {} too large; Y must be independent of W^T!",
            net.init_alignment
        );
        let mut rng = Rng::new(777);
        for _ in 0..30 {
            net.weight_mirroring_step(&mut rng, 16, 0.20);
        }
        let aligned = net.mean_feedback_alignment();
        assert!(
            aligned > 0.65,
            "Local Weight Mirroring must align separate Y_fb to W^T without W^T access, got {}",
            aligned
        );
    }
}

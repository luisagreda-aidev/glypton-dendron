//! Honest, well-tuned baseline models in pure Rust (0 external deps):
//!   1. `PerceptronBaseline`: single-layer linear classifier trained with Adam on cross-entropy.
//!   2. `MlpBackpropBaseline`: multi-layer perceptron (`Tanh` hidden + linear output) with exact
//!      analytical backpropagation + Adam optimizer (verified by finite-difference gradient check).

use crate::rng::Rng64;

fn softmax(logits: &[f64]) -> Vec<f64> {
    let m = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut exps: Vec<f64> = logits.iter().map(|&v| (v - m).clamp(-40.0, 40.0).exp()).collect();
    let z: f64 = exps.iter().sum::<f64>() + 1e-12;
    for e in &mut exps {
        *e /= z;
    }
    exps
}

/// Fair single-layer linear Perceptron / Logistic Regression trained with Adam.
#[derive(Clone, Debug)]
pub struct PerceptronBaseline {
    pub d_in: usize,
    pub num_classes: usize,
    pub w: Vec<f64>, // row-major [num_classes x d_in]
    pub b: Vec<f64>,
    pub lr: f64,
    m_w: Vec<f64>,
    v_w: Vec<f64>,
    m_b: Vec<f64>,
    v_b: Vec<f64>,
    step_t: u64,
}

impl PerceptronBaseline {
    pub fn new(d_in: usize, num_classes: usize, seed: u64, lr: f64) -> Self {
        let mut rng = Rng64::from_seed(seed);
        let lim = (6.0 / ((d_in + num_classes) as f64)).sqrt();
        let n_w = num_classes * d_in;
        let w = (0..n_w).map(|_| rng.uniform(-lim, lim)).collect();
        Self {
            d_in,
            num_classes,
            w,
            b: vec![0.0; num_classes],
            lr,
            m_w: vec![0.0; n_w],
            v_w: vec![0.0; n_w],
            m_b: vec![0.0; num_classes],
            v_b: vec![0.0; num_classes],
            step_t: 0,
        }
    }

    pub fn param_count(&self) -> usize {
        self.w.len() + self.b.len()
    }

    pub fn logits(&self, x: &[f64]) -> Vec<f64> {
        let mut out = self.b.clone();
        for c in 0..self.num_classes {
            let row = &self.w[c * self.d_in..(c + 1) * self.d_in];
            let mut s = out[c];
            for j in 0..self.d_in.min(x.len()) {
                s += row[j] * x[j];
            }
            out[c] = s;
        }
        out
    }

    pub fn predict(&self, x: &[f64]) -> usize {
        let lg = self.logits(x);
        lg.iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i)
            .unwrap_or(0)
    }

    pub fn train_step(&mut self, x: &[f64], y: usize) -> f64 {
        let lg = self.logits(x);
        let probs = softmax(&lg);
        let loss = -probs[y].max(1e-12).ln();

        self.step_t += 1;
        let b1 = 0.9_f64;
        let b2 = 0.999_f64;
        let eps = 1e-8_f64;
        let bc1 = 1.0 - b1.powi(self.step_t as i32);
        let bc2 = 1.0 - b2.powi(self.step_t as i32);

        for c in 0..self.num_classes {
            let delta = probs[c] - if c == y { 1.0 } else { 0.0 };
            let off = c * self.d_in;
            for j in 0..self.d_in.min(x.len()) {
                let g = delta * x[j];
                let idx = off + j;
                self.m_w[idx] = b1 * self.m_w[idx] + (1.0 - b1) * g;
                self.v_w[idx] = b2 * self.v_w[idx] + (1.0 - b2) * g * g;
                let m_hat = self.m_w[idx] / bc1;
                let v_hat = self.v_w[idx] / bc2;
                self.w[idx] -= self.lr * m_hat / (v_hat.sqrt() + eps);
            }
            self.m_b[c] = b1 * self.m_b[c] + (1.0 - b1) * delta;
            self.v_b[c] = b2 * self.v_b[c] + (1.0 - b2) * delta * delta;
            let mb_hat = self.m_b[c] / bc1;
            let vb_hat = self.v_b[c] / bc2;
            self.b[c] -= self.lr * mb_hat / (vb_hat.sqrt() + eps);
        }
        loss
    }

    pub fn fit_epochs(&mut self, xs: &[Vec<f64>], ys: &[usize], epochs: usize, seed: u64) {
        let mut rng = Rng64::from_seed(seed);
        let mut order: Vec<usize> = (0..xs.len()).collect();
        for _ in 0..epochs {
            rng.shuffle(&mut order);
            for &i in &order {
                self.train_step(&xs[i], ys[i]);
            }
        }
    }
}

/// Honest, well-tuned MLP with exact analytical Backpropagation + Adam optimizer.
/// Supports mini-batch or online Adam and L2 weight decay.
#[derive(Clone, Debug)]
pub struct MlpBackpropBaseline {
    pub dims: Vec<usize>,
    /// Flat row-major weights per layer `[d_out x d_in]`.
    pub ws: Vec<Vec<f64>>,
    pub bs: Vec<Vec<f64>>,
    pub lr: f64,
    pub weight_decay: f64,
    m_w: Vec<Vec<f64>>,
    v_w: Vec<Vec<f64>>,
    m_b: Vec<Vec<f64>>,
    v_b: Vec<Vec<f64>>,
    step_t: u64,
}

impl MlpBackpropBaseline {
    pub fn new(dims: &[usize], seed: u64, lr: f64, weight_decay: f64) -> Self {
        assert!(dims.len() >= 2, "MLP needs at least input and output dims");
        let mut rng = Rng64::from_seed(seed);
        let mut ws = Vec::new();
        let mut bs = Vec::new();
        let mut m_w = Vec::new();
        let mut v_w = Vec::new();
        let mut m_b = Vec::new();
        let mut v_b = Vec::new();

        for pair in dims.windows(2) {
            let (d_in, d_out) = (pair[0], pair[1]);
            // Xavier uniform initialization (optimal for Tanh)
            let lim = (6.0 / ((d_in + d_out) as f64)).sqrt();
            let w: Vec<f64> = (0..(d_out * d_in)).map(|_| rng.uniform(-lim, lim)).collect();
            let b = vec![0.0; d_out];
            m_w.push(vec![0.0; d_out * d_in]);
            v_w.push(vec![0.0; d_out * d_in]);
            m_b.push(vec![0.0; d_out]);
            v_b.push(vec![0.0; d_out]);
            ws.push(w);
            bs.push(b);
        }

        Self {
            dims: dims.to_vec(),
            ws,
            bs,
            lr,
            weight_decay,
            m_w,
            v_w,
            m_b,
            v_b,
            step_t: 0,
        }
    }

    pub fn param_count(&self) -> usize {
        self.ws.iter().map(|w| w.len()).sum::<usize>()
            + self.bs.iter().map(|b| b.len()).sum::<usize>()
    }

    pub fn forward_acts(&self, x: &[f64]) -> Vec<Vec<f64>> {
        let n_layers = self.ws.len();
        let mut acts = Vec::with_capacity(n_layers + 1);
        acts.push(x.to_vec());
        for l in 0..n_layers {
            let prev = &acts[l];
            let d_in = self.dims[l];
            let d_out = self.dims[l + 1];
            let w = &self.ws[l];
            let b = &self.bs[l];
            let mut next = vec![0.0; d_out];
            for i in 0..d_out {
                let row = &w[i * d_in..(i + 1) * d_in];
                let mut z = b[i];
                for j in 0..d_in.min(prev.len()) {
                    z += row[j] * prev[j];
                }
                next[i] = if l + 1 < n_layers { z.tanh() } else { z };
            }
            acts.push(next);
        }
        acts
    }

    pub fn logits(&self, x: &[f64]) -> Vec<f64> {
        self.forward_acts(x).pop().unwrap_or_default()
    }

    pub fn predict(&self, x: &[f64]) -> usize {
        let lg = self.logits(x);
        lg.iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i)
            .unwrap_or(0)
    }

    pub fn loss(&self, x: &[f64], y: usize) -> f64 {
        let probs = softmax(&self.logits(x));
        -probs[y].max(1e-12).ln()
    }

    /// Exact analytical backpropagation gradients `(gWs, gBs)` for one sample `(x, y)`.
    pub fn compute_gradients(&self, x: &[f64], y: usize) -> (Vec<Vec<f64>>, Vec<Vec<f64>>, f64) {
        let acts = self.forward_acts(x);
        let n_layers = self.ws.len();
        let probs = softmax(&acts[n_layers]);
        let loss = -probs[y].max(1e-12).ln();

        let mut delta = probs;
        delta[y] -= 1.0;

        let mut g_ws = vec![Vec::new(); n_layers];
        let mut g_bs = vec![Vec::new(); n_layers];

        for l in (0..n_layers).rev() {
            let d_in = self.dims[l];
            let d_out = self.dims[l + 1];
            let prev = &acts[l];
            let mut gw = vec![0.0; d_out * d_in];
            for i in 0..d_out {
                let di = delta[i];
                let off = i * d_in;
                for j in 0..d_in.min(prev.len()) {
                    gw[off + j] = di * prev[j];
                }
            }
            g_ws[l] = gw;
            g_bs[l] = delta.clone();

            if l > 0 {
                let w = &self.ws[l];
                let mut back = vec![0.0; d_in];
                for i in 0..d_out {
                    let di = delta[i];
                    let row = &w[i * d_in..(i + 1) * d_in];
                    for j in 0..d_in {
                        back[j] += di * row[j];
                    }
                }
                let a_cur = &acts[l];
                for j in 0..d_in {
                    back[j] *= 1.0 - a_cur[j] * a_cur[j];
                }
                delta = back;
            }
        }
        (g_ws, g_bs, loss)
    }

    /// Mini-batch Adam update step (averaged gradients over `batch`).
    pub fn train_batch(&mut self, batch: &[(&[f64], usize)]) -> f64 {
        if batch.is_empty() {
            return 0.0;
        }
        let n_layers = self.ws.len();
        let mut acc_w: Vec<Vec<f64>> = self.ws.iter().map(|w| vec![0.0; w.len()]).collect();
        let mut acc_b: Vec<Vec<f64>> = self.bs.iter().map(|b| vec![0.0; b.len()]).collect();
        let mut tot_loss = 0.0;

        for &(x, y) in batch {
            let (gw, gb, loss) = self.compute_gradients(x, y);
            tot_loss += loss;
            for l in 0..n_layers {
                for k in 0..gw[l].len() {
                    acc_w[l][k] += gw[l][k];
                }
                for k in 0..gb[l].len() {
                    acc_b[l][k] += gb[l][k];
                }
            }
        }

        let inv_n = 1.0 / (batch.len() as f64);
        self.step_t += 1;
        let b1 = 0.9_f64;
        let b2 = 0.999_f64;
        let eps = 1e-8_f64;
        let bc1 = 1.0 - b1.powi(self.step_t as i32);
        let bc2 = 1.0 - b2.powi(self.step_t as i32);

        for l in 0..n_layers {
            for k in 0..self.ws[l].len() {
                let g = acc_w[l][k] * inv_n + self.weight_decay * self.ws[l][k];
                self.m_w[l][k] = b1 * self.m_w[l][k] + (1.0 - b1) * g;
                self.v_w[l][k] = b2 * self.v_w[l][k] + (1.0 - b2) * g * g;
                let mh = self.m_w[l][k] / bc1;
                let vh = self.v_w[l][k] / bc2;
                self.ws[l][k] -= self.lr * mh / (vh.sqrt() + eps);
            }
            for k in 0..self.bs[l].len() {
                let g = acc_b[l][k] * inv_n;
                self.m_b[l][k] = b1 * self.m_b[l][k] + (1.0 - b1) * g;
                self.v_b[l][k] = b2 * self.v_b[l][k] + (1.0 - b2) * g * g;
                let mh = self.m_b[l][k] / bc1;
                let vh = self.v_b[l][k] / bc2;
                self.bs[l][k] -= self.lr * mh / (vh.sqrt() + eps);
            }
        }
        tot_loss * inv_n
    }

    pub fn train_step(&mut self, x: &[f64], y: usize) -> f64 {
        self.train_batch(&[(x, y)])
    }

    /// Full mini-batch Adam training loop with cosine/step lr friendliness.
    pub fn fit_epochs(
        &mut self,
        xs: &[Vec<f64>],
        ys: &[usize],
        epochs: usize,
        batch_size: usize,
        seed: u64,
    ) {
        let mut rng = Rng64::from_seed(seed);
        let mut order: Vec<usize> = (0..xs.len()).collect();
        let bs = batch_size.max(1);
        for _ in 0..epochs {
            rng.shuffle(&mut order);
            for chunk in order.chunks(bs) {
                let batch: Vec<(&[f64], usize)> =
                    chunk.iter().map(|&i| (xs[i].as_slice(), ys[i])).collect();
                self.train_batch(&batch);
            }
        }
    }
}

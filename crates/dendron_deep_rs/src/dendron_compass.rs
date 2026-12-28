//! Brújula-Dendrón (0 Backpropagation, 0 W^T Weight Transport) for `B5-EvoCausal` (EXP-D5).
//!
//! Architecture (~51,890 forward inference f32 parameters — comparable to EvoCausal's 46,147):
//!   - Equivariant Basal+Apical Encoder: `phi_ops[i] (48)` gated by `world_ctx (32)` -> `h_0[i] (64)`
//!   - 3-Layer Equivariant muPC-Dendron Residual Stack (`L=3`, `1/sqrt(L)` scaled):
//!       input `[h_{l-1,i}, h_{l-1,i} - mean(h_{l-1}), world_ctx]` (160) -> `64`
//!   - Permutation-Invariant Schema Head: `[mean(h_L), max(h_L), world_ctx]` (160) -> `48` -> `8`
//!   - Schema-Conditioned Dendritic Op Head: `[h_L[i], phi_ops[i], e_schema[s]]` (128) -> `58`
//!
//! ZERO BACKPROPAGATION & ZERO W^T TRANSPORT:
//!   - Readouts learn directly via local delta + contrastive rival burst inhibition.
//!   - Hidden equivariant layers learn via Burstprop apical multiplexing with STRICTLY SEPARATE
//!     feedback matrices (`y_s2`, `y_s1`, `y_op_h`, `y_op_e`, `y_layer[l]`, `y_aux[l]`) aligned
//!     purely locally via Kolen-Pollack + Weight Mirroring (NEVER reading W^T!).
//!   - Intermediate local predictive supervision at layers 1 and 2 speeds 0-backprop convergence.
//!   - Local metaplasticity (stiffness + anchor) prevents forgetting across 5 Mini-AZR Sleep rounds.

use std::time::Instant;

use crate::evocausal_dsl::{
    catalog, schema_compat_templates, CompiledWorld, MacroLib, StateProgram, N_SCHEMAS,
    N_TEMPLATES,
};
use crate::evocausal_features::{
    aux_program_log_reward, dream_world, extract_equivariant_features, DreamWorld, D_OP, D_WORLD,
};
use crate::evocausal_search::{synthesize_with_scores, CompassScores, SearchConfig, SearchMode};
use crate::json_io::{sha256_hex, JsonVal};
use crate::rng::{cosine_wt_y, dendron_act, dendron_act_deriv, sigmoid, softmax_vec, Rng};

pub const H_DIM: usize = 64;
pub const N_COMP_LAYERS: usize = 3;
pub const LAYER_IN: usize = H_DIM * 2 + D_WORLD; // 160
pub const SCHEMA_IN: usize = H_DIM * 2 + D_WORLD; // 160
pub const SCHEMA_MID: usize = 48;
pub const D_SCHEMA_CTX: usize = 16;
pub const OP_HEAD_IN: usize = H_DIM + D_OP + D_SCHEMA_CTX; // 128

#[derive(Debug, Clone)]
pub struct DendronCompass {
    // 1. Equivariant Basal + Apical Encoder (48->64 + 32->64 = 5,248 params)
    pub w_enc: Vec<f32>,  // [H_DIM * D_OP]
    pub b_enc: Vec<f32>,  // [H_DIM]
    pub w_api0: Vec<f32>, // [H_DIM * D_WORLD]
    pub b_api0: Vec<f32>, // [H_DIM]

    // 2. 3-Layer Equivariant muPC-Dendron Residual Stack (3 * 10,304 = 30,912 params)
    pub w_layers: Vec<Vec<f32>>, // each [H_DIM * LAYER_IN]
    pub b_layers: Vec<Vec<f32>>, // each [H_DIM]
    // Strictly separate apical feedback for each residual layer (maps H_DIM delta -> H_DIM prev apical, ZERO W^T!)
    pub y_layers: Vec<Vec<f32>>, // each [H_DIM * H_DIM] (for the h_{l-1,i} block of LAYER_IN)

    // 3. Schema Head (160->48->8 = 8,120 params)
    pub w_s1: Vec<f32>, // [SCHEMA_MID * SCHEMA_IN]
    pub b_s1: Vec<f32>, // [SCHEMA_MID]
    pub w_s2: Vec<f32>, // [N_SCHEMAS * SCHEMA_MID]
    pub b_s2: Vec<f32>, // [N_SCHEMAS]
    // Strictly separate feedback for Schema Head (ZERO W^T!)
    pub y_s2: Vec<f32>, // [SCHEMA_MID * N_SCHEMAS]
    pub y_s1: Vec<f32>, // [H_DIM * SCHEMA_MID] (maps schema hidden burst -> op embedding apical)

    // 4. Schema Embedding (8 * 16 = 128 params)
    pub e_schema: Vec<f32>, // [N_SCHEMAS * D_SCHEMA_CTX]

    // 5. Schema-Conditioned Dendritic Op Head (128 -> 58 = 7,482 params)
    pub w_op: Vec<f32>, // [N_TEMPLATES * OP_HEAD_IN]
    pub b_op: Vec<f32>, // [N_TEMPLATES]
    // Strictly separate feedback for Op Head (ZERO W^T!)
    pub y_op_h: Vec<f32>, // [H_DIM * N_TEMPLATES]
    pub y_op_e: Vec<f32>, // [D_SCHEMA_CTX * N_TEMPLATES]

    // 6. Intermediate Local Predictive Supervision Readouts (training-only local helpers, 0 W^T!)
    aux_w_op: Vec<Vec<f32>>, // [N_COMP_LAYERS - 1][N_TEMPLATES * (H_DIM + D_SCHEMA_CTX)]
    aux_b_op: Vec<Vec<f32>>, // [N_COMP_LAYERS - 1][N_TEMPLATES]
    aux_y_op: Vec<Vec<f32>>, // [N_COMP_LAYERS - 1][H_DIM * N_TEMPLATES]

    // 7. Local Metaplastic Consolidation State (anti-forgetting across Sleep rounds, ZERO replay!)
    stiff_op: Vec<f32>,
    anchor_op: Vec<f32>,
    stiff_s2: Vec<f32>,
    anchor_s2: Vec<f32>,
    pub init_fb_alignment: f64,
}

struct CompassLocalOpt {
    m_enc: Vec<f32>,
    v_enc: Vec<f32>,
    m_benc: Vec<f32>,
    v_benc: Vec<f32>,
    m_api0: Vec<f32>,
    v_api0: Vec<f32>,
    m_bapi0: Vec<f32>,
    v_bapi0: Vec<f32>,
    m_wl: Vec<Vec<f32>>,
    v_wl: Vec<Vec<f32>>,
    m_bl: Vec<Vec<f32>>,
    v_bl: Vec<Vec<f32>>,
    m_s1: Vec<f32>,
    v_s1: Vec<f32>,
    m_bs1: Vec<f32>,
    v_bs1: Vec<f32>,
    m_s2: Vec<f32>,
    v_s2: Vec<f32>,
    m_bs2: Vec<f32>,
    v_bs2: Vec<f32>,
    m_es: Vec<f32>,
    v_es: Vec<f32>,
    m_op: Vec<f32>,
    v_op: Vec<f32>,
    m_bop: Vec<f32>,
    v_bop: Vec<f32>,
    m_aux_w: Vec<Vec<f32>>,
    v_aux_w: Vec<Vec<f32>>,
    m_aux_b: Vec<Vec<f32>>,
    v_aux_b: Vec<Vec<f32>>,
    imp_op: Vec<f32>,
    imp_s2: Vec<f32>,
    step: u32,
}

impl CompassLocalOpt {
    fn new() -> Self {
        let n_aux = N_COMP_LAYERS - 1;
        let aux_in = H_DIM + D_SCHEMA_CTX;
        Self {
            m_enc: vec![0.0; H_DIM * D_OP],
            v_enc: vec![0.0; H_DIM * D_OP],
            m_benc: vec![0.0; H_DIM],
            v_benc: vec![0.0; H_DIM],
            m_api0: vec![0.0; H_DIM * D_WORLD],
            v_api0: vec![0.0; H_DIM * D_WORLD],
            m_bapi0: vec![0.0; H_DIM],
            v_bapi0: vec![0.0; H_DIM],
            m_wl: (0..N_COMP_LAYERS).map(|_| vec![0.0; H_DIM * LAYER_IN]).collect(),
            v_wl: (0..N_COMP_LAYERS).map(|_| vec![0.0; H_DIM * LAYER_IN]).collect(),
            m_bl: (0..N_COMP_LAYERS).map(|_| vec![0.0; H_DIM]).collect(),
            v_bl: (0..N_COMP_LAYERS).map(|_| vec![0.0; H_DIM]).collect(),
            m_s1: vec![0.0; SCHEMA_MID * SCHEMA_IN],
            v_s1: vec![0.0; SCHEMA_MID * SCHEMA_IN],
            m_bs1: vec![0.0; SCHEMA_MID],
            v_bs1: vec![0.0; SCHEMA_MID],
            m_s2: vec![0.0; N_SCHEMAS * SCHEMA_MID],
            v_s2: vec![0.0; N_SCHEMAS * SCHEMA_MID],
            m_bs2: vec![0.0; N_SCHEMAS],
            v_bs2: vec![0.0; N_SCHEMAS],
            m_es: vec![0.0; N_SCHEMAS * D_SCHEMA_CTX],
            v_es: vec![0.0; N_SCHEMAS * D_SCHEMA_CTX],
            m_op: vec![0.0; N_TEMPLATES * OP_HEAD_IN],
            v_op: vec![0.0; N_TEMPLATES * OP_HEAD_IN],
            m_bop: vec![0.0; N_TEMPLATES],
            v_bop: vec![0.0; N_TEMPLATES],
            m_aux_w: (0..n_aux).map(|_| vec![0.0; N_TEMPLATES * aux_in]).collect(),
            v_aux_w: (0..n_aux).map(|_| vec![0.0; N_TEMPLATES * aux_in]).collect(),
            m_aux_b: (0..n_aux).map(|_| vec![0.0; N_TEMPLATES]).collect(),
            v_aux_b: (0..n_aux).map(|_| vec![0.0; N_TEMPLATES]).collect(),
            imp_op: vec![0.0; N_TEMPLATES * OP_HEAD_IN],
            imp_s2: vec![0.0; N_SCHEMAS * SCHEMA_MID],
            step: 0,
        }
    }
}

struct DendronForward {
    z0: Vec<[f32; H_DIM]>,
    g0: [f32; H_DIM],
    gd0: [f32; H_DIM],
    h_layers: Vec<Vec<[f32; H_DIM]>>, // len = N_COMP_LAYERS + 1 (h_0 .. h_L)
    x_layers: Vec<Vec<[f32; LAYER_IN]>>,
    a_layers: Vec<Vec<[f32; H_DIM]>>,
    xs: [f32; SCHEMA_IN],
    as1_pre: [f32; SCHEMA_MID],
    as1: [f32; SCHEMA_MID],
    schema_logits: [f32; N_SCHEMAS],
}

fn init_norm(rng: &mut Rng, rows: usize, cols: usize, scale: f32) -> Vec<f32> {
    let std = scale / (cols.max(1) as f32).sqrt();
    (0..(rows * cols)).map(|_| rng.normal(std)).collect()
}

impl DendronCompass {
    pub fn new(seed: u64) -> Self {
        let mut rng_fwd = Rng::new(seed ^ 0xDE4D_C049);
        // Strictly independent RNG for feedback weights so cos(W^T, Y) ~ 0 at init!
        let mut rng_fb = Rng::new(seed ^ 0xFB42_DE4D_9123);

        let w_enc = init_norm(&mut rng_fwd, H_DIM, D_OP, 1.0);
        let b_enc = vec![0.0; H_DIM];
        let w_api0 = init_norm(&mut rng_fwd, H_DIM, D_WORLD, 0.7);
        let b_api0 = vec![0.0; H_DIM];

        let mut w_layers = Vec::with_capacity(N_COMP_LAYERS);
        let mut b_layers = Vec::with_capacity(N_COMP_LAYERS);
        let mut y_layers = Vec::with_capacity(N_COMP_LAYERS);
        for _ in 0..N_COMP_LAYERS {
            w_layers.push(init_norm(&mut rng_fwd, H_DIM, LAYER_IN, 0.9));
            b_layers.push(vec![0.0; H_DIM]);
            y_layers.push(init_norm(&mut rng_fb, H_DIM, H_DIM, 0.9));
        }

        let w_s1 = init_norm(&mut rng_fwd, SCHEMA_MID, SCHEMA_IN, 1.0);
        let b_s1 = vec![0.0; SCHEMA_MID];
        let w_s2 = init_norm(&mut rng_fwd, N_SCHEMAS, SCHEMA_MID, 0.8);
        let b_s2 = vec![0.0; N_SCHEMAS];
        let y_s2 = init_norm(&mut rng_fb, SCHEMA_MID, N_SCHEMAS, 0.8);
        let y_s1 = init_norm(&mut rng_fb, H_DIM, SCHEMA_MID, 0.9);

        let e_schema = init_norm(&mut rng_fwd, N_SCHEMAS, D_SCHEMA_CTX, 1.0);
        let w_op = init_norm(&mut rng_fwd, N_TEMPLATES, OP_HEAD_IN, 0.8);
        let b_op = vec![0.0; N_TEMPLATES];
        let y_op_h = init_norm(&mut rng_fb, H_DIM, N_TEMPLATES, 0.8);
        let y_op_e = init_norm(&mut rng_fb, D_SCHEMA_CTX, N_TEMPLATES, 0.8);

        let n_aux = N_COMP_LAYERS - 1;
        let aux_in = H_DIM + D_SCHEMA_CTX;
        let mut aux_w_op = Vec::with_capacity(n_aux);
        let mut aux_b_op = Vec::with_capacity(n_aux);
        let mut aux_y_op = Vec::with_capacity(n_aux);
        for _ in 0..n_aux {
            aux_w_op.push(init_norm(&mut rng_fwd, N_TEMPLATES, aux_in, 0.8));
            aux_b_op.push(vec![0.0; N_TEMPLATES]);
            aux_y_op.push(init_norm(&mut rng_fb, H_DIM, N_TEMPLATES, 0.8));
        }

        let anchor_op = w_op.clone();
        let anchor_s2 = w_s2.clone();

        let mut c = Self {
            w_enc,
            b_enc,
            w_api0,
            b_api0,
            w_layers,
            b_layers,
            y_layers,
            w_s1,
            b_s1,
            w_s2,
            b_s2,
            y_s2,
            y_s1,
            e_schema,
            w_op,
            b_op,
            y_op_h,
            y_op_e,
            aux_w_op,
            aux_b_op,
            aux_y_op,
            stiff_op: vec![0.0; N_TEMPLATES * OP_HEAD_IN],
            anchor_op,
            stiff_s2: vec![0.0; N_SCHEMAS * SCHEMA_MID],
            anchor_s2,
            init_fb_alignment: 0.0,
        };
        c.init_fb_alignment = c.mean_feedback_alignment();
        c
    }

    /// Exact forward inference parameter count (verified in `[30_000, 60_000]`).
    pub fn param_count(&self) -> usize {
        self.w_enc.len()
            + self.b_enc.len()
            + self.w_api0.len()
            + self.b_api0.len()
            + self.w_layers.iter().map(|v| v.len()).sum::<usize>()
            + self.b_layers.iter().map(|v| v.len()).sum::<usize>()
            + self.w_s1.len()
            + self.b_s1.len()
            + self.w_s2.len()
            + self.b_s2.len()
            + self.e_schema.len()
            + self.w_op.len()
            + self.b_op.len()
    }

    /// Diagnostic ONLY: cosine similarity between forward weights' transposes and separate feedback matrices.
    pub fn mean_feedback_alignment(&self) -> f64 {
        let mut acc = cosine_wt_y(&self.w_s2, &self.y_s2, N_SCHEMAS, SCHEMA_MID) as f64;
        // w_op's first H_DIM columns correspond to y_op_h
        let mut w_op_h = vec![0.0f32; N_TEMPLATES * H_DIM];
        for t in 0..N_TEMPLATES {
            let off = t * OP_HEAD_IN;
            w_op_h[t * H_DIM..(t + 1) * H_DIM].copy_from_slice(&self.w_op[off..off + H_DIM]);
        }
        acc += cosine_wt_y(&w_op_h, &self.y_op_h, N_TEMPLATES, H_DIM) as f64;
        // w_layers[l]'s first H_DIM columns correspond to y_layers[l]
        for l in 0..N_COMP_LAYERS {
            let mut wl_h = vec![0.0f32; H_DIM * H_DIM];
            for r in 0..H_DIM {
                let off = r * LAYER_IN;
                wl_h[r * H_DIM..(r + 1) * H_DIM].copy_from_slice(&self.w_layers[l][off..off + H_DIM]);
            }
            acc += cosine_wt_y(&wl_h, &self.y_layers[l], H_DIM, H_DIM) as f64;
        }
        acc / ((N_COMP_LAYERS + 2) as f64)
    }

    /// Local Weight Mirroring alignment of all separate feedback matrices (ZERO W^T access!).
    pub fn weight_mirroring_step(&mut self, rng: &mut Rng, n_probes: usize, lr_wm: f32) {
        let sigma = 0.25f32;
        let inv_v = 1.0 / (sigma * sigma * (n_probes.max(1) as f32));

        // 1. Align y_s2 ([SCHEMA_MID x N_SCHEMAS]) using forward probe through w_s2
        {
            let mut xi = [0.0f32; SCHEMA_MID];
            let mut dz = [0.0f32; N_SCHEMAS];
            let mut acc = vec![0.0f32; SCHEMA_MID * N_SCHEMAS];
            for _ in 0..n_probes {
                for v in &mut xi {
                    *v = rng.normal(sigma);
                }
                for s in 0..N_SCHEMAS {
                    let off = s * SCHEMA_MID;
                    let mut sum = 0.0f32;
                    for c in 0..SCHEMA_MID {
                        sum += self.w_s2[off + c] * xi[c];
                    }
                    dz[s] = sum;
                }
                for c in 0..SCHEMA_MID {
                    let xc = xi[c];
                    let yoff = c * N_SCHEMAS;
                    for s in 0..N_SCHEMAS {
                        acc[yoff + s] += xc * dz[s];
                    }
                }
            }
            for i in 0..self.y_s2.len() {
                self.y_s2[i] = (1.0 - lr_wm) * self.y_s2[i] + lr_wm * (acc[i] * inv_v);
            }
        }

        // 2. Align y_s1 ([H_DIM x SCHEMA_MID]) using forward probe on mean_h block of w_s1
        {
            let mut xi = [0.0f32; H_DIM];
            let mut dr = [0.0f32; SCHEMA_MID];
            let mut acc = vec![0.0f32; H_DIM * SCHEMA_MID];
            for _ in 0..n_probes {
                for v in &mut xi {
                    *v = rng.normal(sigma);
                }
                for r in 0..SCHEMA_MID {
                    let off = r * SCHEMA_IN;
                    let mut sum = 0.0f32;
                    for c in 0..H_DIM {
                        sum += self.w_s1[off + c] * xi[c];
                    }
                    dr[r] = 0.5 * (dendron_act(self.b_s1[r] + sum) - dendron_act(self.b_s1[r] - sum));
                }
                for c in 0..H_DIM {
                    let xc = xi[c];
                    let yoff = c * SCHEMA_MID;
                    for r in 0..SCHEMA_MID {
                        acc[yoff + r] += xc * dr[r];
                    }
                }
            }
            for i in 0..self.y_s1.len() {
                self.y_s1[i] = (1.0 - lr_wm) * self.y_s1[i] + lr_wm * (acc[i] * inv_v);
            }
        }

        // 3. Align y_op_h ([H_DIM x N_TEMPLATES]) and y_op_e ([D_SCHEMA_CTX x N_TEMPLATES])
        {
            let mut xi_h = [0.0f32; H_DIM];
            let mut xi_e = [0.0f32; D_SCHEMA_CTX];
            let mut dz = [0.0f32; N_TEMPLATES];
            let mut acc_h = vec![0.0f32; H_DIM * N_TEMPLATES];
            let mut acc_e = vec![0.0f32; D_SCHEMA_CTX * N_TEMPLATES];
            let e_start = H_DIM + D_OP;
            for _ in 0..n_probes {
                for v in &mut xi_h {
                    *v = rng.normal(sigma);
                }
                for v in &mut xi_e {
                    *v = rng.normal(sigma);
                }
                for t in 0..N_TEMPLATES {
                    let off = t * OP_HEAD_IN;
                    let mut sh = 0.0f32;
                    for c in 0..H_DIM {
                        sh += self.w_op[off + c] * xi_h[c];
                    }
                    let mut se = 0.0f32;
                    for c in 0..D_SCHEMA_CTX {
                        se += self.w_op[off + e_start + c] * xi_e[c];
                    }
                    dz[t] = sh + se;
                }
                for c in 0..H_DIM {
                    let xc = xi_h[c];
                    let yoff = c * N_TEMPLATES;
                    for t in 0..N_TEMPLATES {
                        acc_h[yoff + t] += xc * dz[t];
                    }
                }
                for c in 0..D_SCHEMA_CTX {
                    let xc = xi_e[c];
                    let yoff = c * N_TEMPLATES;
                    for t in 0..N_TEMPLATES {
                        acc_e[yoff + t] += xc * dz[t];
                    }
                }
            }
            for i in 0..self.y_op_h.len() {
                self.y_op_h[i] = (1.0 - lr_wm) * self.y_op_h[i] + lr_wm * (acc_h[i] * inv_v);
            }
            for i in 0..self.y_op_e.len() {
                self.y_op_e[i] = (1.0 - lr_wm) * self.y_op_e[i] + lr_wm * (acc_e[i] * inv_v);
            }
        }

        // 4. Align y_layers[l] ([H_DIM x H_DIM]) via forward noise probes on h_{l-1} block
        for l in 0..N_COMP_LAYERS {
            let mut xi = [0.0f32; H_DIM];
            let mut dr = [0.0f32; H_DIM];
            let mut acc = vec![0.0f32; H_DIM * H_DIM];
            for _ in 0..n_probes {
                for v in &mut xi {
                    *v = rng.normal(sigma);
                }
                for r in 0..H_DIM {
                    let off = r * LAYER_IN;
                    let mut sum = 0.0f32;
                    for c in 0..H_DIM {
                        sum += self.w_layers[l][off + c] * xi[c];
                    }
                    dr[r] = 0.5 * (dendron_act(self.b_layers[l][r] + sum) - dendron_act(self.b_layers[l][r] - sum));
                }
                for c in 0..H_DIM {
                    let xc = xi[c];
                    let yoff = c * H_DIM;
                    for r in 0..H_DIM {
                        acc[yoff + r] += xc * dr[r];
                    }
                }
            }
            for i in 0..self.y_layers[l].len() {
                self.y_layers[l][i] = (1.0 - lr_wm) * self.y_layers[l][i] + lr_wm * (acc[i] * inv_v);
            }
        }

        // 5. Align intermediate predictive readout feedback `aux_y_op`
        for k in 0..(N_COMP_LAYERS - 1) {
            let aux_in = H_DIM + D_SCHEMA_CTX;
            let mut xi = [0.0f32; H_DIM];
            let mut dz = [0.0f32; N_TEMPLATES];
            let mut acc = vec![0.0f32; H_DIM * N_TEMPLATES];
            for _ in 0..n_probes {
                for v in &mut xi {
                    *v = rng.normal(sigma);
                }
                for t in 0..N_TEMPLATES {
                    let off = t * aux_in;
                    let mut sum = 0.0f32;
                    for c in 0..H_DIM {
                        sum += self.aux_w_op[k][off + c] * xi[c];
                    }
                    dz[t] = sum;
                }
                for c in 0..H_DIM {
                    let xc = xi[c];
                    let yoff = c * N_TEMPLATES;
                    for t in 0..N_TEMPLATES {
                        acc[yoff + t] += xc * dz[t];
                    }
                }
            }
            for i in 0..self.aux_y_op[k].len() {
                self.aux_y_op[k][i] = (1.0 - lr_wm) * self.aux_y_op[k][i] + lr_wm * (acc[i] * inv_v);
            }
        }
    }

    fn forward_backbone(
        &self,
        world_ctx: [f32; D_WORLD],
        phi_ops: &[[f32; D_OP]],
    ) -> DendronForward {
        let n_ops = phi_ops.len();
        let s_l = 1.0 / (N_COMP_LAYERS as f32).sqrt();

        // Apical world gate for encoder
        let mut g0 = [0.0f32; H_DIM];
        let mut gd0 = [0.0f32; H_DIM];
        for r in 0..H_DIM {
            let off = r * D_WORLD;
            let mut sa = self.b_api0[r];
            for c in 0..D_WORLD {
                sa += self.w_api0[off + c] * world_ctx[c];
            }
            let ta = sa.tanh();
            g0[r] = 1.0 + 0.5 * ta;
            gd0[r] = 0.5 * (1.0 - ta * ta);
        }

        // Basal op encoder
        let mut z0 = vec![[0.0f32; H_DIM]; n_ops];
        let mut h0 = vec![[0.0f32; H_DIM]; n_ops];
        for i in 0..n_ops {
            for r in 0..H_DIM {
                let off = r * D_OP;
                let mut sb = self.b_enc[r];
                for c in 0..D_OP {
                    sb += self.w_enc[off + c] * phi_ops[i][c];
                }
                z0[i][r] = sb;
                h0[i][r] = dendron_act(sb) * g0[r];
            }
        }

        let mut h_layers = Vec::with_capacity(N_COMP_LAYERS + 1);
        h_layers.push(h0);
        let mut x_layers = Vec::with_capacity(N_COMP_LAYERS);
        let mut a_layers = Vec::with_capacity(N_COMP_LAYERS);

        for l in 0..N_COMP_LAYERS {
            let h_prev = &h_layers[l];
            let mut mean_h = [0.0f32; H_DIM];
            if n_ops > 0 {
                let inv_n = 1.0 / (n_ops as f32);
                for hi in h_prev {
                    for d in 0..H_DIM {
                        mean_h[d] += hi[d] * inv_n;
                    }
                }
            }
            let mut xl = vec![[0.0f32; LAYER_IN]; n_ops];
            let mut al = vec![[0.0f32; H_DIM]; n_ops];
            let mut hl = vec![[0.0f32; H_DIM]; n_ops];

            for i in 0..n_ops {
                for d in 0..H_DIM {
                    xl[i][d] = h_prev[i][d];
                    xl[i][H_DIM + d] = h_prev[i][d] - mean_h[d];
                }
                xl[i][H_DIM * 2..LAYER_IN].copy_from_slice(&world_ctx);

                for r in 0..H_DIM {
                    let off = r * LAYER_IN;
                    let mut s = self.b_layers[l][r];
                    for c in 0..LAYER_IN {
                        s += self.w_layers[l][off + c] * xl[i][c];
                    }
                    al[i][r] = s;
                    // muPC-scaled dendritic residual
                    hl[i][r] = h_prev[i][r] + s_l * dendron_act(s);
                }
            }
            x_layers.push(xl);
            a_layers.push(al);
            h_layers.push(hl);
        }

        // Permutation-invariant pooling (mean + max) for SchemaHead
        let h_final = &h_layers[N_COMP_LAYERS];
        let mut mean_f = [0.0f32; H_DIM];
        let mut max_f = [f32::NEG_INFINITY; H_DIM];
        if n_ops > 0 {
            let inv_n = 1.0 / (n_ops as f32);
            for hi in h_final {
                for d in 0..H_DIM {
                    mean_f[d] += hi[d] * inv_n;
                    if hi[d] > max_f[d] {
                        max_f[d] = hi[d];
                    }
                }
            }
        } else {
            max_f.fill(0.0);
        }

        let mut xs = [0.0f32; SCHEMA_IN];
        xs[0..H_DIM].copy_from_slice(&mean_f);
        xs[H_DIM..H_DIM * 2].copy_from_slice(&max_f);
        xs[H_DIM * 2..SCHEMA_IN].copy_from_slice(&world_ctx);

        let mut as1_pre = [0.0f32; SCHEMA_MID];
        let mut as1 = [0.0f32; SCHEMA_MID];
        for r in 0..SCHEMA_MID {
            let off = r * SCHEMA_IN;
            let mut s = self.b_s1[r];
            for c in 0..SCHEMA_IN {
                s += self.w_s1[off + c] * xs[c];
            }
            as1_pre[r] = s;
            as1[r] = dendron_act(s);
        }

        let mut schema_logits = [0.0f32; N_SCHEMAS];
        for s in 0..N_SCHEMAS {
            let off = s * SCHEMA_MID;
            let mut acc = self.b_s2[s];
            for c in 0..SCHEMA_MID {
                acc += self.w_s2[off + c] * as1[c];
            }
            schema_logits[s] = acc;
        }

        DendronForward {
            z0,
            g0,
            gd0,
            h_layers,
            x_layers,
            a_layers,
            xs,
            as1_pre,
            as1,
            schema_logits,
        }
    }

    pub fn op_logits_for_schema(
        &self,
        h_final: &[[f32; H_DIM]],
        phi_ops: &[[f32; D_OP]],
        schema_idx: usize,
    ) -> Vec<[f32; N_TEMPLATES]> {
        let n_ops = h_final.len();
        let e_off = schema_idx * D_SCHEMA_CTX;
        let compat = schema_compat_templates(schema_idx);
        let mut out = vec![[-1e4f32; N_TEMPLATES]; n_ops];
        let mut feat = [0.0f32; OP_HEAD_IN];

        for i in 0..n_ops {
            feat[0..H_DIM].copy_from_slice(&h_final[i]);
            feat[H_DIM..H_DIM + D_OP].copy_from_slice(&phi_ops[i]);
            feat[H_DIM + D_OP..OP_HEAD_IN].copy_from_slice(&self.e_schema[e_off..e_off + D_SCHEMA_CTX]);

            for &t in compat {
                let off = t * OP_HEAD_IN;
                let mut acc = self.b_op[t];
                for c in 0..OP_HEAD_IN {
                    acc += self.w_op[off + c] * feat[c];
                }
                out[i][t] = acc;
            }
        }
        out
    }

    pub fn score_features(
        &self,
        world_ctx: [f32; D_WORLD],
        phi_ops: &[[f32; D_OP]],
    ) -> CompassScores {
        let fwd = self.forward_backbone(world_ctx, phi_ops);
        let h_final = &fwd.h_layers[N_COMP_LAYERS];
        let mut op_logits = Vec::with_capacity(N_SCHEMAS);
        for s in 0..N_SCHEMAS {
            op_logits.push(self.op_logits_for_schema(h_final, phi_ops, s));
        }
        CompassScores {
            schema_logits: fwd.schema_logits,
            op_logits,
        }
    }

    pub fn score_world(&self, world: &CompiledWorld) -> CompassScores {
        let (world_ctx, phi_ops) = extract_equivariant_features(world);
        self.score_features(world_ctx, &phi_ops)
    }

    /// Consolidates metaplastic stiffness on readout heads after each Sleep round (ZERO replay!).
    fn consolidate_metaplasticity(&mut self, opt: &mut CompassLocalOpt) {
        let consolidate_one = |w: &[f32], imp: &mut [f32], stiff: &mut [f32], anchor: &mut [f32]| {
            let mean_imp = (imp.iter().map(|&v| v as f64).sum::<f64>() / imp.len().max(1) as f64)
                .max(1e-8) as f32;
            for i in 0..w.len() {
                let rel = (imp[i] / mean_imp).min(6.0);
                if rel > 0.2 {
                    stiff[i] = (stiff[i] + 0.8 * rel).min(12.0);
                }
                anchor[i] = w[i];
                imp[i] = 0.0;
            }
        };
        consolidate_one(&self.w_op, &mut opt.imp_op, &mut self.stiff_op, &mut self.anchor_op);
        consolidate_one(&self.w_s2, &mut opt.imp_s2, &mut self.stiff_s2, &mut self.anchor_s2);
    }

    pub fn to_json(&self) -> JsonVal {
        let pack = |v: &[f32]| -> JsonVal {
            JsonVal::Arr(
                v.iter()
                    .map(|&x| JsonVal::Num((x as f64 * 1e6).round() / 1e6))
                    .collect(),
            )
        };
        JsonVal::obj(vec![
            ("param_count", JsonVal::Num(self.param_count() as f64)),
            ("zero_backprop", JsonVal::Bool(true)),
            ("zero_wt_transport", JsonVal::Bool(true)),
            ("w_enc", pack(&self.w_enc)),
            ("b_enc", pack(&self.b_enc)),
            ("w_api0", pack(&self.w_api0)),
            ("b_api0", pack(&self.b_api0)),
            (
                "w_layers",
                JsonVal::Arr(self.w_layers.iter().map(|v| pack(v)).collect()),
            ),
            (
                "b_layers",
                JsonVal::Arr(self.b_layers.iter().map(|v| pack(v)).collect()),
            ),
            ("w_s1", pack(&self.w_s1)),
            ("b_s1", pack(&self.b_s1)),
            ("w_s2", pack(&self.w_s2)),
            ("b_s2", pack(&self.b_s2)),
            ("e_schema", pack(&self.e_schema)),
            ("w_op", pack(&self.w_op)),
            ("b_op", pack(&self.b_op)),
        ])
    }

    pub fn from_json(v: &JsonVal) -> Result<Self, String> {
        let unpack = |arr_val: &JsonVal, expected: usize, name: &str| -> Result<Vec<f32>, String> {
            let arr = arr_val
                .as_arr()
                .ok_or_else(|| format!("Field '{}' not array", name))?;
            if arr.len() != expected {
                return Err(format!("Field '{}' len {} != {}", name, arr.len(), expected));
            }
            let mut out = Vec::with_capacity(expected);
            for x in arr {
                out.push(x.as_f32().ok_or_else(|| format!("Non-num in '{}'", name))?);
            }
            Ok(out)
        };
        let get_u = |k: &str, exp: usize| -> Result<Vec<f32>, String> {
            let fv = v.get(k).ok_or_else(|| format!("Missing '{}'", k))?;
            unpack(fv, exp, k)
        };

        let wl_arr = v
            .get("w_layers")
            .and_then(|x| x.as_arr())
            .ok_or("Missing 'w_layers'")?;
        let bl_arr = v
            .get("b_layers")
            .and_then(|x| x.as_arr())
            .ok_or("Missing 'b_layers'")?;
        if wl_arr.len() != N_COMP_LAYERS || bl_arr.len() != N_COMP_LAYERS {
            return Err("Invalid layer count in DendronCompass".to_string());
        }
        let mut w_layers = Vec::with_capacity(N_COMP_LAYERS);
        let mut b_layers = Vec::with_capacity(N_COMP_LAYERS);
        for l in 0..N_COMP_LAYERS {
            w_layers.push(unpack(&wl_arr[l], H_DIM * LAYER_IN, "w_layers")?);
            b_layers.push(unpack(&bl_arr[l], H_DIM, "b_layers")?);
        }

        let mut base = Self::new(0);
        base.w_enc = get_u("w_enc", H_DIM * D_OP)?;
        base.b_enc = get_u("b_enc", H_DIM)?;
        base.w_api0 = get_u("w_api0", H_DIM * D_WORLD)?;
        base.b_api0 = get_u("b_api0", H_DIM)?;
        base.w_layers = w_layers;
        base.b_layers = b_layers;
        base.w_s1 = get_u("w_s1", SCHEMA_MID * SCHEMA_IN)?;
        base.b_s1 = get_u("b_s1", SCHEMA_MID)?;
        base.w_s2 = get_u("w_s2", N_SCHEMAS * SCHEMA_MID)?;
        base.b_s2 = get_u("b_s2", N_SCHEMAS)?;
        base.e_schema = get_u("e_schema", N_SCHEMAS * D_SCHEMA_CTX)?;
        base.w_op = get_u("w_op", N_TEMPLATES * OP_HEAD_IN)?;
        base.b_op = get_u("b_op", N_TEMPLATES)?;
        Ok(base)
    }
}

#[derive(Debug, Clone)]
pub struct DendronRoundTelemetry {
    pub round: usize,
    pub regret_rate: f64,
    pub solve_rate_bud64: f64,
    pub mean_rank: f64,
    pub local_ce_loss: f64,
    pub fb_alignment: f64,
    pub macros_count: usize,
    pub metaplastic_retention: f64,
    pub round_ms: f64,
}

impl DendronRoundTelemetry {
    pub fn to_json(&self) -> JsonVal {
        JsonVal::obj(vec![
            ("round", JsonVal::Num(self.round as f64)),
            ("regret_rate", JsonVal::Num(self.regret_rate)),
            ("solve_rate_bud64", JsonVal::Num(self.solve_rate_bud64)),
            ("mean_rank", JsonVal::Num(self.mean_rank)),
            ("local_ce_loss", JsonVal::Num(self.local_ce_loss)),
            ("fb_alignment", JsonVal::Num(self.fb_alignment)),
            ("macros_count", JsonVal::Num(self.macros_count as f64)),
            ("metaplastic_retention", JsonVal::Num(self.metaplastic_retention)),
            ("round_ms", JsonVal::Num(self.round_ms)),
        ])
    }
}

#[derive(Debug, Clone)]
pub struct DendronSleepArtifact {
    pub compass: DendronCompass,
    pub macros: MacroLib,
    pub rounds_telemetry: Vec<DendronRoundTelemetry>,
    pub seed: u64,
    pub train_time_ms: f64,
    pub metaplastic_retention: f64,
    pub init_fb_alignment: f64,
    pub final_fb_alignment: f64,
    pub sha256: String,
}

impl DendronSleepArtifact {
    pub fn to_json(&self) -> JsonVal {
        JsonVal::obj(vec![
            ("version", JsonVal::Str("dendron-compass-5.0".to_string())),
            ("zero_backprop", JsonVal::Bool(true)),
            ("zero_wt_transport", JsonVal::Bool(true)),
            ("seed", JsonVal::Num(self.seed as f64)),
            ("compass_params", JsonVal::Num(self.compass.param_count() as f64)),
            ("sha256", JsonVal::Str(self.sha256.clone())),
            ("train_time_ms", JsonVal::Num(self.train_time_ms)),
            ("metaplastic_retention", JsonVal::Num(self.metaplastic_retention)),
            ("init_fb_alignment", JsonVal::Num(self.init_fb_alignment)),
            ("final_fb_alignment", JsonVal::Num(self.final_fb_alignment)),
            ("macros", self.macros.to_json()),
            (
                "rounds_telemetry",
                JsonVal::Arr(self.rounds_telemetry.iter().map(|r| r.to_json()).collect()),
            ),
            ("compass", self.compass.to_json()),
        ])
    }

    pub fn from_json(v: &JsonVal) -> Result<Self, String> {
        let compass = DendronCompass::from_json(
            v.get("compass").ok_or("Missing 'compass' in artifact")?,
        )?;
        let macros = match v.get("macros") {
            Some(m) => MacroLib::from_json(m)?,
            None => MacroLib::new(),
        };
        Ok(Self {
            compass,
            macros,
            rounds_telemetry: Vec::new(),
            seed: v.get("seed").and_then(|x| x.as_u64()).unwrap_or(0),
            train_time_ms: v.get("train_time_ms").and_then(|x| x.as_f64()).unwrap_or(0.0),
            metaplastic_retention: v.get("metaplastic_retention").and_then(|x| x.as_f64()).unwrap_or(1.0),
            init_fb_alignment: v.get("init_fb_alignment").and_then(|x| x.as_f64()).unwrap_or(0.0),
            final_fb_alignment: v.get("final_fb_alignment").and_then(|x| x.as_f64()).unwrap_or(0.0),
            sha256: v.get("sha256").and_then(|x| x.as_str()).unwrap_or("").to_string(),
        })
    }
}

fn sample_categorical(rng: &mut Rng, probs: &[f32], explore_eps: f32) -> usize {
    let n = probs.len();
    if rng.next_f32() < explore_eps {
        return rng.gen_range(n);
    }
    let u = rng.next_f32();
    let mut acc = 0.0f32;
    for (i, &p) in probs.iter().enumerate() {
        acc += p;
        if u <= acc {
            return i;
        }
    }
    n.saturating_sub(1)
}

fn probe_dendron_bud64(
    compass: &DendronCompass,
    macros: &MacroLib,
    worlds: &[DreamWorld],
) -> (f64, f64, f64, Vec<usize>, Vec<usize>) {
    let probe_cfg = SearchConfig {
        budget: 64,
        eps_floor: 0.25,
        mode: SearchMode::EvoCausal,
        use_macros: true,
        noisy: false,
    };
    let mut solved = 0usize;
    let mut regret_cnt = 0usize;
    let mut rank_sum = 0usize;
    let mut high_regret = Vec::new();
    let mut solved_idxs = Vec::new();

    for (idx, dw) in worlds.iter().enumerate() {
        let sc = compass.score_features(dw.world_ctx, &dw.phi_ops);
        let res = synthesize_with_scores(&dw.world, Some(&sc), macros, &probe_cfg);
        let ok = res.n_rivals > 0 && res.train_err == 0 && res.val_err == 0;
        let rank = res.first_solution_rank.unwrap_or(65);
        rank_sum += rank;
        if ok {
            solved += 1;
            solved_idxs.push(idx);
        }
        if !ok || rank > 32 {
            regret_cnt += 1;
            high_regret.push(idx);
        }
    }

    let n = worlds.len().max(1) as f64;
    (
        regret_cnt as f64 / n,
        solved as f64 / n,
        rank_sum as f64 / n,
        high_regret,
        solved_idxs,
    )
}

/// Offline Sleep Training for Brújula-Dendrón (0 Backprop, 0 W^T Transport):
/// Burstprop + Kolen-Pollack + Weight Mirroring + Intermediate Local Predictive Supervision
/// + Local Contrastive Rival Inhibition + Mini-AZR Curriculum + Local Metaplasticity.
pub fn train_dendron_sleep(
    seed: u64,
    rounds: usize,
    dreams_per_round: usize,
    azr_candidates: usize,
) -> DendronSleepArtifact {
    let t_total = Instant::now();
    let rounds = rounds.max(1);
    let dreams_per_round = dreams_per_round.max(16);
    let azr_candidates = azr_candidates.max(16);

    let mut rng = Rng::new(seed ^ 0x51EE_9D50);
    let mut compass = DendronCompass::new(seed ^ 0xDE4D_1234_5678);
    let init_fb_alignment = compass.init_fb_alignment;
    let mut macros = MacroLib::new();
    let mut opt = CompassLocalOpt::new();

    // Spontaneous cortical Weight Mirroring warmup (0 labels, 0 W^T!)
    for _ in 0..24 {
        compass.weight_mirroring_step(&mut rng, 16, 0.22);
    }

    // Held-out Round-0 retention probe (40 worlds) + standardized 4-regime probe (64 worlds)
    let mut r0_probe: Vec<DreamWorld> = Vec::with_capacity(40);
    let mut id_counter = 0usize;
    while r0_probe.len() < 40 {
        let reg = if r0_probe.len() < 24 { 0 } else { 1 };
        id_counter += 1;
        if let Some(dw) = dream_world(&mut rng, reg, id_counter) {
            r0_probe.push(dw);
        }
    }
    let mut std_probe: Vec<DreamWorld> = Vec::with_capacity(64);
    for reg in 0..4 {
        let mut got = 0usize;
        while got < 16 {
            id_counter += 1;
            if let Some(dw) = dream_world(&mut rng, reg, id_counter) {
                std_probe.push(dw);
                got += 1;
            }
        }
    }

    let mut regret_buffer: Vec<DreamWorld> = Vec::new();
    let mut macro_support: [usize; N_TEMPLATES] = [0; N_TEMPLATES];
    let mut regime_weights: [f32; 4] = [0.25, 0.25, 0.25, 0.25];
    let mut r0_base_solve = 0.0f64;
    let mut final_retention = 1.0f64;
    let mut rounds_telemetry = Vec::with_capacity(rounds);

    let sample_regime = |rng: &mut Rng, w: &[f32; 4]| -> usize {
        let tot: f32 = w.iter().sum();
        let u = rng.next_f32() * tot;
        let mut acc = 0.0f32;
        for (i, &wi) in w.iter().enumerate() {
            acc += wi;
            if u <= acc {
                return i;
            }
        }
        3
    };

    // Reusable minibatch local accumulators
    let n_aux = N_COMP_LAYERS - 1;
    let aux_in = H_DIM + D_SCHEMA_CTX;
    let mut g_enc = vec![0.0f32; H_DIM * D_OP];
    let mut g_benc = vec![0.0f32; H_DIM];
    let mut g_api0 = vec![0.0f32; H_DIM * D_WORLD];
    let mut g_bapi0 = vec![0.0f32; H_DIM];
    let mut g_wl: Vec<Vec<f32>> = (0..N_COMP_LAYERS).map(|_| vec![0.0; H_DIM * LAYER_IN]).collect();
    let mut g_bl: Vec<Vec<f32>> = (0..N_COMP_LAYERS).map(|_| vec![0.0; H_DIM]).collect();
    let mut g_yl: Vec<Vec<f32>> = (0..N_COMP_LAYERS).map(|_| vec![0.0; H_DIM * H_DIM]).collect();
    let mut g_s1 = vec![0.0f32; SCHEMA_MID * SCHEMA_IN];
    let mut g_bs1 = vec![0.0f32; SCHEMA_MID];
    let mut g_ys1 = vec![0.0f32; H_DIM * SCHEMA_MID];
    let mut g_s2 = vec![0.0f32; N_SCHEMAS * SCHEMA_MID];
    let mut g_bs2 = vec![0.0f32; N_SCHEMAS];
    let mut g_ys2 = vec![0.0f32; SCHEMA_MID * N_SCHEMAS];
    let mut g_es = vec![0.0f32; N_SCHEMAS * D_SCHEMA_CTX];
    let mut g_op = vec![0.0f32; N_TEMPLATES * OP_HEAD_IN];
    let mut g_bop = vec![0.0f32; N_TEMPLATES];
    let mut g_yoph = vec![0.0f32; H_DIM * N_TEMPLATES];
    let mut g_yope = vec![0.0f32; D_SCHEMA_CTX * N_TEMPLATES];
    let mut g_aux_w: Vec<Vec<f32>> = (0..n_aux).map(|_| vec![0.0; N_TEMPLATES * aux_in]).collect();
    let mut g_aux_b: Vec<Vec<f32>> = (0..n_aux).map(|_| vec![0.0; N_TEMPLATES]).collect();
    let mut g_aux_y: Vec<Vec<f32>> = (0..n_aux).map(|_| vec![0.0; H_DIM * N_TEMPLATES]).collect();

    let beta_b = 1.2f32;
    let s_l = 1.0 / (N_COMP_LAYERS as f32).sqrt();

    for round in 0..rounds {
        let t_r = Instant::now();
        let mut batch: Vec<DreamWorld> = Vec::with_capacity(dreams_per_round);
        if round == 0 {
            let r0_w = [0.50f32, 0.25, 0.16, 0.09];
            while batch.len() < dreams_per_round {
                let reg = sample_regime(&mut rng, &r0_w);
                id_counter += 1;
                if let Some(dw) = dream_world(&mut rng, reg, id_counter) {
                    batch.push(dw);
                }
            }
        } else {
            let n_from_buf = ((dreams_per_round * 55) / 100).min(regret_buffer.len());
            for _ in 0..n_from_buf {
                let pick = rng.gen_range(regret_buffer.len());
                batch.push(regret_buffer[pick].clone());
            }
            while batch.len() < dreams_per_round {
                let reg = sample_regime(&mut rng, &regime_weights);
                id_counter += 1;
                if let Some(dw) = dream_world(&mut rng, reg, id_counter) {
                    batch.push(dw);
                }
            }
        }

        let n_epochs = if round == 0 { 6 } else { 5 };
        let mini_batch = 8usize;
        let lr_bb = if round == 0 { 0.0055 } else { 0.0024 };
        let lr_head = if round == 0 { 0.0095 } else { 0.0065 };
        let meta_k = if round == 0 { 0.0 } else { 0.35 };
        let meta_g = if round == 0 { 0.0 } else { 0.015 };

        let mut ce_sum = 0.0f64;
        let mut step_cnt = 0usize;
        let mut order: Vec<usize> = (0..batch.len()).collect();

        for _ep in 0..n_epochs {
            rng.shuffle(&mut order);
            for (bi, chunk) in order.chunks(mini_batch).enumerate() {
                g_enc.fill(0.0);
                g_benc.fill(0.0);
                g_api0.fill(0.0);
                g_bapi0.fill(0.0);
                for l in 0..N_COMP_LAYERS {
                    g_wl[l].fill(0.0);
                    g_bl[l].fill(0.0);
                    g_yl[l].fill(0.0);
                }
                g_s1.fill(0.0);
                g_bs1.fill(0.0);
                g_ys1.fill(0.0);
                g_s2.fill(0.0);
                g_bs2.fill(0.0);
                g_ys2.fill(0.0);
                g_es.fill(0.0);
                g_op.fill(0.0);
                g_bop.fill(0.0);
                g_yoph.fill(0.0);
                g_yope.fill(0.0);
                for k in 0..n_aux {
                    g_aux_w[k].fill(0.0);
                    g_aux_b[k].fill(0.0);
                    g_aux_y[k].fill(0.0);
                }

                for &idx in chunk {
                    let dw = &batch[idx];
                    let n_ops = dw.phi_ops.len();
                    let fwd = compass.forward_backbone(dw.world_ctx, &dw.phi_ops);
                    let h_final = &fwd.h_layers[N_COMP_LAYERS];

                    // --- 1. Local Schema Head Error + On-Policy Contrastive Rival Burst ---
                    let (s_probs, s_lps) = softmax_vec(&fwd.schema_logits);
                    let true_s = dw.true_prog.schema_idx;
                    let smooth_s = 0.02f32;
                    let mut e_schema = [0.0f32; N_SCHEMAS];
                    for s in 0..N_SCHEMAS {
                        let target = if s == true_s {
                            1.0 - smooth_s
                        } else {
                            smooth_s / ((N_SCHEMAS - 1) as f32)
                        };
                        e_schema[s] = target - s_probs[s];
                    }
                    let ce_s = -s_lps[true_s];

                    // --- 2. Local Op Head Error (conditioned on true_s) + On-Policy Rival Inhibition ---
                    let op_logits_true = compass.op_logits_for_schema(h_final, &dw.phi_ops, true_s);
                    let compat_true = schema_compat_templates(true_s);
                    let mut e_op_true = vec![[0.0f32; N_TEMPLATES]; n_ops];
                    let mut ce_op = 0.0f32;
                    let smooth_t = 0.02f32;
                    let denom_o = (compat_true.len().saturating_sub(1)).max(1) as f32;
                    let mut samp_templates = Vec::with_capacity(n_ops);

                    for i in 0..n_ops {
                        let raw_c: Vec<f32> = compat_true.iter().map(|&t| op_logits_true[i][t]).collect();
                        let (p_c, lp_c) = softmax_vec(&raw_c);
                        let t_star = dw.true_prog.op_templates[i];
                        let pick_ci = sample_categorical(&mut rng, &p_c, 0.12);
                        samp_templates.push(compat_true[pick_ci]);
                        for (ci, &t) in compat_true.iter().enumerate() {
                            if t == t_star {
                                ce_op += -lp_c[ci];
                                e_op_true[i][t] = (1.0 - smooth_t) - p_c[ci];
                            } else {
                                e_op_true[i][t] = (smooth_t / denom_o) - p_c[ci];
                            }
                        }
                    }

                    // Local rival verification: if sampled program fails on train, apply local inhibitory burst
                    let samp_s = sample_categorical(&mut rng, &s_probs, 0.15);
                    if samp_s != true_s {
                        let c_s = schema_compat_templates(samp_s);
                        let mut st_v = Vec::with_capacity(n_ops);
                        for _ in 0..n_ops {
                            st_v.push(c_s[rng.gen_range(c_s.len())]);
                        }
                        let sp_s = StateProgram {
                            schema_idx: samp_s,
                            op_templates: st_v,
                        };
                        let r_samp = aux_program_log_reward(&sp_s, &dw.world);
                        let r_true = 6.0 - 0.22 * dw.true_prog.base_mdl();
                        if r_samp + 0.5 < r_true {
                            e_schema[samp_s] -= 0.12 * s_probs[samp_s];
                            e_schema[true_s] += 0.12 * (1.0 - s_probs[true_s]);
                        }
                    } else if samp_templates != dw.true_prog.op_templates {
                        let sp_s = StateProgram {
                            schema_idx: true_s,
                            op_templates: samp_templates.clone(),
                        };
                        let r_samp = aux_program_log_reward(&sp_s, &dw.world);
                        let r_true = 6.0 - 0.22 * dw.true_prog.base_mdl();
                        if r_samp + 0.4 < r_true {
                            for i in 0..n_ops {
                                let ts = samp_templates[i];
                                let t_star = dw.true_prog.op_templates[i];
                                if ts != t_star {
                                    e_op_true[i][ts] -= 0.12;
                                    e_op_true[i][t_star] += 0.12;
                                }
                            }
                        }
                    }

                    ce_sum += (ce_s + ce_op / (n_ops.max(1) as f32)) as f64;
                    step_cnt += 1;

                    // --- 3. Local Update of Schema Head (`w_s2`, `w_s1`) + Separate Feedback `y_s2`, `y_s1` ---
                    for s in 0..N_SCHEMAS {
                        let es = e_schema[s];
                        g_bs2[s] += es;
                        let off = s * SCHEMA_MID;
                        for c in 0..SCHEMA_MID {
                            g_s2[off + c] += es * fwd.as1[c];
                        }
                    }
                    let mut d_s1 = [0.0f32; SCHEMA_MID];
                    for c in 0..SCHEMA_MID {
                        let yoff = c * N_SCHEMAS;
                        let mut u = 0.0f32;
                        for s in 0..N_SCHEMAS {
                            g_ys2[yoff + s] += fwd.as1[c] * e_schema[s];
                            u += compass.y_s2[yoff + s] * e_schema[s];
                        }
                        let pb = sigmoid(beta_b * u);
                        let burst = (4.0 / beta_b) * (pb - 0.5);
                        let dc = burst * dendron_act_deriv(fwd.as1_pre[c]);
                        d_s1[c] = dc;
                        g_bs1[c] += dc;
                        let off = c * SCHEMA_IN;
                        for j in 0..SCHEMA_IN {
                            g_s1[off + j] += dc * fwd.xs[j];
                        }
                    }

                    // Project schema apical drive to final op embeddings via SEPARATE `y_s1`
                    let mut u_from_schema = [0.0f32; H_DIM];
                    let inv_n = 1.0 / (n_ops.max(1) as f32);
                    for d in 0..H_DIM {
                        let yoff = d * SCHEMA_MID;
                        let mut acc = 0.0f32;
                        for c in 0..SCHEMA_MID {
                            g_ys1[yoff + c] += fwd.xs[d] * d_s1[c];
                            acc += compass.y_s1[yoff + c] * d_s1[c];
                        }
                        u_from_schema[d] = acc * inv_n;
                    }

                    // --- 4. Local Update of Op Head (`w_op`, `e_schema`) + Separate `y_op_h`, `y_op_e` ---
                    let e_off = true_s * D_SCHEMA_CTX;
                    let mut u_ops = vec![u_from_schema; n_ops];
                    let mut feat = [0.0f32; OP_HEAD_IN];

                    for i in 0..n_ops {
                        feat[0..H_DIM].copy_from_slice(&h_final[i]);
                        feat[H_DIM..H_DIM + D_OP].copy_from_slice(&dw.phi_ops[i]);
                        feat[H_DIM + D_OP..OP_HEAD_IN]
                            .copy_from_slice(&compass.e_schema[e_off..e_off + D_SCHEMA_CTX]);

                        for &t in compat_true {
                            let et = e_op_true[i][t] * inv_n;
                            g_bop[t] += et;
                            let off = t * OP_HEAD_IN;
                            for c in 0..OP_HEAD_IN {
                                g_op[off + c] += et * feat[c];
                            }
                        }

                        // Apical feedback into h_final[i] via SEPARATE `y_op_h`
                        for d in 0..H_DIM {
                            let yoff = d * N_TEMPLATES;
                            let mut acc = 0.0f32;
                            for &t in compat_true {
                                let et = e_op_true[i][t] * inv_n;
                                g_yoph[yoff + t] += h_final[i][d] * et;
                                acc += compass.y_op_h[yoff + t] * et;
                            }
                            u_ops[i][d] += acc;
                        }

                        // Apical feedback into e_schema[true_s] via SEPARATE `y_op_e`
                        for d in 0..D_SCHEMA_CTX {
                            let yoff = d * N_TEMPLATES;
                            let mut acc = 0.0f32;
                            for &t in compat_true {
                                let et = e_op_true[i][t] * inv_n;
                                g_yope[yoff + t] += compass.e_schema[e_off + d] * et;
                                acc += compass.y_op_e[yoff + t] * et;
                            }
                            g_es[e_off + d] += acc;
                        }
                    }

                    // --- 5. Intermediate Local Predictive Supervision at Layers 1 & 2 (0 W^T!) ---
                    let mut aux_pulses: Vec<Vec<[f32; H_DIM]>> = Vec::with_capacity(n_aux);
                    let mut aux_feat = [0.0f32; H_DIM + D_SCHEMA_CTX];
                    for k in 0..n_aux {
                        let hk = &fwd.h_layers[k + 1];
                        let mut pulses_k = vec![[0.0f32; H_DIM]; n_ops];
                        for i in 0..n_ops {
                            aux_feat[0..H_DIM].copy_from_slice(&hk[i]);
                            aux_feat[H_DIM..aux_in]
                                .copy_from_slice(&compass.e_schema[e_off..e_off + D_SCHEMA_CTX]);

                            let mut raw_c = Vec::with_capacity(compat_true.len());
                            for &t in compat_true {
                                let off = t * aux_in;
                                let mut acc = compass.aux_b_op[k][t];
                                for c in 0..aux_in {
                                    acc += compass.aux_w_op[k][off + c] * aux_feat[c];
                                }
                                raw_c.push(acc);
                            }
                            let (p_c, _) = softmax_vec(&raw_c);
                            let t_star = dw.true_prog.op_templates[i];
                            let mut et_map = [0.0f32; N_TEMPLATES];
                            for (ci, &t) in compat_true.iter().enumerate() {
                                let tgt = if t == t_star { 1.0 - smooth_t } else { smooth_t / denom_o };
                                let et = (tgt - p_c[ci]) * inv_n;
                                et_map[t] = et;
                                g_aux_b[k][t] += et;
                                let off = t * aux_in;
                                for c in 0..aux_in {
                                    g_aux_w[k][off + c] += et * aux_feat[c];
                                }
                            }
                            for d in 0..H_DIM {
                                let yoff = d * N_TEMPLATES;
                                let mut acc = 0.0f32;
                                for &t in compat_true {
                                    g_aux_y[k][yoff + t] += hk[i][d] * et_map[t];
                                    acc += compass.aux_y_op[k][yoff + t] * et_map[t];
                                }
                                pulses_k[i][d] = 0.25 * acc;
                            }
                        }
                        aux_pulses.push(pulses_k);
                    }

                    // --- 6. Burstprop Apical Propagation Through 3 Residual Equivariant Layers (ZERO W^T!) ---
                    for l in (0..N_COMP_LAYERS).rev() {
                        if l < n_aux {
                            for i in 0..n_ops {
                                for d in 0..H_DIM {
                                    u_ops[i][d] += aux_pulses[l][i][d];
                                }
                            }
                        }
                        let xl = &fwd.x_layers[l];
                        let al = &fwd.a_layers[l];
                        let h_prev = &fwd.h_layers[l];
                        let mut u_next = u_ops.clone(); // identity residual apical skip!

                        for i in 0..n_ops {
                            let mut dl = [0.0f32; H_DIM];
                            for r in 0..H_DIM {
                                let pb = sigmoid(beta_b * u_ops[i][r]);
                                let burst = (4.0 / beta_b) * (pb - 0.5);
                                let dr = burst * s_l * dendron_act_deriv(al[i][r]);
                                dl[r] = dr;
                                g_bl[l][r] += dr;
                                let off = r * LAYER_IN;
                                for c in 0..LAYER_IN {
                                    g_wl[l][off + c] += dr * xl[i][c];
                                }
                            }
                            // Propagate apical potential via STRICTLY SEPARATE `y_layers[l]` + KP!
                            for c in 0..H_DIM {
                                let yoff = c * H_DIM;
                                let mut acc = 0.0f32;
                                for r in 0..H_DIM {
                                    g_yl[l][yoff + r] += h_prev[i][c] * dl[r];
                                    acc += compass.y_layers[l][yoff + r] * dl[r];
                                }
                                u_next[i][c] += acc;
                            }
                        }
                        u_ops = u_next;
                    }

                    // --- 7. Input Encoder (`w_enc`, `w_api0`) Local Burst Update ---
                    for i in 0..n_ops {
                        for r in 0..H_DIM {
                            let pb = sigmoid(beta_b * u_ops[i][r]);
                            let burst = (4.0 / beta_b) * (pb - 0.5);
                            let d_bas = burst * fwd.g0[r] * dendron_act_deriv(fwd.z0[i][r]);
                            g_benc[r] += d_bas;
                            let off = r * D_OP;
                            for c in 0..D_OP {
                                g_enc[off + c] += d_bas * dw.phi_ops[i][c];
                            }
                            let d_api = burst * dendron_act(fwd.z0[i][r]) * fwd.gd0[r] * inv_n;
                            g_bapi0[r] += d_api;
                            let aoff = r * D_WORLD;
                            for c in 0..D_WORLD {
                                g_api0[aoff + c] += d_api * dw.world_ctx[c];
                            }
                        }
                    }
                }

                // Apply local adaptive ascent + Kolen-Pollack feedback updates
                opt.step += 1;
                let inv_mb = 1.0 / (chunk.len() as f32);
                let b1 = 0.9f32;
                let b2 = 0.999f32;
                let eps = 1e-8f32;
                let bc1 = 1.0 - b1.powi(opt.step as i32);
                let bc2 = 1.0 - b2.powi(opt.step as i32);
                let wd = 2e-4f32;

                let step_std = |w: &mut [f32], g: &[f32], m: &mut [f32], v: &mut [f32], lr: f32, wd_l: f32| {
                    for i in 0..w.len() {
                        let gi = (g[i] * inv_mb).clamp(-5.0, 5.0) - wd_l * w[i];
                        m[i] = b1 * m[i] + (1.0 - b1) * gi;
                        v[i] = b2 * v[i] + (1.0 - b2) * gi * gi;
                        w[i] += lr * (m[i] / bc1) / ((v[i] / bc2).sqrt() + eps);
                    }
                };
                let step_meta = |w: &mut [f32],
                                 g: &[f32],
                                 m: &mut [f32],
                                 v: &mut [f32],
                                 imp: &mut [f32],
                                 stiff: &[f32],
                                 anchor: &[f32],
                                 lr: f32| {
                    for i in 0..w.len() {
                        let gr = (g[i] * inv_mb).clamp(-5.0, 5.0);
                        imp[i] += gr * gr;
                        let gi = gr - wd * w[i] - meta_g * stiff[i] * (w[i] - anchor[i]);
                        m[i] = b1 * m[i] + (1.0 - b1) * gi;
                        v[i] = b2 * v[i] + (1.0 - b2) * gi * gi;
                        let gate = 1.0 / (1.0 + meta_k * stiff[i]);
                        w[i] += lr * gate * (m[i] / bc1) / ((v[i] / bc2).sqrt() + eps);
                    }
                };
                let step_kp = |y: &mut [f32], gy: &[f32], lr_kp: f32| {
                    for i in 0..y.len() {
                        let g = (gy[i] * inv_mb).clamp(-5.0, 5.0) - wd * y[i];
                        y[i] += lr_kp * g;
                    }
                };

                step_std(&mut compass.w_enc, &g_enc, &mut opt.m_enc, &mut opt.v_enc, lr_bb, wd);
                step_std(&mut compass.b_enc, &g_benc, &mut opt.m_benc, &mut opt.v_benc, lr_bb, 0.0);
                step_std(&mut compass.w_api0, &g_api0, &mut opt.m_api0, &mut opt.v_api0, lr_bb, wd);
                step_std(&mut compass.b_api0, &g_bapi0, &mut opt.m_bapi0, &mut opt.v_bapi0, lr_bb, 0.0);
                for l in 0..N_COMP_LAYERS {
                    step_std(&mut compass.w_layers[l], &g_wl[l], &mut opt.m_wl[l], &mut opt.v_wl[l], lr_bb, wd);
                    step_std(&mut compass.b_layers[l], &g_bl[l], &mut opt.m_bl[l], &mut opt.v_bl[l], lr_bb, 0.0);
                    step_kp(&mut compass.y_layers[l], &g_yl[l], lr_bb * 1.6);
                }
                step_std(&mut compass.w_s1, &g_s1, &mut opt.m_s1, &mut opt.v_s1, lr_bb, wd);
                step_std(&mut compass.b_s1, &g_bs1, &mut opt.m_bs1, &mut opt.v_bs1, lr_bb, 0.0);
                step_kp(&mut compass.y_s1, &g_ys1, lr_bb * 1.6);

                step_meta(
                    &mut compass.w_s2,
                    &g_s2,
                    &mut opt.m_s2,
                    &mut opt.v_s2,
                    &mut opt.imp_s2,
                    &compass.stiff_s2,
                    &compass.anchor_s2,
                    lr_head,
                );
                step_std(&mut compass.b_s2, &g_bs2, &mut opt.m_bs2, &mut opt.v_bs2, lr_head, 0.0);
                step_kp(&mut compass.y_s2, &g_ys2, lr_head * 1.6);

                step_std(&mut compass.e_schema, &g_es, &mut opt.m_es, &mut opt.v_es, lr_head * 0.8, wd);
                step_meta(
                    &mut compass.w_op,
                    &g_op,
                    &mut opt.m_op,
                    &mut opt.v_op,
                    &mut opt.imp_op,
                    &compass.stiff_op,
                    &compass.anchor_op,
                    lr_head,
                );
                step_std(&mut compass.b_op, &g_bop, &mut opt.m_bop, &mut opt.v_bop, lr_head, 0.0);
                step_kp(&mut compass.y_op_h, &g_yoph, lr_head * 1.6);
                step_kp(&mut compass.y_op_e, &g_yope, lr_head * 1.6);

                for k in 0..n_aux {
                    step_std(&mut compass.aux_w_op[k], &g_aux_w[k], &mut opt.m_aux_w[k], &mut opt.v_aux_w[k], lr_head, wd);
                    step_std(&mut compass.aux_b_op[k], &g_aux_b[k], &mut opt.m_aux_b[k], &mut opt.v_aux_b[k], lr_head, 0.0);
                    step_kp(&mut compass.aux_y_op[k], &g_aux_y[k], lr_head * 1.6);
                }

                // Periodic local Weight Mirroring micro-step keeps all Y aligned without W^T!
                if bi % 10 == 0 {
                    compass.weight_mirroring_step(&mut rng, 4, 0.09);
                }
            }
        }

        // Local metaplastic consolidation after each Sleep round (ZERO replay!)
        compass.consolidate_metaplasticity(&mut opt);

        // Mini-AZR Adversarial Candidate Probing at bud = 64
        let mut azr_pool: Vec<DreamWorld> = Vec::with_capacity(azr_candidates);
        while azr_pool.len() < azr_candidates {
            let reg = if round == 0 {
                azr_pool.len() % 4
            } else {
                sample_regime(&mut rng, &regime_weights)
            };
            id_counter += 1;
            if let Some(dw) = dream_world(&mut rng, reg, id_counter) {
                azr_pool.push(dw);
            }
        }

        let (_, _, _, azr_regret, azr_solved) = probe_dendron_bud64(&compass, &macros, &azr_pool);
        let mut reg_tot = [0usize; 4];
        let mut reg_fail = [0usize; 4];
        for (i, dw) in azr_pool.iter().enumerate() {
            reg_tot[dw.regime] += 1;
            if azr_regret.binary_search(&i).is_ok() {
                reg_fail[dw.regime] += 1;
            }
        }
        for r in 0..4 {
            let rate = if reg_tot[r] > 0 {
                reg_fail[r] as f32 / reg_tot[r] as f32
            } else {
                0.25
            };
            regime_weights[r] = 0.20 + rate;
        }

        let cat = catalog();
        for &i in &azr_regret {
            let dw = &azr_pool[i];
            for &t in &dw.true_prog.op_templates {
                if cat[t].depth >= 2 {
                    macro_support[t] += 1;
                }
            }
            regret_buffer.push(dw.clone());
        }
        for &i in &azr_solved {
            let dw = &azr_pool[i];
            if dw.regime >= 2 {
                for &t in &dw.true_prog.op_templates {
                    if cat[t].depth >= 2 {
                        macro_support[t] += 1;
                    }
                }
            }
        }
        if regret_buffer.len() > 512 {
            let ex = regret_buffer.len() - 512;
            regret_buffer.drain(0..ex);
        }

        let mut mc: Vec<(usize, usize)> = macro_support
            .iter()
            .enumerate()
            .filter(|&(t, &cnt)| cnt >= 3 && cat[t].depth >= 2)
            .map(|(t, &cnt)| (t, cnt))
            .collect();
        mc.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        mc.truncate(24);
        macros = MacroLib::new();
        for (t_idx, sup) in mc {
            macros.add_or_update(t_idx, sup);
        }

        let (std_regret, std_solve, std_rank, _, _) =
            probe_dendron_bud64(&compass, &macros, &std_probe);
        let (_, r0_solve, _, _, _) = probe_dendron_bud64(&compass, &macros, &r0_probe);
        if round == 0 {
            r0_base_solve = r0_solve.max(0.05);
            final_retention = 1.0;
        } else {
            final_retention = (r0_solve / r0_base_solve).clamp(0.0, 1.0);
        }

        rounds_telemetry.push(DendronRoundTelemetry {
            round,
            regret_rate: std_regret,
            solve_rate_bud64: std_solve,
            mean_rank: std_rank,
            local_ce_loss: ce_sum / step_cnt.max(1) as f64,
            fb_alignment: compass.mean_feedback_alignment(),
            macros_count: macros.entries.len(),
            metaplastic_retention: final_retention,
            round_ms: t_r.elapsed().as_secs_f64() * 1000.0,
        });
    }

    let final_fb_alignment = compass.mean_feedback_alignment();
    let payload = format!(
        "{}|{}",
        compass.to_json().to_json_string(),
        macros.to_json().to_json_string()
    );
    let sha256 = sha256_hex(payload.as_bytes());
    let train_time_ms = t_total.elapsed().as_secs_f64() * 1000.0;

    DendronSleepArtifact {
        compass,
        macros,
        rounds_telemetry,
        seed,
        train_time_ms,
        metaplastic_retention: final_retention,
        init_fb_alignment,
        final_fb_alignment,
        sha256,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::evocausal_dsl::{Outcome, RawExample};

    #[test]
    fn test_dendron_compass_params_and_zero_wt_init() {
        let mut c = DendronCompass::new(101);
        let p = c.param_count();
        assert!(
            (30_000..=60_000).contains(&p),
            "DendronCompass param count {} out of fair [30K, 60K] range",
            p
        );
        assert!(
            c.init_fb_alignment.abs() < 0.15,
            "DendronCompass init feedback alignment must be ~0, got {}",
            c.init_fb_alignment
        );
        let mut rng = Rng::new(55);
        for _ in 0..25 {
            c.weight_mirroring_step(&mut rng, 16, 0.22);
        }
        assert!(
            c.mean_feedback_alignment() > 0.65,
            "Weight mirroring must align DendronCompass feedback without W^T, got {}",
            c.mean_feedback_alignment()
        );
    }

    #[test]
    fn test_dendron_compass_exact_equivariance() {
        let ops_a = vec!["alpha".into(), "beta".into(), "gamma".into()];
        let raw_train_a = vec![
            RawExample {
                trace: vec![("alpha".into(), "kA".into(), "vX".into())],
                query: ("q".into(), "kA".into(), "vX".into()),
                y: Some(Outcome::Str("1".into())),
            },
            RawExample {
                trace: vec![
                    ("alpha".into(), "kA".into(), "vX".into()),
                    ("beta".into(), "kA".into(), "vY".into()),
                ],
                query: ("q".into(), "kA".into(), "vX".into()),
                y: Some(Outcome::Str("0".into())),
            },
            RawExample {
                trace: vec![
                    ("beta".into(), "kA".into(), "vY".into()),
                    ("alpha".into(), "kA".into(), "vX".into()),
                    ("gamma".into(), "kB".into(), "vY".into()),
                ],
                query: ("q".into(), "kA".into(), "vX".into()),
                y: Some(Outcome::Str("1".into())),
            },
        ];
        let ops_b = vec!["m_op".into(), "z_op".into(), "a_op".into()];
        let map_op = |s: &str| match s {
            "alpha" => "z_op".to_string(),
            "beta" => "a_op".to_string(),
            _ => "m_op".to_string(),
        };
        let map_k = |s: &str| if s == "kA" { "k9".to_string() } else { "k0".to_string() };
        let map_v = |s: &str| if s == "vX" { "w9".to_string() } else { "w0".to_string() };
        let raw_train_b: Vec<RawExample> = raw_train_a
            .iter()
            .map(|ex| RawExample {
                trace: ex
                    .trace
                    .iter()
                    .map(|(o, k, v)| (map_op(o), map_k(k), map_v(v)))
                    .collect(),
                query: (ex.query.0.clone(), map_k(&ex.query.1), map_v(&ex.query.2)),
                y: ex.y.clone(),
            })
            .collect();

        let wa = CompiledWorld::compile("wa".into(), &ops_a, &raw_train_a, &[], &[]);
        let wb = CompiledWorld::compile("wb".into(), &ops_b, &raw_train_b, &[], &[]);
        let perm = [2usize, 0, 1];
        let c = DendronCompass::new(303);
        let sa = c.score_world(&wa);
        let sb = c.score_world(&wb);

        for s in 0..N_SCHEMAS {
            assert!(
                (sa.schema_logits[s] - sb.schema_logits[s]).abs() < 1e-5,
                "Schema logit not invariant at s={}",
                s
            );
            for i in 0..3 {
                let j = perm[i];
                for t in 0..N_TEMPLATES {
                    assert!(
                        (sa.op_logits[s][i][t] - sb.op_logits[s][j][t]).abs() < 1e-5,
                        "Op logit not equivariant at s={} i={} t={}",
                        s,
                        i,
                        t
                    );
                }
            }
        }
    }
}

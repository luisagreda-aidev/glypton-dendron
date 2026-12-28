//! Atomic Disk Persistence with SHA-256 Envelope & Verified Recovery (`0` deps, `0` unsafe).
//!
//! Protocol:
//!   - Envelope: `MAGIC("GLYP52SM") || version(u32 LE) || payload_len(u32 LE) || sha256(32B) || payload`
//!   - Atomic Write:
//!       1. Write complete envelope to `<path>.tmp` + `sync_all()` (fsync).
//!       2. If `<path>` already exists and passes full SHA-256 validation, atomically refresh `<path>.bak`.
//!       3. Atomically replace `<path>` with `<path>.tmp`.
//!   - Verified Load & Recovery:
//!       1. Ignore & remove any orphaned/truncated `<path>.tmp` (NEVER trust uncommitted temp files!).
//!       2. Validate `<path>` (magic, version, exact byte length, SHA-256, structural decode).
//!       3. If `<path>` is corrupted/truncated/missing, automatically fall back to `<path>.bak`,
//!          validate its SHA-256, self-heal `<path>`, and report `recovered_from_backup = true`.
//!       4. Never panic or return corrupted partial weights!

use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use crate::detector::{ApicalContextDetector, CompartmentSignature, ShiryaevRobertsEDetector, N_PROJ};
use crate::rng::Rng;
use crate::sha256::{sha256, sha256_hex};
use crate::supermask::{
    ActiveTrainer, AutoSupermask16, BaseBranchLayer, BaseModule, FrozenTaskSlot, SlotKind,
    TrunkLayer, LAYER_MASK_DEPTH, TOP_M_BASES,
};
use crate::tasks::D_OUT;

const MAGIC: &[u8; 8] = b"GLYP52SM";
const FORMAT_VERSION: u32 = 1;
const HEADER_LEN: usize = 8 + 4 + 4 + 32; // 48 bytes

#[derive(Debug, Clone)]
pub struct SaveReport {
    pub path: String,
    pub bytes_written: usize,
    pub sha256_hex: String,
    pub backup_updated: bool,
}

#[derive(Debug, Clone)]
pub struct LoadReport {
    pub model: AutoSupermask16,
    pub source: String,
    pub recovered_from_backup: bool,
    pub cleaned_orphan_tmp: bool,
    pub sha256_hex: String,
    pub bytes_read: usize,
}

pub fn tmp_path_for(path: &Path) -> PathBuf {
    let mut os = path.as_os_str().to_os_string();
    os.push(".tmp");
    PathBuf::from(os)
}

pub fn bak_path_for(path: &Path) -> PathBuf {
    let mut os = path.as_os_str().to_os_string();
    os.push(".bak");
    PathBuf::from(os)
}

pub fn bak_tmp_path_for(path: &Path) -> PathBuf {
    let mut os = path.as_os_str().to_os_string();
    os.push(".bak.tmp");
    PathBuf::from(os)
}

// -----------------------------------------------------------------------------
// Binary Encoder / Decoder Helpers
// -----------------------------------------------------------------------------

struct Writer {
    buf: Vec<u8>,
}

impl Writer {
    fn new() -> Self {
        Self {
            buf: Vec::with_capacity(65536),
        }
    }
    fn u8(&mut self, v: u8) {
        self.buf.push(v);
    }
    fn bool(&mut self, v: bool) {
        self.u8(if v { 1 } else { 0 });
    }
    fn u16(&mut self, v: u16) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn f32(&mut self, v: f32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn f64(&mut self, v: f64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn vec_f32(&mut self, xs: &[f32]) {
        self.u32(xs.len() as u32);
        for &v in xs {
            self.f32(v);
        }
    }
    fn vec_u16(&mut self, xs: &[u16]) {
        self.u32(xs.len() as u32);
        for &v in xs {
            self.u16(v);
        }
    }
    fn vec_usize(&mut self, xs: &[usize]) {
        self.u32(xs.len() as u32);
        for &v in xs {
            self.u64(v as u64);
        }
    }
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.pos.checked_add(n).map_or(true, |end| end > self.data.len()) {
            return Err(format!(
                "Truncated payload at offset {} (needed {} bytes, len {})",
                self.pos,
                n,
                self.data.len()
            ));
        }
        let slice = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(slice)
    }
    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }
    fn bool(&mut self) -> Result<bool, String> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            b => Err(format!("Invalid bool byte {}", b)),
        }
    }
    fn u16(&mut self) -> Result<u16, String> {
        let s = self.take(2)?;
        Ok(u16::from_le_bytes([s[0], s[1]]))
    }
    fn u32(&mut self) -> Result<u32, String> {
        let s = self.take(4)?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }
    fn u64(&mut self) -> Result<u64, String> {
        let s = self.take(8)?;
        Ok(u64::from_le_bytes([
            s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
        ]))
    }
    fn f32(&mut self) -> Result<f32, String> {
        let s = self.take(4)?;
        Ok(f32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }
    fn f64(&mut self) -> Result<f64, String> {
        let s = self.take(8)?;
        Ok(f64::from_le_bytes([
            s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
        ]))
    }
    fn vec_f32(&mut self, max_len: usize) -> Result<Vec<f32>, String> {
        let n = self.u32()? as usize;
        if n > max_len {
            return Err(format!("vec_f32 length {} exceeds limit {}", n, max_len));
        }
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(self.f32()?);
        }
        Ok(out)
    }
    fn vec_u16(&mut self, max_len: usize) -> Result<Vec<u16>, String> {
        let n = self.u32()? as usize;
        if n > max_len {
            return Err(format!("vec_u16 length {} exceeds limit {}", n, max_len));
        }
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(self.u16()?);
        }
        Ok(out)
    }
    fn vec_usize(&mut self, max_len: usize) -> Result<Vec<usize>, String> {
        let n = self.u32()? as usize;
        if n > max_len {
            return Err(format!("vec_usize length {} exceeds limit {}", n, max_len));
        }
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(self.u64()? as usize);
        }
        Ok(out)
    }
}

pub fn encode_model(model: &AutoSupermask16) -> Vec<u8> {
    let mut snapshot = model.clone();
    snapshot.snapshot_active_into_slot();

    let mut w = Writer::new();
    // Hyperparameters
    w.u32(snapshot.dim as u32);
    w.u32(snapshot.depth as u32);
    w.u32(snapshot.width as u32);
    w.u32(snapshot.rank as u32);
    w.u32(snapshot.l_stem as u32);
    w.u32(snapshot.b_max as u32);
    w.u32(snapshot.max_slots as u32);
    w.f32(snapshot.base_lr);
    w.u64(snapshot.seed);
    w.bool(snapshot.trunk_frozen);
    w.f64(snapshot.init_fb_alignment);
    w.f64(snapshot.last_fb_alignment);
    w.u64(snapshot.total_train_steps as u64);
    w.u64(snapshot.stream_cursor as u64);
    let rng_st = snapshot.rng.state();
    for v in rng_st {
        w.u64(v);
    }

    // Shared Trunk
    w.vec_f32(&snapshot.w_in_shared);
    w.vec_f32(&snapshot.b_in_shared);
    w.u32(snapshot.trunk_layers.len() as u32);
    for lay in &snapshot.trunk_layers {
        w.vec_f32(&lay.w_fwd);
        w.vec_f32(&lay.b_fwd);
    }

    // Freezeable Base Bank (`<= 16` bases)
    w.u32(snapshot.bases.len() as u32);
    for bm in &snapshot.bases {
        w.bool(bm.uses_early_branch);
        w.bool(bm.frozen);
        w.vec_f32(&bm.w_in);
        w.vec_f32(&bm.b_in);
        w.u32(bm.layers.len() as u32);
        for lay in &bm.layers {
            w.vec_f32(&lay.a);
            w.vec_f32(&lay.ba);
            w.vec_f32(&lay.b);
        }
    }

    // Disjoint Task Slots (`<= 2 KB` each)
    w.u32(snapshot.slots.len() as u32);
    for sl in &snapshot.slots {
        w.u8(sl.kind as u8);
        for b in sl.base_ids {
            w.u8(b);
        }
        for g in sl.base_gates_f16 {
            w.u16(g);
        }
        w.u64(sl.feat_mask_lo);
        w.u64(sl.feat_mask_hi);
        for lm in sl.layer_mask {
            w.u32(lm);
        }
        w.vec_u16(&sl.w_base_sparse_f16);
        w.vec_u16(&sl.w_ad_in_f16);
        w.vec_u16(&sl.b_ad_in_f16);
        w.vec_u16(&sl.w_ad_out_f16);
        w.vec_u16(&sl.w_h_in_f16);
        w.vec_u16(&sl.b_h_in_f16);
        w.vec_u16(&sl.w_h_out_f16);
        for b in sl.b_cls_f16 {
            w.u16(b);
        }
    }

    // Autonomous E-Detector state
    let det = &snapshot.detector;
    w.u32(det.k_max as u32);
    w.bool(det.enable_shunting_veto);
    w.u32(det.proj.len() as u32);
    for p in &det.proj {
        w.vec_f32(p);
    }
    w.u32(det.sigs.len() as u32);
    for sig in &det.sigs {
        w.vec_f32(&sig.mu);
        w.f32(sig.euc_ema);
        w.f32(sig.euc_var_ema);
        for v in sig.proj_mu {
            w.f32(v);
        }
        for v in sig.proj_e {
            w.f32(v);
        }
        w.f32(sig.sub_ema);
        w.f32(sig.sub_var_ema);
        w.u64(sig.n_obs as u64);
        w.f32(sig.err_ema);
        w.f32(sig.min_err_ema);
        w.bool(sig.mature);
        w.bool(sig.locked_stats);
        match sig.veto_child {
            Some(c) => {
                w.bool(true);
                w.u32(c as u32);
            }
            None => w.bool(false),
        }
        w.vec_f32(&sig.w_veto);
        w.f32(sig.tau_veto);
        w.u32(sig.veto_updates as u32);
        w.bool(sig.is_veto_child);
        match sig.parent_id {
            Some(p) => {
                w.bool(true);
                w.u32(p as u32);
            }
            None => w.bool(false),
        }
    }
    for ed in [&det.e_nov, &det.e_err] {
        w.f64(ed.r_val);
        w.f64(ed.p0);
        w.f64(ed.lambda);
        w.f64(ed.threshold);
        w.u64(ed.steps as u64);
        w.u64(ed.alarms as u64);
    }
    w.u32(det.active_compartment as u32);
    w.u64(det.total_samples_seen as u64);
    w.vec_usize(&det.detected_shifts);
    w.u64(det.sprout_count as u64);
    w.u64(det.reuse_events as u64);
    w.u64(det.veto_split_count as u64);
    w.u64(det.last_shift_sample as u64);

    w.buf
}

pub fn decode_model(payload: &[u8]) -> Result<AutoSupermask16, String> {
    let mut r = Reader::new(payload);
    let dim = r.u32()? as usize;
    let depth = r.u32()? as usize;
    let width = r.u32()? as usize;
    let rank = r.u32()? as usize;
    let l_stem = r.u32()? as usize;
    let b_max = r.u32()? as usize;
    let max_slots = r.u32()? as usize;
    if dim == 0 || dim > 4096 || depth == 0 || depth > 128 || width == 0 || width > 512 {
        return Err("Invalid model dimensions in payload".to_string());
    }
    let base_lr = r.f32()?;
    let seed = r.u64()?;
    let trunk_frozen = r.bool()?;
    let init_fb_alignment = r.f64()?;
    let last_fb_alignment = r.f64()?;
    let total_train_steps = r.u64()? as usize;
    let stream_cursor = r.u64()? as usize;
    let rng_st = [r.u64()?, r.u64()?, r.u64()?, r.u64()?];

    let w_in_shared = r.vec_f32(width * dim + 16)?;
    let b_in_shared = r.vec_f32(width + 16)?;
    let n_tl = r.u32()? as usize;
    if n_tl > depth {
        return Err("Invalid trunk_layers length".to_string());
    }
    let mut trunk_layers = Vec::with_capacity(n_tl);
    for _ in 0..n_tl {
        let w_fwd = r.vec_f32(width * width + 16)?;
        let b_fwd = r.vec_f32(width + 16)?;
        trunk_layers.push(TrunkLayer { w_fwd, b_fwd });
    }

    let n_bases = r.u32()? as usize;
    if n_bases == 0 || n_bases > 64 {
        return Err(format!("Invalid bases length {}", n_bases));
    }
    let mut bases = Vec::with_capacity(n_bases);
    for _ in 0..n_bases {
        let uses_early_branch = r.bool()?;
        let frozen = r.bool()?;
        let w_in = r.vec_f32(width * dim + 16)?;
        let b_in = r.vec_f32(width + 16)?;
        let n_bl = r.u32()? as usize;
        if n_bl != depth {
            return Err("Base layer count mismatch".to_string());
        }
        let mut layers = Vec::with_capacity(n_bl);
        for _ in 0..n_bl {
            let a = r.vec_f32(rank * width + 16)?;
            let ba = r.vec_f32(rank + 16)?;
            let b = r.vec_f32(width * rank + 16)?;
            layers.push(BaseBranchLayer { a, ba, b });
        }
        bases.push(BaseModule {
            uses_early_branch,
            frozen,
            w_in,
            b_in,
            layers,
        });
    }

    let n_slots = r.u32()? as usize;
    if n_slots == 0 || n_slots > 100_000 {
        return Err(format!("Invalid slots count {}", n_slots));
    }
    let mut slots = Vec::with_capacity(n_slots);
    for _ in 0..n_slots {
        let kind = match r.u8()? {
            0 => SlotKind::BaseDirect,
            1 => SlotKind::SupermaskMicro,
            k => return Err(format!("Invalid SlotKind {}", k)),
        };
        let mut base_ids = [0u8; TOP_M_BASES];
        for b in &mut base_ids {
            *b = r.u8()?;
        }
        let mut base_gates_f16 = [0u16; TOP_M_BASES];
        for g in &mut base_gates_f16 {
            *g = r.u16()?;
        }
        let feat_mask_lo = r.u64()?;
        let feat_mask_hi = r.u64()?;
        let mut layer_mask = [0u32; LAYER_MASK_DEPTH];
        for lm in &mut layer_mask {
            *lm = r.u32()?;
        }
        let w_base_sparse_f16 = r.vec_u16(4096)?;
        let w_ad_in_f16 = r.vec_u16(4096)?;
        let b_ad_in_f16 = r.vec_u16(256)?;
        let w_ad_out_f16 = r.vec_u16(1024)?;
        let w_h_in_f16 = r.vec_u16(4096)?;
        let b_h_in_f16 = r.vec_u16(256)?;
        let w_h_out_f16 = r.vec_u16(1024)?;
        let mut b_cls_f16 = [0u16; D_OUT];
        for b in &mut b_cls_f16 {
            *b = r.u16()?;
        }
        slots.push(FrozenTaskSlot {
            kind,
            base_ids,
            base_gates_f16,
            feat_mask_lo,
            feat_mask_hi,
            layer_mask,
            w_base_sparse_f16,
            w_ad_in_f16,
            b_ad_in_f16,
            w_ad_out_f16,
            w_h_in_f16,
            b_h_in_f16,
            w_h_out_f16,
            b_cls_f16,
        });
    }

    // Detector
    let det_k_max = r.u32()? as usize;
    let det_shunt = r.bool()?;
    let n_proj = r.u32()? as usize;
    if n_proj != N_PROJ {
        return Err("Unexpected projection count".to_string());
    }
    let mut proj = Vec::with_capacity(n_proj);
    for _ in 0..n_proj {
        proj.push(r.vec_f32(dim + 16)?);
    }
    let n_sigs = r.u32()? as usize;
    if n_sigs == 0 || n_sigs > 100_000 {
        return Err("Invalid sigs count".to_string());
    }
    let mut sigs = Vec::with_capacity(n_sigs);
    for _ in 0..n_sigs {
        let mu = r.vec_f32(dim + 16)?;
        let euc_ema = r.f32()?;
        let euc_var_ema = r.f32()?;
        let mut proj_mu = [0.0f32; N_PROJ];
        for v in &mut proj_mu {
            *v = r.f32()?;
        }
        let mut proj_e = [0.0f32; N_PROJ];
        for v in &mut proj_e {
            *v = r.f32()?;
        }
        let sub_ema = r.f32()?;
        let sub_var_ema = r.f32()?;
        let n_obs = r.u64()? as usize;
        let err_ema = r.f32()?;
        let min_err_ema = r.f32()?;
        let mature = r.bool()?;
        let locked_stats = r.bool()?;
        let veto_child = if r.bool()? {
            Some(r.u32()? as usize)
        } else {
            None
        };
        let w_veto = r.vec_f32(dim + 16)?;
        let tau_veto = r.f32()?;
        let veto_updates = r.u32()? as usize;
        let is_veto_child = r.bool()?;
        let parent_id = if r.bool()? {
            Some(r.u32()? as usize)
        } else {
            None
        };
        let mut sig = CompartmentSignature::new(dim);
        sig.mu = mu;
        sig.euc_ema = euc_ema;
        sig.euc_var_ema = euc_var_ema;
        sig.proj_mu = proj_mu;
        sig.proj_e = proj_e;
        sig.sub_ema = sub_ema;
        sig.sub_var_ema = sub_var_ema;
        sig.n_obs = n_obs;
        sig.err_ema = err_ema;
        sig.min_err_ema = min_err_ema;
        sig.mature = mature;
        sig.locked_stats = locked_stats;
        sig.veto_child = veto_child;
        sig.w_veto = w_veto;
        sig.tau_veto = tau_veto;
        sig.veto_updates = veto_updates;
        sig.is_veto_child = is_veto_child;
        sig.parent_id = parent_id;
        sig.refresh_cache();
        sigs.push(sig);
    }

    let read_ed = |r: &mut Reader<'_>| -> Result<ShiryaevRobertsEDetector, String> {
        Ok(ShiryaevRobertsEDetector {
            r_val: r.f64()?,
            p0: r.f64()?,
            lambda: r.f64()?,
            threshold: r.f64()?,
            steps: r.u64()? as usize,
            alarms: r.u64()? as usize,
        })
    };
    let e_nov = read_ed(&mut r)?;
    let e_err = read_ed(&mut r)?;
    let active_compartment = r.u32()? as usize;
    let total_samples_seen = r.u64()? as usize;
    let detected_shifts = r.vec_usize(100_000)?;
    let sprout_count = r.u64()? as usize;
    let reuse_events = r.u64()? as usize;
    let veto_split_count = r.u64()? as usize;
    let last_shift_sample = r.u64()? as usize;

    if r.pos != payload.len() {
        return Err(format!(
            "Trailing {} bytes in payload",
            payload.len() - r.pos
        ));
    }

    let mut detector = ApicalContextDetector::new(dim, det_k_max, det_shunt, seed);
    detector.proj = proj;
    detector.sigs = sigs;
    detector.e_nov = e_nov;
    detector.e_err = e_err;
    detector.active_compartment = active_compartment.min(detector.sigs.len() - 1);
    detector.total_samples_seen = total_samples_seen;
    detector.detected_shifts = detected_shifts;
    detector.sprout_count = sprout_count;
    detector.reuse_events = reuse_events;
    detector.veto_split_count = veto_split_count;
    detector.last_shift_sample = last_shift_sample;

    Ok(AutoSupermask16 {
        dim,
        depth,
        width,
        rank,
        l_stem,
        b_max,
        max_slots,
        base_lr,
        seed,
        w_in_shared,
        b_in_shared,
        trunk_layers,
        trunk_frozen,
        trunk_trainer: None,
        bases,
        slots,
        active: ActiveTrainer::None,
        detector,
        rng: Rng::from_state(rng_st),
        init_fb_alignment,
        last_fb_alignment,
        total_train_steps,
        stream_cursor,
    })
}

// -----------------------------------------------------------------------------
// SHA-256 Envelope Framing + Atomic Commit + Verified Recovery
// -----------------------------------------------------------------------------

pub fn build_envelope(payload: &[u8]) -> (Vec<u8>, String) {
    let digest = sha256(payload);
    let hex = sha256_hex(payload);
    let mut env = Vec::with_capacity(HEADER_LEN + payload.len());
    env.extend_from_slice(MAGIC);
    env.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
    env.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    env.extend_from_slice(&digest);
    env.extend_from_slice(payload);
    (env, hex)
}

pub fn verify_and_extract_envelope(bytes: &[u8]) -> Result<(&[u8], String), String> {
    if bytes.len() < HEADER_LEN {
        return Err(format!(
            "Envelope truncated: {} bytes < header {}",
            bytes.len(),
            HEADER_LEN
        ));
    }
    if &bytes[0..8] != MAGIC {
        return Err("Invalid magic header".to_string());
    }
    let ver = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
    if ver != FORMAT_VERSION {
        return Err(format!("Unsupported format version {}", ver));
    }
    let declared_len = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
    let payload = &bytes[HEADER_LEN..];
    if payload.len() != declared_len {
        return Err(format!(
            "Payload length mismatch: declared {}, actual {}",
            declared_len,
            payload.len()
        ));
    }
    let expected_sha = &bytes[16..48];
    let actual_sha = sha256(payload);
    if actual_sha.as_slice() != expected_sha {
        return Err("SHA-256 checksum mismatch (corrupted file)".to_string());
    }
    Ok((payload, sha256_hex(payload)))
}

fn write_and_sync_file(path: &Path, bytes: &[u8]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create parent dir {:?}: {}", parent, e))?;
        }
    }
    let mut f = File::create(path).map_err(|e| format!("Failed to create {:?}: {}", path, e))?;
    f.write_all(bytes)
        .map_err(|e| format!("Failed to write {:?}: {}", path, e))?;
    f.sync_all()
        .map_err(|e| format!("Failed to fsync {:?}: {}", path, e))?;
    Ok(())
}

fn atomic_replace(src: &Path, dst: &Path) -> Result<(), String> {
    match fs::rename(src, dst) {
        Ok(()) => Ok(()),
        Err(_first_err) => {
            // Windows fallback if destination exists and rename returned AlreadyExists/PermissionDenied
            if dst.exists() {
                fs::remove_file(dst)
                    .map_err(|e| format!("Failed to replace {:?}: {}", dst, e))?;
            }
            fs::rename(src, dst)
                .map_err(|e| format!("Failed to rename {:?} -> {:?}: {}", src, dst, e))
        }
    }
}

fn read_valid_envelope_file(path: &Path) -> Result<(AutoSupermask16, String, usize), String> {
    let mut f = File::open(path).map_err(|e| format!("Open failed {:?}: {}", path, e))?;
    let mut bytes = Vec::new();
    f.read_to_end(&mut bytes)
        .map_err(|e| format!("Read failed {:?}: {}", path, e))?;
    let (payload, hex) = verify_and_extract_envelope(&bytes)?;
    let model = decode_model(payload)?;
    Ok((model, hex, bytes.len()))
}

/// Atomically saves full `AutoSupermask16` state to `path` with SHA-256 checksum and `.bak` safety.
pub fn save_atomic(model: &AutoSupermask16, path: &Path) -> Result<SaveReport, String> {
    let payload = encode_model(model);
    let (envelope, hex) = build_envelope(&payload);
    let tmp_path = tmp_path_for(path);
    let bak_path = bak_path_for(path);
    let bak_tmp = bak_tmp_path_for(path);

    // 1. Write & fsync `.tmp`
    write_and_sync_file(&tmp_path, &envelope)?;

    // 2. If existing primary `path` is valid, preserve it atomically into `.bak`!
    let mut backup_updated = false;
    if path.is_file() {
        if let Ok(prev_bytes) = fs::read(path) {
            if verify_and_extract_envelope(&prev_bytes).is_ok() {
                write_and_sync_file(&bak_tmp, &prev_bytes)?;
                atomic_replace(&bak_tmp, &bak_path)?;
                backup_updated = true;
            }
        }
    }

    // 3. Atomically commit `.tmp` -> `path`
    atomic_replace(&tmp_path, path)?;

    // 4. If no `.bak` existed yet (first save), seed `.bak` atomically too so future corruption heals!
    if !bak_path.is_file() {
        write_and_sync_file(&bak_tmp, &envelope)?;
        atomic_replace(&bak_tmp, &bak_path)?;
        backup_updated = true;
    }

    Ok(SaveReport {
        path: path.to_string_lossy().to_string(),
        bytes_written: envelope.len(),
        sha256_hex: hex,
        backup_updated,
    })
}

/// Loads `AutoSupermask16` with full SHA-256 verification, orphan `.tmp` cleanup, and automatic
/// self-healing fallback to `.bak` if primary was truncated or corrupted!
pub fn load_with_recovery(path: &Path) -> Result<LoadReport, String> {
    let tmp_path = tmp_path_for(path);
    let bak_path = bak_path_for(path);
    let bak_tmp = bak_tmp_path_for(path);

    let mut cleaned_orphan_tmp = false;
    if tmp_path.exists() {
        let _ = fs::remove_file(&tmp_path);
        cleaned_orphan_tmp = true;
    }
    if bak_tmp.exists() {
        let _ = fs::remove_file(&bak_tmp);
        cleaned_orphan_tmp = true;
    }

    match read_valid_envelope_file(path) {
        Ok((model, hex, bytes_read)) => Ok(LoadReport {
            model,
            source: "primary".to_string(),
            recovered_from_backup: false,
            cleaned_orphan_tmp,
            sha256_hex: hex,
            bytes_read,
        }),
        Err(primary_err) => match read_valid_envelope_file(&bak_path) {
            Ok((model, hex, bytes_read)) => {
                // Self-heal primary atomically from verified backup
                if let Ok(bak_bytes) = fs::read(&bak_path) {
                    if write_and_sync_file(&tmp_path, &bak_bytes).is_ok() {
                        let _ = atomic_replace(&tmp_path, path);
                    }
                }
                Ok(LoadReport {
                    model,
                    source: "backup".to_string(),
                    recovered_from_backup: true,
                    cleaned_orphan_tmp,
                    sha256_hex: hex,
                    bytes_read,
                })
            }
            Err(bak_err) => Err(format!(
                "No valid checkpoint found (primary: {}; backup: {})",
                primary_err, bak_err
            )),
        },
    }
}

/// Verifiably removes primary, `.tmp`, `.bak`, and `.bak.tmp` files (`0` disk residues).
pub fn purge_persistence_files(path: &Path) -> Result<usize, String> {
    let targets = [
        path.to_path_buf(),
        tmp_path_for(path),
        bak_path_for(path),
        bak_tmp_path_for(path),
    ];
    for p in &targets {
        if p.exists() {
            fs::remove_file(p).map_err(|e| format!("Failed to delete {:?}: {}", p, e))?;
        }
    }
    let residues = targets.iter().filter(|p| p.exists()).count();
    Ok(residues)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::supermask::DEFAULT_LR;
    use crate::tasks::make_test1_4tasks;

    #[test]
    fn test_atomic_save_load_orphan_tmp_and_corrupt_primary_recovery() {
        let dir = std::env::temp_dir().join("glypton52_supermask_persist_test");
        let _ = fs::create_dir_all(&dir);
        let path = dir.join("state_test.sm52");
        let _ = purge_persistence_files(&path);

        let tasks = make_test1_4tasks(314, 96, 32, None);
        let mut model = AutoSupermask16::new(16, 12, 32, 6, 16, 64, 314);
        model.train_blind_stream(&tasks[0].train, 16, DEFAULT_LR);
        model.freeze_active_and_trunk(true);

        let preds_before: Vec<usize> = tasks[0].test.iter().map(|s| model.predict(&s.x)).collect();

        // 1. Atomic save -> SHA-256 verified load
        let rep = save_atomic(&model, &path).expect("save_atomic failed");
        assert!(rep.bytes_written > HEADER_LEN);
        assert_eq!(rep.sha256_hex.len(), 64);

        // 2. Simulate crashed half-written `.tmp` left on disk!
        fs::write(tmp_path_for(&path), b"GLYP52SM_TRUNCATED_HALF_WRITE").unwrap();
        let loaded1 = load_with_recovery(&path).expect("load with orphan tmp failed");
        assert!(loaded1.cleaned_orphan_tmp);
        assert!(!loaded1.recovered_from_backup);
        assert!(!tmp_path_for(&path).exists());
        let preds_after1: Vec<usize> = tasks[0]
            .test
            .iter()
            .map(|s| loaded1.model.predict(&s.x))
            .collect();
        assert_eq!(preds_before, preds_after1);

        // 3. Simulate truncated / corrupted primary file -> MUST recover cleanly from `.bak`!
        let mut raw = fs::read(&path).unwrap();
        raw.truncate(raw.len() / 2);
        fs::write(&path, &raw).unwrap();
        let loaded2 = load_with_recovery(&path).expect("recovery from backup failed");
        assert!(loaded2.recovered_from_backup);
        assert_eq!(loaded2.source, "backup");
        let preds_after2: Vec<usize> = tasks[0]
            .test
            .iter()
            .map(|s| loaded2.model.predict(&s.x))
            .collect();
        assert_eq!(preds_before, preds_after2);

        // 4. Simulate bit-flip corruption in primary -> MUST detect SHA-256 mismatch and heal from `.bak`!
        let mut flipped = fs::read(&path).unwrap();
        let last = flipped.len() - 1;
        flipped[last] ^= 0xFF;
        fs::write(&path, &flipped).unwrap();
        let loaded3 = load_with_recovery(&path).expect("recovery from bit-flip failed");
        assert!(loaded3.recovered_from_backup);
        let preds_after3: Vec<usize> = tasks[0]
            .test
            .iter()
            .map(|s| loaded3.model.predict(&s.x))
            .collect();
        assert_eq!(preds_before, preds_after3);

        // 5. Verifiable purge -> 0 disk residues!
        let residues = purge_persistence_files(&path).unwrap();
        assert_eq!(residues, 0);
        let _ = fs::remove_dir(&dir);
    }
}

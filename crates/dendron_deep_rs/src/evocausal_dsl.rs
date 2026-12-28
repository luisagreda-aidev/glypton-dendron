//! Typed AST DSL (depth 1-3, 1-3 slots, 8 universal schemas, k in {2,3,4} thresholds, MacroLib, stateless Decoders).

use std::collections::HashMap;
use std::sync::OnceLock;

use crate::json_io::JsonVal;

pub const ABSTAIN_STR: &str = "__ABSTAIN__";
pub const N_SCHEMAS: usize = 8;
pub const N_TEMPLATES: usize = 58;
pub const MAX_SLOTS: usize = 3;
pub const MAX_AST_DEPTH: u8 = 3;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SlotKind {
    Val,
    Int,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlotSpec {
    pub is_keyed: bool,
    pub kind: SlotKind,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Schema {
    pub idx: usize,
    pub id: &'static str,
    pub n_slots: usize,
    pub slots: [SlotSpec; 3],
    pub mdl_bits: f32,
}

impl Schema {
    pub fn is_keyed(&self) -> bool {
        self.slots[0].is_keyed
    }

    pub fn active_slots(&self) -> &[SlotSpec] {
        &self.slots[..self.n_slots]
    }

    pub fn init_registers(&self) -> [SlotVal; 3] {
        let mut reg = [SlotVal::Int(0); 3];
        for i in 0..self.n_slots {
            reg[i] = match self.slots[i].kind {
                SlotKind::Val => SlotVal::Null,
                SlotKind::Int => SlotVal::Int(0),
            };
        }
        reg
    }

    pub fn full_writes_mask(&self) -> u8 {
        match self.n_slots {
            1 => 0b001,
            2 => 0b011,
            3 => 0b111,
            _ => 0b001,
        }
    }
}

const S_VAL_KEY: SlotSpec = SlotSpec {
    is_keyed: true,
    kind: SlotKind::Val,
};
const S_INT_KEY: SlotSpec = SlotSpec {
    is_keyed: true,
    kind: SlotKind::Int,
};
const S_INT_SCALAR: SlotSpec = SlotSpec {
    is_keyed: false,
    kind: SlotKind::Int,
};

pub const SCHEMAS: [Schema; N_SCHEMAS] = [
    Schema {
        idx: 0,
        id: "S1_VAL_KEY",
        n_slots: 1,
        slots: [S_VAL_KEY, S_INT_KEY, S_INT_KEY],
        mdl_bits: 4.0,
    },
    Schema {
        idx: 1,
        id: "S1_INT_KEY",
        n_slots: 1,
        slots: [S_INT_KEY, S_INT_KEY, S_INT_KEY],
        mdl_bits: 4.0,
    },
    Schema {
        idx: 2,
        id: "S1_INT_SCALAR",
        n_slots: 1,
        slots: [S_INT_SCALAR, S_INT_KEY, S_INT_KEY],
        mdl_bits: 4.5,
    },
    Schema {
        idx: 3,
        id: "S2_INT_INT_KEY",
        n_slots: 2,
        slots: [S_INT_KEY, S_INT_KEY, S_INT_KEY],
        mdl_bits: 6.5,
    },
    Schema {
        idx: 4,
        id: "S2_VAL_INT_KEY",
        n_slots: 2,
        slots: [S_VAL_KEY, S_INT_KEY, S_INT_KEY],
        mdl_bits: 6.5,
    },
    Schema {
        idx: 5,
        id: "S2_VAL_VAL_KEY",
        n_slots: 2,
        slots: [S_VAL_KEY, S_VAL_KEY, S_INT_KEY],
        mdl_bits: 6.5,
    },
    Schema {
        idx: 6,
        id: "S3_INT_INT_INT_KEY",
        n_slots: 3,
        slots: [S_INT_KEY, S_INT_KEY, S_INT_KEY],
        mdl_bits: 9.0,
    },
    Schema {
        idx: 7,
        id: "S3_VAL_INT_INT_KEY",
        n_slots: 3,
        slots: [S_VAL_KEY, S_INT_KEY, S_INT_KEY],
        mdl_bits: 9.0,
    },
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum SlotVal {
    Null,
    Sym(u16),
    Int(i32),
}

impl SlotVal {
    #[inline]
    pub fn as_int(self) -> i32 {
        match self {
            SlotVal::Int(v) => v,
            _ => 0,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Outcome {
    Null,
    Str(String),
}

impl Outcome {
    pub fn abstain() -> Self {
        Outcome::Str(ABSTAIN_STR.to_string())
    }

    pub fn is_abstain(&self) -> bool {
        matches!(self, Outcome::Str(s) if s == ABSTAIN_STR)
    }

    pub fn from_json(v: &JsonVal) -> Self {
        match v {
            JsonVal::Null => Outcome::Null,
            JsonVal::Str(s) => Outcome::Str(s.clone()),
            JsonVal::Bool(b) => Outcome::Str(if *b { "1" } else { "0" }.to_string()),
            JsonVal::Num(n) => {
                if n.fract() == 0.0 {
                    Outcome::Str((*n as i64).to_string())
                } else {
                    Outcome::Str(n.to_string())
                }
            }
            other => Outcome::Str(other.to_json_string()),
        }
    }

    pub fn to_json(&self) -> JsonVal {
        match self {
            Outcome::Null => JsonVal::Null,
            Outcome::Str(s) => JsonVal::Str(s.clone()),
        }
    }

    pub fn as_display(&self) -> &str {
        match self {
            Outcome::Null => "null",
            Outcome::Str(s) => s.as_str(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum AtomOp {
    NoOp,
    SetVal(u8),
    SetValIfNull(u8),
    ClrIfEqVal(u8),
    SetConst(u8, i32),
    XorBit(u8),
    IncSat(u8, i32),
    DecSat(u8),
    IncMod(u8, i32),
    SwapPair(u8, i32, i32),
    CopySlot(u8, u8),
    ShiftValNeq,
    ValRepeatXor,
}

impl AtomOp {
    #[inline]
    pub fn eval(&self, slots: &mut [SlotVal; 3], ev_val: u16) {
        match *self {
            AtomOp::NoOp => {}
            AtomOp::SetVal(s) => {
                slots[s as usize] = SlotVal::Sym(ev_val);
            }
            AtomOp::SetValIfNull(s) => {
                if slots[s as usize] == SlotVal::Null {
                    slots[s as usize] = SlotVal::Sym(ev_val);
                }
            }
            AtomOp::ClrIfEqVal(s) => {
                if slots[s as usize] == SlotVal::Sym(ev_val) {
                    slots[s as usize] = SlotVal::Null;
                }
            }
            AtomOp::SetConst(s, c) => {
                slots[s as usize] = SlotVal::Int(c);
            }
            AtomOp::XorBit(s) => {
                let c = slots[s as usize].as_int() & 1;
                slots[s as usize] = SlotVal::Int(1 - c);
            }
            AtomOp::IncSat(s, cap) => {
                let c = slots[s as usize].as_int();
                slots[s as usize] = SlotVal::Int((c + 1).min(cap));
            }
            AtomOp::DecSat(s) => {
                let c = slots[s as usize].as_int();
                slots[s as usize] = SlotVal::Int((c - 1).max(0));
            }
            AtomOp::IncMod(s, m) => {
                let c = slots[s as usize].as_int();
                let m_pos = m.max(2);
                slots[s as usize] = SlotVal::Int((c + 1).rem_euclid(m_pos));
            }
            AtomOp::SwapPair(s, a, b) => {
                let c = slots[s as usize].as_int();
                if c == a {
                    slots[s as usize] = SlotVal::Int(b);
                } else if c == b {
                    slots[s as usize] = SlotVal::Int(a);
                }
            }
            AtomOp::CopySlot(dst, src) => {
                slots[dst as usize] = slots[src as usize];
            }
            AtomOp::ShiftValNeq => {
                let s0 = slots[0];
                if s0 != SlotVal::Sym(ev_val) {
                    slots[1] = s0;
                    slots[0] = SlotVal::Sym(ev_val);
                }
            }
            AtomOp::ValRepeatXor => {
                let s0 = slots[0];
                if s0 == SlotVal::Sym(ev_val) {
                    let s1 = slots[1].as_int() & 1;
                    slots[1] = SlotVal::Int(1 - s1);
                }
                slots[0] = SlotVal::Sym(ev_val);
            }
        }
    }

    pub fn compatible_with(&self, schema: &Schema) -> bool {
        let n = schema.n_slots as u8;
        let is_val = |s: u8| s < n && schema.slots[s as usize].kind == SlotKind::Val;
        let is_int = |s: u8| s < n && schema.slots[s as usize].kind == SlotKind::Int;
        match *self {
            AtomOp::NoOp => true,
            AtomOp::SetVal(s) | AtomOp::SetValIfNull(s) | AtomOp::ClrIfEqVal(s) => is_val(s),
            AtomOp::SetConst(s, _)
            | AtomOp::XorBit(s)
            | AtomOp::IncSat(s, _)
            | AtomOp::DecSat(s)
            | AtomOp::IncMod(s, _)
            | AtomOp::SwapPair(s, _, _) => is_int(s),
            AtomOp::CopySlot(dst, src) => {
                dst < n
                    && src < n
                    && dst != src
                    && schema.slots[dst as usize].kind == schema.slots[src as usize].kind
            }
            AtomOp::ShiftValNeq => is_val(0) && is_val(1),
            AtomOp::ValRepeatXor => is_val(0) && is_int(1),
        }
    }

    pub fn writes_mask(&self) -> u8 {
        match *self {
            AtomOp::NoOp => 0,
            AtomOp::SetVal(s)
            | AtomOp::SetValIfNull(s)
            | AtomOp::ClrIfEqVal(s)
            | AtomOp::SetConst(s, _)
            | AtomOp::XorBit(s)
            | AtomOp::IncSat(s, _)
            | AtomOp::DecSat(s)
            | AtomOp::IncMod(s, _)
            | AtomOp::SwapPair(s, _, _)
            | AtomOp::CopySlot(s, _) => 1u8 << s,
            AtomOp::ShiftValNeq | AtomOp::ValRepeatXor => 0b011,
        }
    }

    pub fn mdl_bits(&self) -> f32 {
        match *self {
            AtomOp::NoOp => 1.0,
            AtomOp::SetVal(s) => 3.0 + 0.3 * s as f32,
            AtomOp::SetConst(s, c) => {
                let c_bits = match c {
                    0 => 0.0,
                    1 => 0.15,
                    _ => 0.85,
                };
                3.1 + c_bits + 0.3 * s as f32
            }
            AtomOp::XorBit(s) => 3.2 + 0.3 * s as f32,
            AtomOp::DecSat(s) => 3.55 + 0.3 * s as f32,
            AtomOp::IncSat(s, cap) => {
                let cap_cost = if cap <= 2 {
                    0.0
                } else if cap <= 4 {
                    0.15
                } else {
                    0.35
                };
                3.65 + cap_cost + 0.3 * s as f32
            }
            AtomOp::IncMod(s, m) => 4.1 + 0.2 * (m - 2).max(0) as f32 + 0.3 * s as f32,
            AtomOp::SetValIfNull(s) | AtomOp::ClrIfEqVal(s) => 4.2 + 0.3 * s as f32,
            AtomOp::CopySlot(dst, src) => 4.4 + 0.2 * dst.max(src) as f32,
            // Two-parameter permutation (a, b) requires more description bits than 1-param atoms
            AtomOp::SwapPair(s, _, _) => 4.7 + 0.3 * s as f32,
            AtomOp::ShiftValNeq | AtomOp::ValRepeatXor => 5.0,
        }
    }

    pub fn pretty(&self) -> String {
        match *self {
            AtomOp::NoOp => "NoOp".to_string(),
            AtomOp::SetVal(s) => format!("SetVal(s{})", s),
            AtomOp::SetValIfNull(s) => format!("SetValIfNull(s{})", s),
            AtomOp::ClrIfEqVal(s) => format!("ClrIfEqVal(s{})", s),
            AtomOp::SetConst(s, c) => format!("SetConst(s{},{})", s, c),
            AtomOp::XorBit(s) => format!("XorBit(s{})", s),
            AtomOp::IncSat(s, cap) => format!("IncSat(s{},{})", s, cap),
            AtomOp::DecSat(s) => format!("DecSat(s{})", s),
            AtomOp::IncMod(s, m) => format!("IncMod(s{},{})", s, m),
            AtomOp::SwapPair(s, a, b) => format!("SwapPair(s{},{},{})", s, a, b),
            AtomOp::CopySlot(d, sr) => format!("CopySlot(s{},s{})", d, sr),
            AtomOp::ShiftValNeq => "ShiftValNeq".to_string(),
            AtomOp::ValRepeatXor => "ValRepeatXor".to_string(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Pred {
    SlotEq(u8, i32),
    SlotGe(u8, i32),
    SlotEqVal(u8),
    SlotIsNull(u8),
}

impl Pred {
    #[inline]
    pub fn eval(&self, slots: &[SlotVal; 3], ev_val: u16) -> bool {
        match *self {
            Pred::SlotEq(s, c) => slots[s as usize].as_int() == c,
            Pred::SlotGe(s, k) => slots[s as usize].as_int() >= k,
            Pred::SlotEqVal(s) => slots[s as usize] == SlotVal::Sym(ev_val),
            Pred::SlotIsNull(s) => slots[s as usize] == SlotVal::Null,
        }
    }

    pub fn compatible_with(&self, schema: &Schema) -> bool {
        let n = schema.n_slots as u8;
        match *self {
            Pred::SlotEq(s, _) | Pred::SlotGe(s, _) => {
                s < n && schema.slots[s as usize].kind == SlotKind::Int
            }
            Pred::SlotEqVal(s) | Pred::SlotIsNull(s) => {
                s < n && schema.slots[s as usize].kind == SlotKind::Val
            }
        }
    }

    pub fn mdl_bits(&self) -> f32 {
        match *self {
            Pred::SlotEq(s, _) => 1.5 + 0.15 * s as f32,
            Pred::SlotGe(s, k) => 1.7 + 0.15 * s as f32 + 0.1 * k as f32,
            Pred::SlotEqVal(s) | Pred::SlotIsNull(s) => 1.6 + 0.15 * s as f32,
        }
    }

    pub fn pretty(&self) -> String {
        match *self {
            Pred::SlotEq(s, c) => format!("s{}=={}", s, c),
            Pred::SlotGe(s, k) => format!("s{}>={}", s, k),
            Pred::SlotEqVal(s) => format!("s{}==val", s),
            Pred::SlotIsNull(s) => format!("s{}==null", s),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum OpAst {
    Atom(AtomOp),
    If(Pred, Box<OpAst>, Box<OpAst>),
    Seq(Box<OpAst>, Box<OpAst>),
}

impl OpAst {
    pub fn atom(a: AtomOp) -> Self {
        OpAst::Atom(a)
    }

    pub fn if_else(p: Pred, t: OpAst, e: OpAst) -> Self {
        OpAst::If(p, Box::new(t), Box::new(e))
    }

    pub fn seq(a: OpAst, b: OpAst) -> Self {
        OpAst::Seq(Box::new(a), Box::new(b))
    }

    #[inline]
    pub fn eval(&self, slots: &mut [SlotVal; 3], ev_val: u16) {
        match self {
            OpAst::Atom(a) => a.eval(slots, ev_val),
            OpAst::If(pred, then_br, else_br) => {
                if pred.eval(slots, ev_val) {
                    then_br.eval(slots, ev_val);
                } else {
                    else_br.eval(slots, ev_val);
                }
            }
            OpAst::Seq(first, second) => {
                first.eval(slots, ev_val);
                second.eval(slots, ev_val);
            }
        }
    }

    pub fn depth(&self) -> u8 {
        match self {
            OpAst::Atom(_) => 1,
            OpAst::If(_, t, e) => 1 + t.depth().max(e.depth()),
            OpAst::Seq(a, b) => 1 + a.depth().max(b.depth()),
        }
    }

    pub fn is_noop(&self) -> bool {
        matches!(self, OpAst::Atom(AtomOp::NoOp))
    }

    pub fn compatible_with(&self, schema: &Schema) -> bool {
        match self {
            OpAst::Atom(a) => a.compatible_with(schema),
            OpAst::If(p, t, e) => {
                p.compatible_with(schema)
                    && t.compatible_with(schema)
                    && e.compatible_with(schema)
            }
            OpAst::Seq(a, b) => a.compatible_with(schema) && b.compatible_with(schema),
        }
    }

    pub fn writes_mask(&self) -> u8 {
        match self {
            OpAst::Atom(a) => a.writes_mask(),
            OpAst::If(_, t, e) => t.writes_mask() | e.writes_mask(),
            OpAst::Seq(a, b) => a.writes_mask() | b.writes_mask(),
        }
    }

    pub fn mdl_bits(&self) -> f32 {
        match self {
            OpAst::Atom(a) => a.mdl_bits(),
            OpAst::If(p, t, e) => {
                let else_bits = if e.is_noop() { 0.35 } else { e.mdl_bits() };
                1.5 + p.mdl_bits() + t.mdl_bits() + else_bits
            }
            OpAst::Seq(a, b) => 1.3 + a.mdl_bits() + b.mdl_bits(),
        }
    }

    pub fn pretty(&self) -> String {
        match self {
            OpAst::Atom(a) => a.pretty(),
            OpAst::If(p, t, e) => {
                if e.is_noop() {
                    format!("If({}, {})", p.pretty(), t.pretty())
                } else {
                    format!("If({}, {}, {})", p.pretty(), t.pretty(), e.pretty())
                }
            }
            OpAst::Seq(a, b) => format!("Seq({}, {})", a.pretty(), b.pretty()),
        }
    }
}

#[derive(Debug, Clone)]
pub struct AstTemplate {
    pub idx: usize,
    pub id: &'static str,
    pub ast: OpAst,
    pub depth: u8,
    pub base_mdl: f32,
    pub writes_mask: u8,
    pub compat_schemas: [bool; N_SCHEMAS],
}

fn build_catalog() -> Vec<AstTemplate> {
    use AtomOp::*;
    use Pred::*;

    let raw: Vec<(&'static str, OpAst)> = vec![
        // --- Depth 1 (28 atomic templates) ---
        ("NO_OP", OpAst::atom(NoOp)),
        ("SET_S0_VAL", OpAst::atom(SetVal(0))),
        ("SET_S0_IF_NULL", OpAst::atom(SetValIfNull(0))),
        ("CLR_S0_IF_EQ_VAL", OpAst::atom(ClrIfEqVal(0))),
        ("SET_S0_0", OpAst::atom(SetConst(0, 0))),
        ("SET_S0_1", OpAst::atom(SetConst(0, 1))),
        ("SET_S0_2", OpAst::atom(SetConst(0, 2))),
        ("XOR_S0", OpAst::atom(XorBit(0))),
        ("INC_SAT2_S0", OpAst::atom(IncSat(0, 2))),
        ("INC_SAT4_S0", OpAst::atom(IncSat(0, 4))),
        ("INC_SAT8_S0", OpAst::atom(IncSat(0, 8))),
        ("DEC_SAT_S0", OpAst::atom(DecSat(0))),
        ("INC_MOD3_S0", OpAst::atom(IncMod(0, 3))),
        ("SWAP_01_S0", OpAst::atom(SwapPair(0, 0, 1))),
        ("SWAP_12_S0", OpAst::atom(SwapPair(0, 1, 2))),
        ("SWAP_02_S0", OpAst::atom(SwapPair(0, 0, 2))),
        ("SET_S1_0", OpAst::atom(SetConst(1, 0))),
        ("SET_S1_1", OpAst::atom(SetConst(1, 1))),
        ("XOR_S1", OpAst::atom(XorBit(1))),
        ("INC_SAT4_S1", OpAst::atom(IncSat(1, 4))),
        ("DEC_SAT_S1", OpAst::atom(DecSat(1))),
        ("COPY_S1_FROM_S0", OpAst::atom(CopySlot(1, 0))),
        ("SHIFT_VAL_NEQ", OpAst::atom(ShiftValNeq)),
        ("VAL_REPEAT_XOR_S1", OpAst::atom(ValRepeatXor)),
        ("SET_S2_0", OpAst::atom(SetConst(2, 0))),
        ("SET_S2_1", OpAst::atom(SetConst(2, 1))),
        ("XOR_S2", OpAst::atom(XorBit(2))),
        ("INC_SAT4_S2", OpAst::atom(IncSat(2, 4))),
        // --- Depth 2 (19 templates: If & Seq over atoms, thresholds k in {2,3,4}) ---
        (
            "IF_S0_EQ1_XOR_S1",
            OpAst::if_else(SlotEq(0, 1), OpAst::atom(XorBit(1)), OpAst::atom(NoOp)),
        ),
        (
            "IF_S0_EQ0_XOR_S1",
            OpAst::if_else(SlotEq(0, 0), OpAst::atom(XorBit(1)), OpAst::atom(NoOp)),
        ),
        (
            "IF_S0_EQ1_SET_S1_1",
            OpAst::if_else(SlotEq(0, 1), OpAst::atom(SetConst(1, 1)), OpAst::atom(NoOp)),
        ),
        (
            "IF_S0_EQ1_SET_S1_1_ELSE_0",
            OpAst::if_else(
                SlotEq(0, 1),
                OpAst::atom(SetConst(1, 1)),
                OpAst::atom(SetConst(1, 0)),
            ),
        ),
        (
            "IF_S0_EQ1_INC4_S1",
            OpAst::if_else(SlotEq(0, 1), OpAst::atom(IncSat(1, 4)), OpAst::atom(NoOp)),
        ),
        (
            "IF_S0_GE2_SET_S1_1",
            OpAst::if_else(SlotGe(0, 2), OpAst::atom(SetConst(1, 1)), OpAst::atom(NoOp)),
        ),
        (
            "IF_S0_GE2_SET_S1_1_ELSE_INC_S0",
            OpAst::if_else(
                SlotGe(0, 2),
                OpAst::atom(SetConst(1, 1)),
                OpAst::atom(IncSat(0, 4)),
            ),
        ),
        (
            "IF_S0_GE3_SET_S1_1_ELSE_INC_S0",
            OpAst::if_else(
                SlotGe(0, 3),
                OpAst::atom(SetConst(1, 1)),
                OpAst::atom(IncSat(0, 4)),
            ),
        ),
        (
            "IF_S0_GE2_XOR_S1",
            OpAst::if_else(SlotGe(0, 2), OpAst::atom(XorBit(1)), OpAst::atom(NoOp)),
        ),
        (
            "IF_S0_GE2_INC4_S1",
            OpAst::if_else(SlotGe(0, 2), OpAst::atom(IncSat(1, 4)), OpAst::atom(NoOp)),
        ),
        (
            "IF_S0_GE3_XOR_S1",
            OpAst::if_else(SlotGe(0, 3), OpAst::atom(XorBit(1)), OpAst::atom(NoOp)),
        ),
        (
            "IF_S0_GE4_SET_S1_1_ELSE_INC_S0",
            OpAst::if_else(
                SlotGe(0, 4),
                OpAst::atom(SetConst(1, 1)),
                OpAst::atom(IncSat(0, 8)),
            ),
        ),
        (
            "IF_S0_EQVAL_INC4_S1_ELSE_CLR",
            OpAst::if_else(
                SlotEqVal(0),
                OpAst::atom(IncSat(1, 4)),
                OpAst::atom(SetConst(1, 0)),
            ),
        ),
        (
            "IF_S0_EQVAL_XOR_S1",
            OpAst::if_else(SlotEqVal(0), OpAst::atom(XorBit(1)), OpAst::atom(NoOp)),
        ),
        (
            "IF_S0_NULL_SET_VAL_ELSE_INC_S1",
            OpAst::if_else(
                SlotIsNull(0),
                OpAst::atom(SetVal(0)),
                OpAst::atom(IncSat(1, 4)),
            ),
        ),
        (
            "IF_S1_EQ1_XOR_S2",
            OpAst::if_else(SlotEq(1, 1), OpAst::atom(XorBit(2)), OpAst::atom(NoOp)),
        ),
        (
            "IF_S1_GE2_SET_S2_1",
            OpAst::if_else(SlotGe(1, 2), OpAst::atom(SetConst(2, 1)), OpAst::atom(NoOp)),
        ),
        (
            "IF_S1_GE2_XOR_S2",
            OpAst::if_else(SlotGe(1, 2), OpAst::atom(XorBit(2)), OpAst::atom(NoOp)),
        ),
        (
            "SEQ_INC4_S0_XOR_S1",
            OpAst::seq(OpAst::atom(IncSat(0, 4)), OpAst::atom(XorBit(1))),
        ),
        // --- Depth 3 (11 nested If/Seq templates, including 3-slot coupled cascades) ---
        (
            "IF_S0_EQ1_IF_S1_EQ1_XOR_S2",
            OpAst::if_else(
                SlotEq(0, 1),
                OpAst::if_else(SlotEq(1, 1), OpAst::atom(XorBit(2)), OpAst::atom(NoOp)),
                OpAst::atom(NoOp),
            ),
        ),
        (
            "IF_S0_GE2_SEQ_CLR0_INC1",
            OpAst::if_else(
                SlotGe(0, 2),
                OpAst::seq(OpAst::atom(SetConst(0, 0)), OpAst::atom(IncSat(1, 4))),
                OpAst::atom(NoOp),
            ),
        ),
        (
            "IF_S0_GE3_SEQ_CLR0_INC1",
            OpAst::if_else(
                SlotGe(0, 3),
                OpAst::seq(OpAst::atom(SetConst(0, 0)), OpAst::atom(IncSat(1, 4))),
                OpAst::atom(NoOp),
            ),
        ),
        (
            "SEQ_INC4_S0_IF_GE2_XOR_S1",
            OpAst::seq(
                OpAst::atom(IncSat(0, 4)),
                OpAst::if_else(SlotGe(0, 2), OpAst::atom(XorBit(1)), OpAst::atom(NoOp)),
            ),
        ),
        (
            "SEQ_INC4_S0_IF_GE3_SET_S1_1",
            OpAst::seq(
                OpAst::atom(IncSat(0, 4)),
                OpAst::if_else(SlotGe(0, 3), OpAst::atom(SetConst(1, 1)), OpAst::atom(NoOp)),
            ),
        ),
        (
            "SEQ_INC8_S0_IF_GE4_SET_S1_1",
            OpAst::seq(
                OpAst::atom(IncSat(0, 8)),
                OpAst::if_else(SlotGe(0, 4), OpAst::atom(SetConst(1, 1)), OpAst::atom(NoOp)),
            ),
        ),
        (
            "SEQ_CASCADE_S0_S1_S2_XOR",
            OpAst::seq(
                OpAst::if_else(SlotEq(0, 1), OpAst::atom(XorBit(1)), OpAst::atom(NoOp)),
                OpAst::if_else(SlotEq(1, 1), OpAst::atom(XorBit(2)), OpAst::atom(NoOp)),
            ),
        ),
        (
            "IF_S0_GE2_IF_S1_EQ1_SET_S2_ELSE_INC1_ELSE_INC0",
            OpAst::if_else(
                SlotGe(0, 2),
                OpAst::if_else(
                    SlotEq(1, 1),
                    OpAst::atom(SetConst(2, 1)),
                    OpAst::atom(IncSat(1, 4)),
                ),
                OpAst::atom(IncSat(0, 4)),
            ),
        ),
        (
            "SEQ_VAL_EQ_INC1_AND_SET_VAL",
            OpAst::seq(
                OpAst::if_else(
                    SlotEqVal(0),
                    OpAst::atom(IncSat(1, 4)),
                    OpAst::atom(SetConst(1, 0)),
                ),
                OpAst::atom(SetVal(0)),
            ),
        ),
        (
            "IF_S0_EQVAL_IF_S1_GE2_SET_S2_ELSE_INC1",
            OpAst::if_else(
                SlotEqVal(0),
                OpAst::if_else(
                    SlotGe(1, 2),
                    OpAst::atom(SetConst(2, 1)),
                    OpAst::atom(IncSat(1, 4)),
                ),
                OpAst::seq(OpAst::atom(SetVal(0)), OpAst::atom(SetConst(1, 0))),
            ),
        ),
        (
            "IF_S0_GE2_SEQ_CLR0_XOR1_ELSE_INC0",
            OpAst::if_else(
                SlotGe(0, 2),
                OpAst::seq(OpAst::atom(SetConst(0, 0)), OpAst::atom(XorBit(1))),
                OpAst::atom(IncSat(0, 4)),
            ),
        ),
    ];

    assert_eq!(raw.len(), N_TEMPLATES, "AstTemplate count mismatch");

    let mut items: Vec<AstTemplate> = raw
        .into_iter()
        .map(|(id, ast)| {
            let depth = ast.depth();
            assert!(
                (1..=MAX_AST_DEPTH).contains(&depth),
                "Template {} has invalid depth {}",
                id,
                depth
            );
            let base_mdl = ast.mdl_bits();
            let writes_mask = ast.writes_mask();
            let mut compat_schemas = [false; N_SCHEMAS];
            for s_idx in 0..N_SCHEMAS {
                compat_schemas[s_idx] = ast.compatible_with(&SCHEMAS[s_idx]);
            }
            AstTemplate {
                idx: 0,
                id,
                ast,
                depth,
                base_mdl,
                writes_mask,
                compat_schemas,
            }
        })
        .collect();

    // Sort strictly by ascending MDL (ties broken deterministically by depth then name)
    items.sort_by(|a, b| {
        a.base_mdl
            .total_cmp(&b.base_mdl)
            .then_with(|| a.depth.cmp(&b.depth))
            .then_with(|| a.id.cmp(b.id))
    });
    for (i, item) in items.iter_mut().enumerate() {
        item.idx = i;
    }
    assert_eq!(items[0].id, "NO_OP", "NO_OP must be index 0");
    items
}

pub fn catalog() -> &'static [AstTemplate] {
    static CAT: OnceLock<Vec<AstTemplate>> = OnceLock::new();
    CAT.get_or_init(build_catalog).as_slice()
}

pub fn template_idx_by_id(id: &str) -> Option<usize> {
    catalog().iter().find(|t| t.id == id).map(|t| t.idx)
}

pub fn schema_compat_templates(schema_idx: usize) -> &'static [usize] {
    static COMPAT: OnceLock<[Vec<usize>; N_SCHEMAS]> = OnceLock::new();
    let table = COMPAT.get_or_init(|| {
        let cat = catalog();
        let mut arr: [Vec<usize>; N_SCHEMAS] = Default::default();
        for s in 0..N_SCHEMAS {
            arr[s] = cat
                .iter()
                .filter(|t| t.compat_schemas[s])
                .map(|t| t.idx)
                .collect();
        }
        arr
    });
    &table[schema_idx]
}

// =============================================================================
// MacroLib: Dynamic compression of repeated depth 2-3 ASTs discovered in Sleep
// =============================================================================

#[derive(Debug, Clone)]
pub struct MacroEntry {
    pub macro_id: String,
    pub template_idx: usize,
    pub template_name: String,
    pub ast_pretty: String,
    pub depth: u8,
    pub base_mdl: f32,
    pub macro_mdl: f32,
    pub support_count: usize,
    pub priority_boost: f32,
}

impl MacroEntry {
    pub fn to_json(&self) -> JsonVal {
        JsonVal::obj(vec![
            ("macro_id", JsonVal::Str(self.macro_id.clone())),
            ("template_idx", JsonVal::Num(self.template_idx as f64)),
            ("template_name", JsonVal::Str(self.template_name.clone())),
            ("ast_pretty", JsonVal::Str(self.ast_pretty.clone())),
            ("depth", JsonVal::Num(self.depth as f64)),
            ("base_mdl", JsonVal::Num(self.base_mdl as f64)),
            ("macro_mdl", JsonVal::Num(self.macro_mdl as f64)),
            ("support_count", JsonVal::Num(self.support_count as f64)),
            ("priority_boost", JsonVal::Num(self.priority_boost as f64)),
        ])
    }

    pub fn from_json(v: &JsonVal) -> Result<Self, String> {
        let template_idx = v
            .get("template_idx")
            .and_then(|x| x.as_usize())
            .ok_or("MacroEntry missing template_idx")?;
        if template_idx >= N_TEMPLATES {
            return Err(format!("MacroEntry invalid template_idx {}", template_idx));
        }
        let cat = catalog();
        let tmpl = &cat[template_idx];
        Ok(MacroEntry {
            macro_id: v
                .get("macro_id")
                .and_then(|x| x.as_str())
                .unwrap_or(tmpl.id)
                .to_string(),
            template_idx,
            template_name: tmpl.id.to_string(),
            ast_pretty: tmpl.ast.pretty(),
            depth: tmpl.depth,
            base_mdl: tmpl.base_mdl,
            macro_mdl: v
                .get("macro_mdl")
                .and_then(|x| x.as_f32())
                .unwrap_or(4.2),
            support_count: v
                .get("support_count")
                .and_then(|x| x.as_usize())
                .unwrap_or(1),
            priority_boost: v
                .get("priority_boost")
                .and_then(|x| x.as_f32())
                .unwrap_or(0.6),
        })
    }
}

#[derive(Debug, Clone)]
pub struct MacroLib {
    pub entries: Vec<MacroEntry>,
    lookup: [Option<usize>; N_TEMPLATES],
}

impl Default for MacroLib {
    fn default() -> Self {
        Self::new()
    }
}

impl MacroLib {
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
            lookup: [None; N_TEMPLATES],
        }
    }

    pub fn from_entries(entries: Vec<MacroEntry>) -> Self {
        let mut lib = Self::new();
        for e in entries {
            if e.template_idx < N_TEMPLATES && lib.lookup[e.template_idx].is_none() {
                let idx = lib.entries.len();
                lib.lookup[e.template_idx] = Some(idx);
                lib.entries.push(e);
            }
        }
        lib
    }

    pub fn add_or_update(&mut self, template_idx: usize, support_count: usize) {
        if template_idx >= N_TEMPLATES {
            return;
        }
        let tmpl = &catalog()[template_idx];
        if tmpl.depth < 2 {
            return;
        }
        // Bounded compressed MDL: strictly smaller than expanded depth 2-3 MDL (7.5-14.5 bits)
        let macro_mdl = (4.2 + 0.35 * (tmpl.depth - 2) as f32).min(tmpl.base_mdl - 1.5);
        let priority_boost = (0.35 + 0.10 * (support_count as f32).ln_1p()).min(0.95);
        if let Some(pos) = self.lookup[template_idx] {
            self.entries[pos].support_count = support_count;
            self.entries[pos].priority_boost = priority_boost;
        } else {
            let pos = self.entries.len();
            let macro_id = format!("M{}_{}", pos, tmpl.id);
            self.lookup[template_idx] = Some(pos);
            self.entries.push(MacroEntry {
                macro_id,
                template_idx,
                template_name: tmpl.id.to_string(),
                ast_pretty: tmpl.ast.pretty(),
                depth: tmpl.depth,
                base_mdl: tmpl.base_mdl,
                macro_mdl,
                support_count,
                priority_boost,
            });
        }
    }

    #[inline]
    pub fn get(&self, template_idx: usize) -> Option<&MacroEntry> {
        self.lookup
            .get(template_idx)
            .and_then(|o| o.map(|i| &self.entries[i]))
    }

    #[inline]
    pub fn effective_mdl(&self, template_idx: usize, use_macros: bool) -> f32 {
        let base = catalog()[template_idx].base_mdl;
        if use_macros {
            if let Some(m) = self.get(template_idx) {
                return m.macro_mdl;
            }
        }
        base
    }

    #[inline]
    pub fn effective_depth_cost(&self, template_idx: usize, use_macros: bool) -> f32 {
        let tmpl = &catalog()[template_idx];
        if tmpl.idx == 0 {
            return 1.0;
        }
        if use_macros && self.get(template_idx).is_some() {
            return 1.45;
        }
        match tmpl.depth {
            1 => 1.35,
            2 => 2.25,
            _ => 3.30,
        }
    }

    #[inline]
    pub fn logit_boost(&self, template_idx: usize, use_macros: bool) -> f32 {
        if use_macros {
            if let Some(m) = self.get(template_idx) {
                return m.priority_boost;
            }
        }
        0.0
    }

    pub fn to_json(&self) -> JsonVal {
        JsonVal::Arr(self.entries.iter().map(|e| e.to_json()).collect())
    }

    pub fn from_json(v: &JsonVal) -> Result<Self, String> {
        let arr = v.as_arr().ok_or("MacroLib expected JSON array")?;
        let mut entries = Vec::with_capacity(arr.len());
        for item in arr {
            entries.push(MacroEntry::from_json(item)?);
        }
        Ok(Self::from_entries(entries))
    }
}

// =============================================================================
// Stateless Decoders (uniform generic predicates, ZERO domain-specific rules)
// =============================================================================

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Decoder {
    ReadSlot(u8),
    EqSlotQArg(u8),
    GtSlotConst(u8, i32),
    GeSlotConst(u8, i32),
    EqSlotConst(u8, i32),
    XorSlots(u8, u8),
    AndGeSlots(u8, i32, u8, i32),
    Const(Outcome),
    Table(u8, Vec<(SlotVal, Outcome)>),
    Abstain,
}

impl Decoder {
    pub fn is_table(&self) -> bool {
        matches!(self, Decoder::Table(_, _))
    }

    pub fn kind_tag(&self) -> u8 {
        match self {
            Decoder::ReadSlot(_) => 0,
            Decoder::EqSlotQArg(_) => 1,
            Decoder::GtSlotConst(_, _) => 2,
            Decoder::GeSlotConst(_, _) => 3,
            Decoder::EqSlotConst(_, _) => 4,
            Decoder::XorSlots(_, _) => 5,
            Decoder::AndGeSlots(_, _, _, _) => 6,
            Decoder::Const(_) => 7,
            Decoder::Table(_, _) => 8,
            Decoder::Abstain => 9,
        }
    }

    #[inline]
    pub fn predict_fast(
        &self,
        slots: &[SlotVal; 3],
        q_arg_id: Option<u16>,
        val_table: &[String],
    ) -> Outcome {
        match self {
            Decoder::Abstain => Outcome::abstain(),
            Decoder::Const(y) => y.clone(),
            Decoder::ReadSlot(s) => match slots[*s as usize] {
                SlotVal::Null => Outcome::Null,
                SlotVal::Sym(id) => Outcome::Str(val_table[id as usize].clone()),
                SlotVal::Int(v) => Outcome::Str(v.to_string()),
            },
            Decoder::EqSlotQArg(s) => {
                let matched = match (slots[*s as usize], q_arg_id) {
                    (SlotVal::Sym(id), Some(qid)) => id == qid,
                    _ => false,
                };
                Outcome::Str(if matched { "1" } else { "0" }.to_string())
            }
            Decoder::GtSlotConst(s, k) => {
                let v = slots[*s as usize].as_int();
                Outcome::Str(if v > *k { "1" } else { "0" }.to_string())
            }
            Decoder::GeSlotConst(s, k) => {
                let v = slots[*s as usize].as_int();
                Outcome::Str(if v >= *k { "1" } else { "0" }.to_string())
            }
            Decoder::EqSlotConst(s, c) => {
                let v = slots[*s as usize].as_int();
                Outcome::Str(if v == *c { "1" } else { "0" }.to_string())
            }
            Decoder::XorSlots(s1, s2) => {
                let v1 = slots[*s1 as usize].as_int();
                let v2 = slots[*s2 as usize].as_int();
                Outcome::Str(if (v1 ^ v2) == 1 { "1" } else { "0" }.to_string())
            }
            Decoder::AndGeSlots(s1, k1, s2, k2) => {
                let v1 = slots[*s1 as usize].as_int();
                let v2 = slots[*s2 as usize].as_int();
                Outcome::Str(if v1 >= *k1 && v2 >= *k2 { "1" } else { "0" }.to_string())
            }
            Decoder::Table(s, entries) => {
                let cur = slots[*s as usize];
                for (k, out) in entries {
                    if *k == cur {
                        return out.clone();
                    }
                }
                Outcome::abstain()
            }
        }
    }

    pub fn mdl_bits(&self, n_slots: usize, n_outs: usize) -> f32 {
        let base = 10.0f32.log2() + (n_slots.max(1) as f32).log2();
        let out_b = (n_outs.max(2) as f32).log2();
        match self {
            Decoder::ReadSlot(_) | Decoder::EqSlotQArg(_) | Decoder::Abstain => base,
            Decoder::Const(_) => base + out_b,
            Decoder::GtSlotConst(_, _) | Decoder::GeSlotConst(_, _) | Decoder::EqSlotConst(_, _) => {
                base + 2.5
            }
            Decoder::XorSlots(_, _) => base + 2.8,
            Decoder::AndGeSlots(_, _, _, _) => base + 4.2,
            Decoder::Table(_, entries) => base + 3.0 + (entries.len() as f32) * (out_b + 4.0),
        }
    }

    pub fn pretty(&self) -> String {
        match self {
            Decoder::ReadSlot(s) => format!("ReadSlot(s{})", s),
            Decoder::EqSlotQArg(s) => format!("EqSlotQArg(s{})", s),
            Decoder::GtSlotConst(s, k) => format!("I[s{}>{}]", s, k),
            Decoder::GeSlotConst(s, k) => format!("I[s{}>={}]", s, k),
            Decoder::EqSlotConst(s, c) => format!("I[s{}=={}]", s, c),
            Decoder::XorSlots(s1, s2) => format!("I[(s{}^s{})==1]", s1, s2),
            Decoder::AndGeSlots(s1, k1, s2, k2) => format!("I[s{}>={} && s{}>={}]", s1, k1, s2, k2),
            Decoder::Const(y) => format!("Const({})", y.as_display()),
            Decoder::Table(s, entries) => format!("Table(s{}, n={})", s, entries.len()),
            Decoder::Abstain => "Abstain".to_string(),
        }
    }
}

// =============================================================================
// StateProgram + CompiledWorld (Zero-allocation stack simulation!)
// =============================================================================

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct StateProgram {
    pub schema_idx: usize,
    /// Template index for each canonical sorted op `0..n_ops`.
    pub op_templates: Vec<usize>,
}

impl StateProgram {
    pub fn schema(&self) -> &'static Schema {
        &SCHEMAS[self.schema_idx]
    }

    pub fn max_ast_depth(&self) -> u8 {
        let cat = catalog();
        self.op_templates
            .iter()
            .filter(|&&t| t != 0)
            .map(|&t| cat[t].depth)
            .max()
            .unwrap_or(0)
    }

    pub fn uses_any_macro(&self, macros: &MacroLib, use_macros: bool) -> bool {
        if !use_macros {
            return false;
        }
        self.op_templates.iter().any(|&t| macros.get(t).is_some())
    }

    pub fn base_mdl(&self) -> f32 {
        let cat = catalog();
        self.schema().mdl_bits
            + self
                .op_templates
                .iter()
                .map(|&t| cat[t].base_mdl)
                .sum::<f32>()
    }

    pub fn effective_mdl(&self, macros: &MacroLib, use_macros: bool) -> f32 {
        self.schema().mdl_bits
            + self
                .op_templates
                .iter()
                .map(|&t| macros.effective_mdl(t, use_macros))
                .sum::<f32>()
    }

    /// Fast stack-allocated evaluation of a pre-compiled example (key-projected for keyed schemas).
    #[inline]
    pub fn eval_compiled(&self, ex: &CompiledExample) -> [SlotVal; 3] {
        let sc = &SCHEMAS[self.schema_idx];
        let mut reg = sc.init_registers();
        let evs = if sc.is_keyed() {
            &ex.key_evs
        } else {
            &ex.all_evs
        };
        let cat = catalog();
        for &(op_id, val_id) in evs {
            if let Some(&t_idx) = self.op_templates.get(op_id as usize) {
                if t_idx != 0 {
                    cat[t_idx].ast.eval(&mut reg, val_id);
                }
            }
        }
        reg
    }

    /// Reference full-state HashMap evaluation for verification against fast stack projection.
    pub fn eval_full_hashmap(
        &self,
        trace: &[(String, String, String)],
        q_key: &str,
        ops_sorted: &[String],
        val_intern: &HashMap<String, u16>,
    ) -> [SlotVal; 3] {
        let sc = &SCHEMAS[self.schema_idx];
        let cat = catalog();
        let init = sc.init_registers();
        if !sc.is_keyed() {
            let mut reg = init;
            for (op, _k, v) in trace {
                if let Ok(op_idx) = ops_sorted.binary_search(op) {
                    let t_idx = self.op_templates[op_idx];
                    if t_idx != 0 {
                        let vid = *val_intern.get(v).unwrap_or(&0);
                        cat[t_idx].ast.eval(&mut reg, vid);
                    }
                }
            }
            return reg;
        }

        let mut map: HashMap<&str, [SlotVal; 3]> = HashMap::new();
        for (op, k, v) in trace {
            if let Ok(op_idx) = ops_sorted.binary_search(op) {
                let t_idx = self.op_templates[op_idx];
                if t_idx != 0 {
                    let vid = *val_intern.get(v).unwrap_or(&0);
                    let entry = map.entry(k.as_str()).or_insert(init);
                    cat[t_idx].ast.eval(entry, vid);
                }
            }
        }
        *map.get(q_key).unwrap_or(&init)
    }

    pub fn pretty(&self, ops_sorted: &[String]) -> String {
        let cat = catalog();
        let binds: Vec<String> = ops_sorted
            .iter()
            .zip(self.op_templates.iter())
            .filter(|(_, &t)| t != 0)
            .map(|(op, &t)| format!("{}->{}", op, cat[t].ast.pretty()))
            .collect();
        let body = if binds.is_empty() {
            "NO_OP".to_string()
        } else {
            binds.join(", ")
        };
        format!("Prog[{} :: {}]", self.schema().id, body)
    }
}

#[derive(Debug, Clone)]
pub struct RawExample {
    pub trace: Vec<(String, String, String)>,
    pub query: (String, String, String),
    pub y: Option<Outcome>,
}

#[derive(Debug, Clone)]
pub struct CompiledExample {
    /// All events `(op_idx, val_id)` in order (for scalar schemas).
    pub all_evs: Vec<(u16, u16)>,
    /// Key-filtered events `(op_idx, val_id)` where `ev.key == query.key` (for keyed schemas).
    pub key_evs: Vec<(u16, u16)>,
    /// Events `(op_idx, key_id, val_id)` with interned key ids (for behavioral feature extraction).
    pub full_evs: Vec<(u16, u16, u16)>,
    pub q_key_id: u16,
    pub q_arg_id: Option<u16>,
    pub y: Option<Outcome>,
}

#[derive(Debug, Clone)]
pub struct CompiledWorld {
    pub world_id: String,
    pub ops_sorted: Vec<String>,
    pub val_strings: Vec<String>,
    pub val_intern: HashMap<String, u16>,
    pub train: Vec<CompiledExample>,
    pub val: Vec<CompiledExample>,
    pub test: Vec<CompiledExample>,
}

impl CompiledWorld {
    pub fn compile(
        world_id: String,
        raw_ops: &[String],
        raw_train: &[RawExample],
        raw_val: &[RawExample],
        raw_test: &[RawExample],
    ) -> Self {
        let mut ops_set: Vec<String> = raw_ops.to_vec();
        for ex in raw_train.iter().chain(raw_val.iter()).chain(raw_test.iter()) {
            for (op, _, _) in &ex.trace {
                ops_set.push(op.clone());
            }
        }
        ops_set.sort();
        ops_set.dedup();

        let mut op_map: HashMap<String, u16> = HashMap::with_capacity(ops_set.len());
        for (i, op) in ops_set.iter().enumerate() {
            op_map.insert(op.clone(), i as u16);
        }

        let mut val_strings: Vec<String> = Vec::new();
        let mut val_intern: HashMap<String, u16> = HashMap::new();
        let mut key_intern: HashMap<String, u16> = HashMap::new();

        let mut intern_val = |s: &str| -> u16 {
            if let Some(&id) = val_intern.get(s) {
                id
            } else {
                let id = val_strings.len() as u16;
                val_strings.push(s.to_string());
                val_intern.insert(s.to_string(), id);
                id
            }
        };

        let mut intern_key = |s: &str| -> u16 {
            if let Some(&id) = key_intern.get(s) {
                id
            } else {
                let id = key_intern.len() as u16;
                key_intern.insert(s.to_string(), id);
                id
            }
        };

        let mut compile_list = |raws: &[RawExample]| -> Vec<CompiledExample> {
            let mut out = Vec::with_capacity(raws.len());
            for ex in raws {
                let qk_id = intern_key(&ex.query.1);
                let qa_id = if ex.query.2.is_empty() {
                    None
                } else {
                    Some(intern_val(&ex.query.2))
                };
                let mut all_evs = Vec::with_capacity(ex.trace.len());
                let mut key_evs = Vec::with_capacity(ex.trace.len());
                let mut full_evs = Vec::with_capacity(ex.trace.len());
                for (op, k, v) in &ex.trace {
                    let op_id = *op_map.get(op).unwrap_or(&0);
                    let k_id = intern_key(k);
                    let v_id = intern_val(v);
                    all_evs.push((op_id, v_id));
                    full_evs.push((op_id, k_id, v_id));
                    if k_id == qk_id {
                        key_evs.push((op_id, v_id));
                    }
                }
                out.push(CompiledExample {
                    all_evs,
                    key_evs,
                    full_evs,
                    q_key_id: qk_id,
                    q_arg_id: qa_id,
                    y: ex.y.clone(),
                });
            }
            out
        };

        let train = compile_list(raw_train);
        let val = compile_list(raw_val);
        let test = compile_list(raw_test);

        CompiledWorld {
            world_id,
            ops_sorted: ops_set,
            val_strings,
            val_intern,
            train,
            val,
            test,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_catalog_invariants_and_mdl_order() {
        let cat = catalog();
        assert_eq!(cat.len(), N_TEMPLATES);
        assert_eq!(cat[0].id, "NO_OP");
        assert_eq!(cat[0].depth, 1);

        let mut count_d1 = 0;
        let mut count_d2 = 0;
        let mut count_d3 = 0;
        for i in 0..cat.len() {
            match cat[i].depth {
                1 => count_d1 += 1,
                2 => count_d2 += 1,
                3 => count_d3 += 1,
                d => panic!("Unexpected depth {}", d),
            }
            if i + 1 < cat.len() {
                assert!(
                    cat[i].base_mdl <= cat[i + 1].base_mdl + 1e-6,
                    "Catalog not ordered by MDL at {} ({}) vs {} ({})",
                    cat[i].id,
                    cat[i].base_mdl,
                    cat[i + 1].id,
                    cat[i + 1].base_mdl
                );
            }
            // Every template must be compatible with at least one schema
            assert!(
                cat[i].compat_schemas.iter().any(|&c| c),
                "Template {} incompatible with all schemas",
                cat[i].id
            );
        }
        assert!(count_d1 >= 20 && count_d2 >= 15 && count_d3 >= 10);
    }

    #[test]
    fn test_ast_depth_1_2_3_and_3_slot_cascade() {
        // Depth 1: IncMod(0, 2) and IncSat(0, 4)
        let d1 = OpAst::atom(AtomOp::IncMod(0, 2));
        assert_eq!(d1.depth(), 1);
        let mut regs = SCHEMAS[1].init_registers();
        d1.eval(&mut regs, 0);
        assert_eq!(regs[0], SlotVal::Int(1));
        d1.eval(&mut regs, 0);
        assert_eq!(regs[0], SlotVal::Int(0));

        // Depth 2: If(SlotGe(0, 3), SetConst(1, 1), IncSat(0, 4))
        let d2 = OpAst::if_else(
            Pred::SlotGe(0, 3),
            OpAst::atom(AtomOp::SetConst(1, 1)),
            OpAst::atom(AtomOp::IncSat(0, 4)),
        );
        assert_eq!(d2.depth(), 2);
        assert!(d2.mdl_bits() > d1.mdl_bits());
        let mut regs2 = SCHEMAS[3].init_registers();
        d2.eval(&mut regs2, 0); // s0=1, s1=0
        d2.eval(&mut regs2, 0); // s0=2, s1=0
        d2.eval(&mut regs2, 0); // s0=3, s1=0
        assert_eq!(regs2[1], SlotVal::Int(0));
        d2.eval(&mut regs2, 0); // s0>=3 -> s1=1
        assert_eq!(regs2[1], SlotVal::Int(1));

        // Depth 3: 3-slot cascade If(s0>=2, If(s1==1, SetConst(s2,1), IncSat(s1,4)), IncSat(s0,4))
        let t_idx = template_idx_by_id("IF_S0_GE2_IF_S1_EQ1_SET_S2_ELSE_INC1_ELSE_INC0").unwrap();
        let d3 = &catalog()[t_idx].ast;
        assert_eq!(d3.depth(), 3);
        assert!(d3.mdl_bits() > d2.mdl_bits());
        let mut regs3 = SCHEMAS[6].init_registers();
        d3.eval(&mut regs3, 0); // s0=1
        d3.eval(&mut regs3, 0); // s0=2
        assert_eq!(regs3, [SlotVal::Int(2), SlotVal::Int(0), SlotVal::Int(0)]);
        d3.eval(&mut regs3, 0); // s0>=2, s1!=1 -> s1=1
        assert_eq!(regs3, [SlotVal::Int(2), SlotVal::Int(1), SlotVal::Int(0)]);
        d3.eval(&mut regs3, 0); // s0>=2, s1==1 -> s2=1
        assert_eq!(regs3, [SlotVal::Int(2), SlotVal::Int(1), SlotVal::Int(1)]);
    }

    #[test]
    fn test_fast_stack_eval_matches_full_hashmap() {
        let t0 = template_idx_by_id("INC_SAT4_S0").unwrap();
        let t1 = template_idx_by_id("SEQ_INC4_S0_IF_GE2_XOR_S1").unwrap();
        let t2 = template_idx_by_id("IF_S1_EQ1_XOR_S2").unwrap();
        let sp = StateProgram {
            schema_idx: 6, // S3_INT_INT_INT_KEY
            op_templates: vec![t0, t1, t2],
        };
        let ops = vec!["a".to_string(), "b".to_string(), "c".to_string()];
        let trace = vec![
            ("a".into(), "k1".into(), "v0".into()),
            ("b".into(), "k2".into(), "v1".into()),
            ("b".into(), "k1".into(), "v0".into()),
            ("c".into(), "k1".into(), "v1".into()),
            ("a".into(), "k2".into(), "v0".into()),
        ];
        let raw = RawExample {
            trace: trace.clone(),
            query: ("q".into(), "k1".into(), "".into()),
            y: None,
        };
        let world = CompiledWorld::compile("w".into(), &ops, &[raw], &[], &[]);
        let fast = sp.eval_compiled(&world.train[0]);
        let full = sp.eval_full_hashmap(&trace, "k1", &world.ops_sorted, &world.val_intern);
        assert_eq!(fast, full);
        assert_eq!(fast, [SlotVal::Int(2), SlotVal::Int(1), SlotVal::Int(1)]);
    }

    #[test]
    fn test_decoders_thresholds_xor_andge() {
        let regs = [SlotVal::Int(3), SlotVal::Int(2), SlotVal::Int(1)];
        let vals = vec!["v0".to_string()];
        assert_eq!(Decoder::GeSlotConst(0, 2).predict_fast(&regs, None, &vals), Outcome::Str("1".into()));
        assert_eq!(Decoder::GeSlotConst(0, 3).predict_fast(&regs, None, &vals), Outcome::Str("1".into()));
        assert_eq!(Decoder::GeSlotConst(0, 4).predict_fast(&regs, None, &vals), Outcome::Str("0".into()));
        assert_eq!(Decoder::AndGeSlots(0, 3, 1, 2).predict_fast(&regs, None, &vals), Outcome::Str("1".into()));
        assert_eq!(Decoder::AndGeSlots(0, 3, 1, 3).predict_fast(&regs, None, &vals), Outcome::Str("0".into()));
        let bits = [SlotVal::Int(1), SlotVal::Int(0), SlotVal::Int(0)];
        assert_eq!(Decoder::XorSlots(0, 1).predict_fast(&bits, None, &vals), Outcome::Str("1".into()));
    }
}

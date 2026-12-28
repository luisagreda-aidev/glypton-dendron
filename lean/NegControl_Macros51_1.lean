/-
  Control Negativo 1 (`NegControl1.lean`):
  Intenta demostrar FALSAMENTE que una macro desmetilada (`lofoGain > 0`, `basal > 0`,
  `prom ≥ tauProm`, `logitBoost > 0`) tiene impulso nulo (`0`).
  Lean 4 DEBE rechazar este archivo con exit != 0.
-/

def negCtrl1Gate (lofoGain : Int) (negMethyl maxMethyl basal prom tauProm : Nat) : Nat :=
  if decide (0 < lofoGain) && decide (negMethyl < maxMethyl) &&
     decide (0 < basal) && decide (tauProm ≤ prom)
  then maxMethyl - negMethyl
  else 0

theorem false_active_macro_has_zero_boost :
    negCtrl1Gate 5 0 4 3 80 60 * 10 = 0 := by
  decide

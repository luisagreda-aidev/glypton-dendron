/-
  Control Negativo 3 (`NegControl3.lean`):
  Intenta demostrar FALSAMENTE que una macro con `lofoGain = 0` puede abrir una compuerta positiva.
  Lean 4 DEBE rechazar este archivo con exit != 0.
-/

def negCtrl3Gate (lofoGain : Int) (negMethyl maxMethyl basal prom tauProm : Nat) : Nat :=
  if decide (0 < lofoGain) && decide (negMethyl < maxMethyl) &&
     decide (0 < basal) && decide (tauProm ≤ prom)
  then maxMethyl - negMethyl
  else 0

theorem false_zero_lofo_opens_gate :
    0 < negCtrl3Gate 0 0 4 10 100 10 := by
  decide

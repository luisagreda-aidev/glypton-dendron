-- Control Negativo 5 (Bloque 5): afirma que dos hipótesis empatadas (`u1 = u2 = u`)
-- bajo inhibición lateral *shunting* simétrica estricta (`γ = 1, θ = 1/1`) disparan
-- un ganador único (`Winner1` o `Winner2`) en lugar de abstenerse.
-- Contradice `Dendron50.symmetric_lateral_inhibition_abstains`.
-- DEBE fallar al compilar en Lean 4 (`exit != 0`).
inductive LateralDecision where
  | Abstain
  | Winner1
  | Winner2
  deriving DecidableEq

def lateralShuntingFires (uSelf uRival γ θNum θDen : Nat) : Bool :=
  decide (uSelf * θDen ≥ θNum * (1 + γ * uRival))

def lateralDecision (u1 u2 γ θNum θDen : Nat) : LateralDecision :=
  match lateralShuntingFires u1 u2 γ θNum θDen, lateralShuntingFires u2 u1 γ θNum θDen with
  | true, false => .Winner1
  | false, true => .Winner2
  | _, _        => .Abstain

theorem neg_control_5_symmetric_lateral_fires_unique_winner :
    lateralDecision 10 10 1 1 1 = LateralDecision.Winner1 ∨
    lateralDecision 10 10 1 1 1 = LateralDecision.Winner2 := by
  decide

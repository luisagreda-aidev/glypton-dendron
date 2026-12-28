-- Control Negativo 1: un paso SOR SIN guardia monótona NO garantiza `E(cand) ≤ E(cur)`.
-- Lean 4 DEBE rechazar este teorema con error lógico.

theorem neg_control_1_unguarded_sor_cannot_guarantee_descent :
    ∀ (E : Int → Int) (propose : Int → Int) (cur : Int),
      E (propose cur) ≤ E cur := by
  intro E propose cur
  omega

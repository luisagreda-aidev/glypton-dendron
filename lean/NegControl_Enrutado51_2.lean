-- Control Negativo 2: si el enrutador escala el 100 % de consultas (`cFast=1, cRef=15`),
-- NO puede satisfacer la cota de coste `≤ 2.5×` (`10 * total ≤ 25 * N`).
-- Lean 4 DEBE rechazar este teorema con error lógico.

theorem neg_control_2_always_on_mupc_violates_2_5x_budget :
    10 * (100 * (1 + 15)) ≤ 25 * 100 := by
  decide

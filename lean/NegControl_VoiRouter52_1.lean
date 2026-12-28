-- Control Negativo 1 (`VoiRouter52`): SIN controlador de cuota (`q_max = 100 %` bajo
-- incertidumbre aleatoria total, `cFast = 20`, `cSlow = 700` en centésimas de `1×`),
-- NO se puede satisfacer la cota dura de coste `≤ 2.20×` (`100 * totalCost ≤ 22000 * N`).
-- Lean 4 DEBE rechazar este teorema con error lógico.

theorem neg_control_1_unbounded_aleatoric_escalation_violates_2_2x :
    100 * (100 * (20 + 700)) ≤ 22000 * 100 := by
  decide
